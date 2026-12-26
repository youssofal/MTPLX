"""A large file over several connections at once, handed on in its own order.

A hub gives one connection only so much: from China one brought 3 MB/s, eight 6 to 8 and sixty-four
25 to 29 (#801). Parts that are here early wait in memory, 128 MiB at most. What the caller writes is
always the start of the file, so its resume, its progress and its checksum work as they do with one
connection.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Iterator

CONNECTIONS = 16
PART_BYTES = 8 * 1024 * 1024
#: Tries of one part in a row that bring nothing before the download hears of the error.
TRIES = 4

ReadRange = Callable[[int, int], Iterator[bytes]]


class _Part:
    """The bytes ``first`` to ``last``, fetched on a thread of its own."""

    def __init__(self, read_range: ReadRange, first: int, last: int, stop: threading.Event) -> None:
        self.data = bytearray()
        self.error: Exception | None = None
        self.done = threading.Event()
        self._args = read_range, first, last, stop
        threading.Thread(target=self._run, name="mtplx-download", daemon=True).start()

    def _run(self) -> None:
        try:
            self._fetch(*self._args)
        except Exception as error:  # noqa: BLE001 - raised again where the parts are read
            self.error = error
        finally:
            self.done.set()

    def _fetch(self, read_range: ReadRange, first: int, last: int, stop: threading.Event) -> None:
        tries = 0
        while len(self.data) < last - first + 1:
            had = len(self.data)
            try:
                for chunk in read_range(first + had, last):
                    if stop.is_set():
                        return
                    self.data += chunk
            except Exception:
                tries = 1 if len(self.data) > had else tries + 1
                if tries == TRIES or stop.wait(0.25 * 2**tries):
                    raise


class RangeReader:
    """Iterate for the bytes ``start`` to ``size``. An empty chunk twice a second is a sign of life.

    ``read_range(first, last)`` yields the bytes ``first`` to ``last``, both included, or raises.
    """

    def __init__(self, read_range: ReadRange, *, start: int, size: int) -> None:
        self._read_range = read_range
        self._size = size
        self._starts = iter(range(start, size, PART_BYTES))
        self._parts: deque[_Part] = deque()

    @property
    def waiting(self) -> int:
        """Bytes that are here and not handed on yet."""

        return sum(len(part.data) for part in list(self._parts))

    def __iter__(self) -> Iterator[bytes]:
        stop = threading.Event()
        try:
            while True:
                while len(self._parts) < CONNECTIONS and (first := next(self._starts, None)) is not None:
                    last = min(first + PART_BYTES, self._size) - 1
                    self._parts.append(_Part(self._read_range, first, last, stop))
                if not self._parts:
                    return
                part = self._parts[0]
                if not part.done.wait(0.5):
                    yield b""
                elif part.error is not None:
                    raise part.error
                else:
                    self._parts.popleft()
                    yield part.data
        finally:
            stop.set()
            self._parts.clear()
