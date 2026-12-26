"""Token id tuples that are converted once and recognised afterwards."""

from __future__ import annotations

import ctypes
import sys
from array import array
from typing import Any, Iterable

_leave_the_collector = ctypes.PYFUNCTYPE(None, ctypes.py_object)(("PyObject_GC_UnTrack", ctypes.pythonapi))


class TokenTuple(tuple):
    """A tuple whose elements are all plain ``int``.

    Equal to, hashing as, and iterating like the plain tuple. It exists so
    that code receiving a request's prompt ids can tell "already converted"
    in O(1) instead of re-running ``tuple(int(t) for t in ids)`` over
    80K+ tokens at every layer. It keeps its ``token_array`` once made.

    Python's cyclic collector leaves a plain tuple of numbers alone, but not
    one of a derived class. It walked every id of every prompt the server
    keeps, 14 million after a quarter of an hour of six agents, and nobody
    could write meanwhile. Numbers form no cycle, so this one leaves too.
    """

    def __new__(cls, token_ids: Iterable[int] = ()) -> TokenTuple:
        ids = super().__new__(cls, token_ids)
        _leave_the_collector(ids)
        return ids


class TokenList(list):
    """A list of plain ``int`` as an encoder built it: the same mark on the
    list a request carries, so its layers copy it instead of converting each
    of its ids (0.6 against 2.4 ms at 150K tokens, several times a turn).
    Slices, sums and copies of it are plain lists."""

    __slots__ = ()


class JoinedTokens:
    """Prompt plus generated tokens as one read-only sequence.

    For what looks at a few words once a round: building ``prompt_ids + tokens``
    copied the whole prompt every time, about a millisecond at 131K tokens, inside
    the gap where the GPU waits for the next round. Indexing and slicing return the
    same values the concatenated list would.
    """

    __slots__ = ("_head", "_tail", "_split")

    def __init__(self, head: list[int], tail: list[int]) -> None:
        self._head = head
        self._tail = tail
        self._split = len(head)

    def __len__(self) -> int:
        return self._split + len(self._tail)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError("JoinedTokens index out of range")
        if index < self._split:
            return self._head[index]
        return self._tail[index - self._split]


def as_token_tuple(token_ids: Iterable[int]) -> TokenTuple:
    """Return ``token_ids`` as a tuple of ints, converting only when needed."""
    if type(token_ids) is TokenTuple:
        return token_ids
    if type(token_ids) is TokenList:
        return TokenTuple(token_ids)
    return TokenTuple(list(map(int, token_ids)))


def as_token_list(token_ids: Iterable[int]) -> TokenList:
    """A new list of ``token_ids`` as ints, converting only when needed."""
    if type(token_ids) in (TokenTuple, TokenList):
        return TokenList(token_ids)
    return TokenList(map(int, token_ids))


def token_array(token_ids: Any) -> array:
    """Token ids as one ``array("q")``, to scan, hash and compare in C. Not to
    be written to: a ``TokenTuple`` makes it once and keeps it. A turn reads
    the same 200K ids a dozen times over, and turning them into numbers took
    longer each time (3 to 7 ms) than what was then done with them. An id
    outside int64 raises OverflowError.

    ``array`` reads a plain list 4.4 times faster than a tuple subclass
    (1.9 against 6.9 ms at 150K tokens, the list's copy included), and most
    callers hold a ``TokenTuple``."""

    kept = kept_token_array(token_ids)
    if kept is not None:
        return kept
    ids = token_ids if type(token_ids) in (list, tuple, array) else list(token_ids)
    try:
        numbers = array("q", ids)
    except TypeError:
        numbers = array("q", [int(token) for token in ids])
    if type(token_ids) is TokenTuple:
        token_ids._array = numbers
    return numbers


def numbered_tuple(token_ids: Iterable[int], numbers: Any) -> TokenTuple:
    """``token_ids`` as a ``TokenTuple`` that has its ``token_array`` already:
    ``numbers`` are the same ids as an int64 numpy array."""

    ids, ids_array = TokenTuple(token_ids), array("q")
    ids_array.frombytes(memoryview(numbers).cast("B"))
    ids._array = ids_array
    return ids


def kept_token_array(token_ids: Any) -> array | None:
    """The ``token_array`` of a ``TokenTuple`` that has made it, else None."""

    return getattr(token_ids, "_array", None) if type(token_ids) is TokenTuple else None


def token_numbers(token_ids: Any) -> Any:
    """Token ids as an int64 numpy array: a view of their ``token_array``, not
    to be written to."""

    import numpy as np

    if isinstance(token_ids, np.ndarray):
        return token_ids.astype(np.int64, copy=False)
    return np.frombuffer(token_array(token_ids), dtype=np.int64)


def token_id_bytes(token_ids: Any) -> bytes:
    """Token ids as the bytes MTPLX hashes them in (the session's boundary
    hashes, the bank's and the SSD tier's token and block hashes): each id
    as 8 little-endian signed bytes, ``int(id).to_bytes(8, "little",
    signed=True)``, built in C. A per-token Python loop of ``to_bytes`` and
    ``update`` cost 16 ms at 156K tokens and ran several times per turn. An
    id outside int64 raises OverflowError, as ``to_bytes`` did."""

    numbers = token_array(token_ids)
    if sys.byteorder != "little":
        numbers = array("q", numbers)
        numbers.byteswap()
    return numbers.tobytes()
