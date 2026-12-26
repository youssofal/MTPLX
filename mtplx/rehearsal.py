"""Rehearsals: the round programs people are about to need, proved before they need them.

The native engine learns a step from real calls: the first times a step runs at a size
the library serves it, about twice as slowly, while the engine records and checks it
(``engine/site.py``). A rehearsal makes those calls while nobody waits. It runs the
serving loop itself on an invented chat laid out like one of ``context`` tokens, so the
programs it leaves behind are the ones a chat of that length asks for.

A rehearsal looks for a waiting request before every round, gives up at once when there
is one, and goes on where it stopped when the server is idle again: what is proved stays
proved. The server runs the steps in order (``server/openai.py``, ``_BackgroundWarmup``);
a lane adds its own with ``add``.
"""

from __future__ import annotations

import struct
import time
import weakref
import zlib
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence

#: Rounds one pair of widths may take before the walk leaves it: two warm-up calls, two
#: recordings, two checks and a spare for each of them that meets a held buffer.
PAIR_ROUNDS = 10


class Walk:
    """Picks the widths of a rehearsal's rounds until each one an answer can take is proved.

    What a round's draft step launches depends on the round before it, so the walk covers
    each width as an answer's first round and after each other width. ``drafted`` starts
    with the one a fresh answer takes first; the walk proves what that answer needs, then
    the widths a returning chat opens with or an answer ends with. ``copied`` widths check
    text copied from the prompt, without a draft step: ``next`` gives them as negative
    numbers. One of up to ``block`` rows takes over what the round before it left open, and
    leaves its own open: it is another program after each other width, and so is the next one.
    ``until`` (``time.perf_counter``) ends it early. Rounds that begin behind fewer than ``past`` tokens do not count.
    """

    def __init__(
        self, drafted: Sequence[int], copied: Sequence[int] = (), until: float | None = None, block: int = 0, past: int = 0
    ) -> None:
        self.until, self.past, self.copied = until, past, tuple(-int(w) for w in copied)
        drafted = tuple(dict.fromkeys(int(w) for w in drafted))
        first, *others = drafted
        pairs = [(None, first), (first, first), *((w, w) for w in self.copied)]
        pairs += [pair for w in self.copied if -w <= block for a in drafted for pair in ((a, w), (w, a))]
        pairs += [*((a, b) for a in drafted for b in drafted), *((None, b) for b in others)]
        self.left: dict[tuple[int | None, int], int] = dict.fromkeys(pairs, PAIR_ROUNDS)
        self.unproved: list[tuple[int | None, int]] = []
        self._last: int | None = None

    @property
    def opening(self) -> bool:
        """The next round runs as the first of an answer: nothing drafted before it."""

        return next(iter(self.left), (0, 0))[0] is None

    def next(self) -> int | None:
        """The width of the next round, or None when nothing is left to prove or time is up."""

        if not self.left or (self.until is not None and time.perf_counter() > self.until):
            return None
        before, width = next(iter(self.left))
        return width if before is None or before == self._last else before

    def saw(self, width: int, compiled: bool) -> None:
        pair, self._last = (None if self.opening else self._last, int(width)), int(width)
        if pair not in self.left:
            return
        self.left[pair] -= 1
        if compiled:
            del self.left[pair]
        elif self.left[pair] <= 0:
            del self.left[pair]
            self.unproved.append(pair)

    @property
    def proved(self) -> bool:
        return not self.left and not self.unproved

    @property
    def copies_proved(self) -> bool:
        """Every round before or after which words are copied is, whatever became of the others."""

        return bool(self.copied) and not any(min(before or 0, width) < 0 for before, width in (*self.left, *self.unproved))


@dataclass
class Rehearsal:
    """One rehearsal on its way through the serving loop."""

    context: int = 0  # tokens of chat the memory is to be laid out for
    held: int = 0  # tokens it was laid out for: 0 on a lane that keeps it in another form
    seconds: float | None = None  # rounds stop after this long, whatever is left to prove
    reserve: int = 0  # rows its bank has free behind them; 0: as many as a new chat's
    past: int = 0  # only rounds that begin behind so many tokens count
    wide: bool = False  # prove the rounds that check many copied words, not the usual ones
    walk: Walk | None = None  # started by the lane that takes the answer: it knows the widths
    writing: float | None = None  # since its first word

    def is_set(self) -> bool:
        """The answer's stop flag: a lane that started no walk would write without end. The prompt
        before it takes what it takes. On a first start its kernels are built meanwhile."""

        return self.walk is None and self.writing is not None and time.perf_counter() - self.writing > 5.0

    def wrote(self, _words: Any) -> None:
        self.writing = self.writing or time.perf_counter()

    def start(self, drafted: Sequence[int], copied: Sequence[int] = (), block: int = 0) -> Walk:
        until = None if self.seconds is None else time.perf_counter() + self.seconds
        self.walk = Walk(drafted, copied, until, block, self.past)
        return self.walk


_ACTIVE: ContextVar[Rehearsal | None] = ContextVar("mtplx_rehearsal", default=None)


def active() -> Rehearsal | None:
    """The rehearsal this thread is running, None for everything a user asked for."""

    return _ACTIVE.get()


_SPARED: weakref.WeakSet[Any] = weakref.WeakSet()


def spare(holder: Any) -> None:
    """``holder.rehearse(True)`` is called when a rehearsal begins and ``(False)`` when it ends:
    it holds something an invented chat must not change."""

    _SPARED.add(holder)


@contextmanager
def rehearsing(
    context: int = 0, seconds: float | None = None, reserve: int = 0, past: int = 0, wide: bool = False
) -> Iterator[Rehearsal]:
    from .engine.sites import rehearsed

    rehearsal = Rehearsal(int(context), seconds=seconds, reserve=int(reserve), past=int(past), wide=wide)
    spared, token = list(_SPARED), _ACTIVE.set(rehearsal)
    try:
        for holder in spared:
            holder.rehearse(True)
        with rehearsed():
            yield rehearsal
    finally:
        for holder in spared:
            holder.rehearse(False)
        _ACTIVE.reset(token)


@dataclass(frozen=True)
class Step:
    """A lane's own rehearsal. ``run(state, should_stop)`` returns True once all it wants is live. The idle plan
    takes the ones with an ``order`` under 10 before the sizes a chat creeps up through, the others after all that a
    lone chat needs.
    ``before_ready(state)`` runs once on the model's thread before the server takes its first request."""

    name: str
    order: int
    run: Callable[[Any, Callable[[], bool]], bool]
    before_ready: Callable[[Any], None] | None = None


STEPS: list[Step] = []


def add(
    name: str, order: int, run: Callable[[Any, Callable[[], bool]], bool],
    before_ready: Callable[[Any], None] | None = None,
) -> None:
    STEPS[:] = sorted([s for s in STEPS if s.name != name] + [Step(name, order, run, before_ready)], key=lambda s: s.order)


def invented_tokens(count: int) -> list[int]:
    """Token ids of a chat nobody wrote: ordinary ids in no order that repeats."""

    return [1000 + (i * 7919 + (i * i) % 104729) % 20000 for i in range(int(count))]


def small_picture(side: int = 64) -> bytes:
    """A grey square as a PNG file: a picture for the rehearsal of picture chats."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    row = b"\0" + bytes((128, 128, 128)) * side
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(row * side)) + chunk(b"IEND", b""))


def stretch(
    cache: Sequence[Any], context: int, room: int = 0, stop: Callable[[], bool] | None = None, *, behind: int = 0
) -> int:
    """Lay ``cache``, filled by a few real tokens, out like a chat of ``context`` tokens.

    The rows added repeat the rows there, so every value is one the model made. Attention
    layers of the Qwen models get arrays of ``room`` rows at once, the size the chat's bank opens on,
    so that nothing is copied when the chat goes on, and leave their last ``behind`` tokens
    open. ``stop`` is asked before each layer. Returns the tokens the cache now has rows for:
    0 when it was stopped, or, with nothing changed, when a layer keeps its history in a form
    this does not know.
    """

    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    from .models.nemochonk import NemoChonkDSACache, NemoChonkGDPCache
    from .models.qwen4_exp import QSACache

    def rows(array: Any, axis: int, have: int, want: int) -> Any:
        return mx.contiguous(mx.take(array, mx.arange(want, dtype=mx.int32) % have, axis=axis))

    def known(entry: Any) -> bool:
        if isinstance(entry, QSACache):
            return entry.kv.keys is not None and entry.pooled is not None and entry.pooled_len > 0 and entry.kv_i8 is None
        return isinstance(entry, NemoChonkGDPCache) or (type(entry) is KVCache and entry.keys is not None) or (
            isinstance(entry, NemoChonkDSACache) and entry.kv_cache is not None and not entry.tensor_offset_active)

    growing = [entry for entry in cache if hasattr(entry, "offset")]
    have = min((int(entry.offset) for entry in growing), default=0)
    want = int(context) // 4 * 4  # whole blocks of the attention index
    if have <= 0 or want <= have or not all(known(entry) for entry in growing):
        return 0
    room = max(want, int(room))
    for entry in growing:
        if stop is not None and stop():
            return 0
        if isinstance(entry, QSACache):
            ratio, entry.kv.offset = int(entry.ratio), want - behind
            entry.kv.keys, entry.kv.values = (rows(a, 2, have, room) for a in (entry.kv.keys, entry.kv.values))
            entry.raw_keys = rows(entry.raw_keys, 1, have, room)
            entry.pooled = rows(entry.pooled, 1, int(entry.pooled_len), room // ratio)
            entry.pooled_len, entry.pooled_f32_t = entry.kv.offset // ratio, None
            mx.eval(entry.kv.keys, entry.kv.values, entry.raw_keys, entry.pooled)
        elif type(entry) is KVCache:
            entry.keys, entry.values = (rows(a, 2, have, room) for a in (entry.keys, entry.values))
            entry.offset = want - behind
            mx.eval(entry.keys, entry.values)
        elif isinstance(entry, NemoChonkDSACache):
            entry.kv_cache = rows(entry.kv_cache, 1, have, want)
            if entry.idx_k_cache is not None:
                entry.idx_k_cache, entry.idx_offset = rows(entry.idx_k_cache, 1, have, want), want
            entry.offset = want
            mx.eval([a for a in (entry.kv_cache, entry.idx_k_cache) if a is not None])
        else:
            entry.offset = want
    return want
