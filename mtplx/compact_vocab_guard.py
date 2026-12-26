"""Per-request fallback from the compact proposal table to the full draft head.

The compact proposal table (``frspec_draft``, 65,536 of 248,320 rows, ranked on
code and English text) holds 98.5% of the tokens of English prose but only 30
to 39% of the tokens of Chinese, Japanese or Russian text. A token outside the
table can never be proposed, so on those languages most draft rounds end at the
first such token and the draft work is spent for nothing.

Per request, this guard watches the tokens the target commits. When the share
outside the table over the last ``WINDOW`` committed tokens reaches ``ENTER``,
the request drafts from the full head (``_mtplx_frspec_saved_head``, the head
the table was cut from, which stays resident) for its next rounds; when the
share falls to ``EXIT`` over a full window, it drafts from the table again. The
request's prompt tail seeds the window, so a conversation already in another
script starts on the full head.

Output is exact either way (class B): the target verifies every proposal with
the same acceptance rule, so only which proposal is made changes, never the
emitted distribution. Every switch is counted on the request record
(``compact_vocabulary_guard``) and since boot (:func:`totals`, ``/health``).

``MTPLX_COMPACT_VOCAB_GUARD=0`` turns the guard off. ``..._WINDOW``,
``..._ENTER`` and ``..._EXIT`` override the window (tokens) and the two shares.
"""

from __future__ import annotations

import contextvars
import os
import threading
import weakref
from collections import deque
from typing import Any, Iterable

import numpy as np

ENV = "MTPLX_COMPACT_VOCAB_GUARD"
WINDOW = 64
#: Share of the window outside the table that moves a request to the full head.
ENTER = 0.10
#: Share at or below which a request returns to the table (over a full window).
EXIT = 0.02
#: Committed tokens the window needs before it may decide anything.
MIN_OBSERVED = 32

#: The request on this thread's guard, held weakly: a request that raises
#: before :meth:`Guard.close` leaves no live guard behind for the next one.
_ACTIVE: contextvars.ContextVar = contextvars.ContextVar("mtplx_compact_vocab_guard", default=None)
_LOCK = threading.Lock()
_TOTALS: dict[str, int] = {
    "requests": 0,
    "requests_on_full_head": 0,
    "switches_to_full": 0,
    "switches_to_compact": 0,
    "seeded_full": 0,
    "committed_tokens": 0,
    "outside_table": 0,
}
_MASKS: dict[tuple[int, str], np.ndarray] = {}


def enabled() -> bool:
    raw = (os.environ.get(ENV) or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def full_head() -> bool:
    """True while the request on this thread drafts from the full head."""

    ref = _ACTIVE.get()
    guard = ref() if ref is not None else None
    return bool(guard is not None and guard.full and not guard._closed)


def draft_head(text: Any) -> Any:
    """The head a draft step of ``text`` reads now: the compact table's, or for a request the guard
    moved off it the full head it was cut from. None: the target's own.

    The model's forward and the compiled draft steps both ask here. A compiled step that kept the
    table while the forward read the full head was refused on its first use, for as long as the
    server ran; proved before, it went on drafting from the table."""

    head = getattr(text, "_mtplx_draft_lm_head", None)
    if head is not None and head is getattr(text, "_mtplx_frspec_draft_head", None) and full_head():
        return getattr(text, "_mtplx_frspec_saved_head", None) or head
    return head


def clear() -> None:
    """No guard for the request starting on this thread."""

    _ACTIVE.set(None)


def _number(name: str, default: float, kind=float):
    raw = (os.environ.get(f"{ENV}_{name}") or "").strip()
    try:
        return kind(raw) if raw else default
    except ValueError:
        return default


def _in_table(head: Any) -> np.ndarray | None:
    """Bool per vocabulary row: the row is in the compact table."""

    ids = getattr(head, "_host_ids", None)
    rows = int(getattr(head, "_vocab_rows", 0) or 0)
    digest = str(getattr(head, "_ranked_digest", ""))
    if ids is None or rows <= 0 or not digest:
        return None
    key = (rows, digest)
    with _LOCK:
        mask = _MASKS.get(key)
        if mask is None:
            mask = np.zeros(rows, dtype=bool)
            mask[np.asarray(ids, dtype=np.int64)] = True
            mask.setflags(write=False)
            _MASKS[key] = mask
    return mask


class Guard:
    """The window and the mode of one request."""

    def __init__(self, in_table: np.ndarray, *, window: int, enter: float, exit: float, min_observed: int) -> None:
        self.in_table = in_table
        self.window = deque(maxlen=max(1, int(window)))
        self.enter = float(enter)
        self.exit = float(exit)
        self.min_observed = max(1, min(int(min_observed), self.window.maxlen))
        self.outside_in_window = 0
        self.full = False
        self.seen = 0
        self.committed = 0
        self.outside = 0
        self.switches_to_full = 0
        self.switches_to_compact = 0
        self.seeded_full = False
        self.first_switch_at: int | None = None
        self._closed = False
        _ACTIVE.set(weakref.ref(self))

    def _outside(self, token: int) -> bool:
        return not (0 <= token < self.in_table.shape[0] and bool(self.in_table[token]))

    def _push(self, outside: bool) -> None:
        if len(self.window) == self.window.maxlen and self.window[0]:
            self.outside_in_window -= 1
        self.window.append(outside)
        self.outside_in_window += int(outside)

    def _decide(self) -> bool:
        n = len(self.window)
        if n < self.min_observed:
            return False
        share = self.outside_in_window / n
        if not self.full and share >= self.enter:
            self.full = True
            self.switches_to_full += 1
        elif self.full and n == self.window.maxlen and share <= self.exit:
            self.full = False
            self.switches_to_compact += 1
        else:
            return False
        if self.first_switch_at is None:
            self.first_switch_at = self.committed
        return True

    def seed(self, prompt_ids: Iterable[int]) -> bool:
        """Fill the window from the prompt's last tokens; True if that already moves the request."""

        tail = list(prompt_ids)[-self.window.maxlen:]
        for token in tail:
            self._push(self._outside(int(token)))
        changed = self._decide()
        # A seeded start is not a switch inside the request.
        if changed and self.full:
            self.switches_to_full -= 1
            self.seeded_full = True
            self.first_switch_at = None
        return changed

    def observe(self, tokens: list[int]) -> bool:
        """Take the newly committed tokens; True if the request changes head."""

        if len(tokens) <= self.seen:
            return False
        changed = False
        for token in tokens[self.seen:]:
            outside = self._outside(int(token))
            self._push(outside)
            self.committed += 1
            self.outside += int(outside)
            changed = self._decide() or changed
        self.seen = len(tokens)
        return changed

    def report(self) -> dict[str, Any]:
        return {
            "head_at_end": "full" if self.full else "compact",
            "seeded_full": self.seeded_full,
            "switches_to_full": self.switches_to_full,
            "switches_to_compact": self.switches_to_compact,
            "first_switch_at_token": self.first_switch_at,
            "committed_tokens": self.committed,
            "outside_table": self.outside,
            "window": self.window.maxlen,
            "enter": self.enter,
            "exit": self.exit,
        }

    def close(self) -> dict[str, Any]:
        report = self.report()
        if self._closed:
            return report
        self._closed = True
        ref = _ACTIVE.get()
        if ref is not None and ref() is self:
            _ACTIVE.set(None)
        with _LOCK:
            _TOTALS["requests"] += 1
            _TOTALS["requests_on_full_head"] += int(self.seeded_full or self.switches_to_full > 0)
            _TOTALS["switches_to_full"] += self.switches_to_full
            _TOTALS["switches_to_compact"] += self.switches_to_compact
            _TOTALS["seeded_full"] += int(self.seeded_full)
            _TOTALS["committed_tokens"] += self.committed
            _TOTALS["outside_table"] += self.outside
        return report


def open_for(rt: Any) -> Guard | None:
    """A guard for this request, or None: switched off, or no compact table with its full head is live."""

    if not enabled():
        return None
    model = getattr(rt, "model", None)
    text = getattr(model, "language_model", None) or model
    compact = getattr(text, "_mtplx_frspec_draft_head", None)
    full = getattr(text, "_mtplx_frspec_saved_head", None)
    if compact is None or full is None or getattr(text, "_mtplx_draft_lm_head", None) is not compact:
        return None
    return for_head(compact)


def for_head(compact: Any, *, enter: float = ENTER, exit: float = EXIT) -> Guard | None:
    """A guard over ``compact``'s table, or None: switched off, or no such table."""

    mask = _in_table(compact) if enabled() else None
    if mask is None:
        return None
    return Guard(
        mask,
        window=_number("WINDOW", WINDOW, int),
        enter=_number("ENTER", enter),
        exit=_number("EXIT", exit),
        min_observed=_number("MIN_OBSERVED", MIN_OBSERVED, int),
    )


def totals() -> dict[str, int]:
    with _LOCK:
        return dict(_TOTALS)


def reset_for_tests() -> None:
    with _LOCK:
        for key in _TOTALS:
            _TOTALS[key] = 0
    _ACTIVE.set(None)


__all__ = ["ENV", "Guard", "clear", "enabled", "for_head", "full_head", "open_for", "totals"]
