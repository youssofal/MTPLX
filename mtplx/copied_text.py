# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Copied text: the engine's copy lane, made for one answer (native/engine/copy_lane.h).

An answer often repeats its chat or itself. The lane finds the passage, spells out how the answer goes on with it, and
says when checking that is a better bet than an ordinary round. This module only brings together what a lane starts
with: the model's words as text, once a tokenizer, and what rounds cost here, as the last answer left it.

Drafting from the prompt came to MTPLX with lBroth (#151), long copied blocks and the search after a small change with
johninthewinter (#375).
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any, Mapping, Sequence

import numpy as np

from .engine import runtime as _engine
from .token_ids import kept_token_array, token_numbers

_LOCK = threading.Lock()
_COSTS = "_mtplx_copy_costs"


def enabled() -> bool:
    """On unless MTPLX_CONTEXT_COPY says 0, false or off."""

    return (os.environ.get("MTPLX_CONTEXT_COPY") or "").strip().lower() not in {"0", "false", "off", "no"}


def speller(tokenizer: Any) -> Any:
    """The model's tokens as text, made once and kept on the tokenizer (0.15 s: at the start, before anybody waits). None,
    and only passages with the very same tokens are found, when the bytes of its pieces are not known."""

    if tokenizer is None or not enabled():
        return None
    with _LOCK:
        if "_mtplx_speller" not in vars(tokenizer):
            object.__setattr__(tokenizer, "_mtplx_speller", _make_speller(tokenizer))
        return vars(tokenizer)["_mtplx_speller"]


def _make_speller(tokenizer: Any) -> Any:
    native = _engine.native_module()
    if native is None:
        return None
    inner = getattr(tokenizer, "_tokenizer", tokenizer)
    if hasattr(inner, "_vocab_bytes"):  # Tekken: control tokens first, then the pieces
        pieces = [None] * inner.num_special_tokens + inner._vocab_bytes
        return native.CopySpeller(pieces, **_cut(inner.pattern))
    rust = getattr(inner, "backend_tokenizer", None)
    marks = set(inner.get_added_vocab().values()) if hasattr(inner, "get_added_vocab") else ()

    def words() -> dict[str, int]:
        """Every piece but the marks of a chat, which some vocabularies hold among their pieces."""

        return {piece: word for piece, word in rust.get_vocab(with_added_tokens=False).items() if word not in marks}

    try:
        decoder = json.loads(rust.decoder.__getstate__())
        steps = [step["type"] for step in decoder.get("decoders", [decoder])]
        if steps == ["ByteLevel"]:
            return native.CopySpeller.of(words(), **_cut(rust.pre_tokenizer.__getstate__().decode()))
        if steps == ["Replace", "ByteFallback", "Fuse"]:
            return native.CopySpeller.of(words(), byte_level=False, digits=0)
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    return None


def _cut(pattern: str) -> dict[str, Any]:
    """How a vocabulary's own pattern cuts text, as far as models differ in it."""

    return {"digits": 3 if "{1,3}" in pattern else 1, "grouped": "{3})*" in pattern, "cased": "p{Lu}" in pattern}


def lane(
    rt: Any,
    chat: Sequence[int],
    widths: Sequence[int],
    *,
    control: int,
    mode: str = "",
    steady: bool = False,
    first: Mapping[int, float] | None = None,
) -> Any:
    """A lane that has read ``chat``. ``widths`` are the rows of the rounds this model has compiled, ``control`` the first
    token id that is never copied. ``steady``: the clock never decides, so a chosen seed gives the same answer again.
    ``first``: what a round of so many rows costs in ordinary rounds where none was timed on this Mac yet."""

    costs = None if steady else getattr(rt, _COSTS, {}).get(mode)
    if first:
        usual = costs[0] if costs else 40.0  # only the ratios count
        costs = {0: usual, **{rows: usual * cost for rows, cost in first.items()}, **(costs or {})}
    made = _engine.native_module().CopyLane(
        tuple(widths),
        costs,
        speller=speller(getattr(rt, "tokenizer", None)),
        control=control,
        steady=steady,
    )
    made.read(chat if (numbers := kept_token_array(chat)) is None else numbers)
    return made


class Carried:
    """How far the copied passages of an answer carry before they break, and with that the most rows a round should have.

    The lane judges every word ahead by passages that held as long, and a file in which one name changes in every other
    line has none: it went on asking for 104 rows there and kept fifteen words of them, 5 to 10% slower than with
    rounds of 8. ``price``: what a round of so many rows costs, in rounds of the usual size."""

    def __init__(self, price: Mapping[int, float]) -> None:
        self._price, self._words, self._breaks, self._run, self._broke = dict(price), 50.0, 0.5, 0, False

    def most(self) -> int:
        """The rows that bring the most words for their price if the next words break as often as the last ones did.
        Until a passage has broken nothing is known, and the lane alone decides."""

        if not self._broke:
            return max(self._price)
        stands = 1 - self._breaks / (self._words + self._run + self._breaks)
        return max(self._price, key=lambda rows: (1 - stands**rows) / self._price[rows])

    def saw(self, rows: int, kept: int) -> None:
        """A copied round of ``rows`` kept ``kept`` words. With every break the ones before it count a fifth less."""

        self._run += kept
        if kept < rows - 1:
            self._words, self._breaks = 0.8 * self._words + self._run, 0.8 * self._breaks + 1
            self._run, self._broke = 0, True


def index_of(rt: Any, words: Sequence[int]) -> Any:
    """What already stands of the index of these words, for a saved chat to keep: its next turn, and every agent with the
    same beginning, files only what is new. It goes when nobody keeps it. Nothing is made here."""

    native = _engine.native_module() if _engine.enabled() else None
    if native is None or not native.copy_blocks():
        return None
    numbers = token_numbers(words)
    # A saved chat calls the rows of a picture by numbers too wide for a word. What stands before the first one is kept.
    wide = np.flatnonzero(numbers >> 31)
    spelled = getattr(getattr(rt, "tokenizer", None), "_mtplx_speller", None)
    return native.copy_chat(numbers[: wide[0]] if wide.size else numbers, spelled)


def remember(rt: Any, used: Any, mode: str = "") -> None:
    """What rounds cost on this Mac, for the model's next answer."""

    costs = used.stats()["costs_ms"]
    if len(costs) > 1:
        object.__setattr__(rt, _COSTS, {**getattr(rt, _COSTS, {}), mode: costs})
