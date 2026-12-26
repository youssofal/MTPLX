"""Exact-match memoization for chat prompt encoding.

Template render + BPE tokenization of the full message list runs on every
request and grows linearly with prompt size (Python-side wall time ahead of
any GPU work, i.e. pure TTFT tax). Agent clients (OpenCode/Pi/Claude Code)
resend byte-identical prefixes every turn, and warm-prefix session-bank hits
still paid a full re-encode of the entire transcript before the bank lookup
could even run.

This cache memoizes the FINAL token ids keyed on every input that affects
encoding. It is content-keyed (full messages/tools payload hashed), so two
requests that differ anywhere — including inside image payloads — never
share an entry. Hits return a copy.

Env: MTPLX_CHAT_ENCODE_CACHE=off disables; MTPLX_CHAT_ENCODE_CACHE_ENTRIES
overrides capacity (default 128).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import threading
import weakref
from array import array
from bisect import bisect_right
from collections import OrderedDict
from typing import Any, Callable

from mtplx.token_ids import TokenList, token_array
from mtplx.token_prefix import common_prefix_len


def _env_flag_on(name: str, default: str = "on") -> bool:
    return str(os.environ.get(name, default)).strip().lower() not in (
        "off",
        "0",
        "false",
        "no",
    )


class ChatEncodeCache:
    # Ids are kept as int32 arrays, 4 bytes a token, and bounded in all: as
    # tuples of Python integers, 64 turns of a 200K-token conversation held 1 GB.
    MAX_TOKENS = 1 << 22

    def __init__(self, max_entries: int | None = None) -> None:
        if max_entries is None:
            try:
                max_entries = int(os.environ.get("MTPLX_CHAT_ENCODE_CACHE_ENTRIES", "128"))
            except ValueError:
                max_entries = 128
        self.max_entries = max(1, max_entries)
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[array, dict[str, Any]]] = OrderedDict()
        self._stored_tokens = 0
        self.hits = 0
        self.misses = 0

    @staticmethod
    def enabled() -> bool:
        return _env_flag_on("MTPLX_CHAT_ENCODE_CACHE")

    @staticmethod
    def make_key(
        *,
        tokenizer_key: str,
        payload: dict[str, Any],
    ) -> str:
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        return (
            tokenizer_key
            + ":"
            + hashlib.sha256(blob.encode("utf-8", errors="surrogatepass")).hexdigest()
        )

    def get(self, key: str) -> tuple[list[int], dict[str, Any]] | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            ids, observability = entry
        return ids.tolist(), dict(observability)

    def put(self, key: str, ids: list[int], observability: dict[str, Any]) -> None:
        try:
            entry = (array("i", ids), dict(observability))
        except OverflowError:
            return
        with self._lock:
            previous = self._entries.pop(key, None)
            if previous is not None:
                self._stored_tokens -= len(previous[0])
            self._entries[key] = entry
            self._stored_tokens += len(entry[0])
            while len(self._entries) > self.max_entries or (
                self._stored_tokens > self.MAX_TOKENS and len(self._entries) > 1
            ):
                _, (dropped, _) = self._entries.popitem(last=False)
                self._stored_tokens -= len(dropped)

    def clear(self) -> int:
        with self._lock:
            cleared = len(self._entries)
            self._entries.clear()
            self._stored_tokens = 0
            return cleared

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "hits": self.hits,
                "misses": self.misses,
            }


GLOBAL_CHAT_ENCODE_CACHE = ChatEncodeCache()


class ChatSegmentEncodeMemo:
    """Token ids per segment of a segmented chat encode.

    The whole-payload cache above misses on every new agent turn, because
    the transcript grew. The segmented encoder
    (``_encode_rendered_chat_text_segmented``) already tokenizes each
    segment on its own and concatenates the results, so a segment's ids
    depend only on the tokenizer and the segment's exact text. Memoizing
    them lets a new turn tokenize only the segments it has not seen yet.

    Keys are the tokenizer identity plus a SHA-256 of the segment text, so
    the text itself is not retained. Ids are stored as int32 arrays (4 bytes
    per token). The memo is bounded by total stored tokens and by entry
    count; least recently used entries go first.

    Env: MTPLX_CHAT_SEGMENT_MEMO=off disables; MTPLX_CHAT_SEGMENT_MEMO_TOKENS
    overrides the token budget (default 4,194,304, about 16 MB of ids: several
    agents with long conversations, or one that fills a 1M window).
    """

    DEFAULT_MAX_TOKENS = 1 << 22
    MAX_ENTRIES = 1 << 16

    def __init__(self, max_tokens: int | None = None) -> None:
        if max_tokens is None:
            max_tokens = _env_int(
                "MTPLX_CHAT_SEGMENT_MEMO_TOKENS", self.DEFAULT_MAX_TOKENS
            )
        self.max_tokens = max(1, max_tokens)
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, array] = OrderedDict()
        self._stored_tokens = 0
        self.hits = 0
        self.misses = 0

    @staticmethod
    def enabled() -> bool:
        return _env_flag_on("MTPLX_CHAT_SEGMENT_MEMO")

    @staticmethod
    def make_key(*, tokenizer_key: str, text: str) -> str:
        digest = hashlib.sha256(text.encode("utf-8", errors="surrogatepass"))
        return tokenizer_key + ":" + digest.hexdigest()

    def get(self, key: str) -> list[int] | None:
        with self._lock:
            ids = self._entries.get(key)
            if ids is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
        return ids.tolist()

    def put(self, key: str, ids: list[int]) -> None:
        if len(ids) > self.max_tokens:
            return
        try:
            stored = array("i", ids)
        except OverflowError:
            return
        with self._lock:
            self._forget(key)
            self._entries[key] = stored
            self._stored_tokens += len(stored)
            self._evict_to_bounds()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "tokens": self._stored_tokens,
                "hits": self.hits,
                "misses": self.misses,
            }

    def clear(self) -> int:
        with self._lock:
            cleared = len(self._entries)
            self._entries.clear()
            self._stored_tokens = 0
            return cleared

    def _forget(self, key: str) -> None:
        previous = self._entries.pop(key, None)
        if previous is not None:
            self._stored_tokens -= len(previous)

    def _evict_to_bounds(self) -> None:
        while (
            self._stored_tokens > self.max_tokens
            or len(self._entries) > self.MAX_ENTRIES
        ):
            _, evicted = self._entries.popitem(last=False)
            self._stored_tokens -= len(evicted)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


GLOBAL_CHAT_SEGMENT_MEMO = ChatSegmentEncodeMemo()

# A shorter piece is tokenized about as fast as it is looked up.
_REMEMBERED_MIN_CHARS = 64
# A longer one that grows at its end is remembered in runs of about this size.
_REMEMBERED_RUN_CHARS = 8192
_remembering_serial = itertools.count()


def line_runs(text: str, chars: int = _REMEMBERED_RUN_CHARS) -> list[str]:
    """``text`` in runs of ``chars`` and a line's rest, cut only after a newline
    that a visible ASCII character follows. Where the runs end depends on the
    text before them alone, so a text that grew keeps all but its last run."""

    runs: list[str] = []
    start = 0
    while len(text) - start > chars:
        cut = text.find("\n", start + chars) + 1
        while cut and not "!" <= text[cut : cut + 1] <= "~":
            cut = text.find("\n", cut) + 1
        if not cut:
            break
        runs.append(text[start:cut])
        start = cut
    runs.append(text[start:])
    return runs


def remembering(
    encode: Callable[[str], list[int]], *, in_line_runs: bool = False
) -> Callable[[str], list[int]]:
    """``encode``, remembering the ids of the pieces it has encoded.

    ``in_line_runs``: the tokenizer gives a text the ids of its ``line_runs``
    one after another, so a long piece is remembered run by run. A safety
    check of an agent's client is one message with the whole transcript in
    it, one action longer each time.

    For a tokenizer that never changes once built: its ids depend on the text
    alone. Agent clients send the whole conversation every turn, and with this
    only its new pieces are tokenized. All of it, 120K tokens, took 100 ms and
    more before each first token and again for the save after the answer.
    """

    tokenizer_key = f"remembering-{next(_remembering_serial)}"
    memo = GLOBAL_CHAT_SEGMENT_MEMO

    def encode_piece(text: str) -> list[int]:
        if len(text) < _REMEMBERED_MIN_CHARS or not memo.enabled():
            return encode(text)
        key = memo.make_key(tokenizer_key=tokenizer_key, text=text)
        ids = memo.get(key)
        if ids is None:
            ids = encode(text)
            memo.put(key, ids)
        return ids

    def encode_runs(text: str) -> list[int]:
        if len(text) <= _REMEMBERED_RUN_CHARS:
            return encode_piece(text)
        ids: list[int] = []
        for run in line_runs(text):
            ids += encode_piece(run)
        return ids

    return encode_runs if in_line_runs else encode_piece


class PieceMemo:
    """Token ids of prompts written as pieces, with the start they share copied.

    A chat encoder writes its prompt as a list of pieces: the id of a control
    token, or a text that is tokenized on its own. The prompt's ids are its
    pieces' ids one after another, so the leading pieces a prompt shares with
    a recent one give the same ids, and one slice copies them. Agent clients
    send the whole conversation every turn and only its end is new: at 120K
    tokens this takes the encode from 12 ms to under 2. The pieces themselves
    are compared, so a conversation can never receive another's ids.

    ``encode`` must depend on the text alone: a tokenizer that never changes
    once built.
    """

    # Of all the prompts kept: four conversations of 200K tokens, each with
    # the client's rendering and the one put back on the model's own tokens.
    MAX_TOKENS = 1 << 21
    MAX_PROMPTS = 16
    # The end of a prompt that its next turn rewrites: the open answer.
    _OPEN_END = 8

    def __init__(self, encode: Callable[[str], list[int]]) -> None:
        self._encode = encode
        self._lock = threading.Lock()
        # (pieces, ids, where each piece's ids start), oldest first.
        self._recent: list[tuple[list[int | str], list[int], list[int]]] = []
        _PIECE_MEMOS.add(self)

    def encode(
        self, pieces: list[int | str]
    ) -> tuple[list[int], list[int], dict[str, int]]:
        """The ids; for every piece where its ids start (one more: the end);
        and what was copied, as the request log's ``chat_segment_memo``."""

        with self._lock:
            recent = list(self._recent)
        shared, source = 0, None
        for entry in reversed(recent):
            run = common_prefix_len(entry[0], pieces)
            if run > shared:
                shared, source = run, entry
        if source is None:
            ids, starts = [], [0]
        else:
            starts = source[2][: shared + 1]
            ids = source[1][: starts[-1]]
        reuse = {
            "hits": shared, "misses": len(pieces) - shared, "reused_tokens": len(ids)
        }
        for piece in pieces[shared:]:
            if isinstance(piece, str):
                ids += self._encode(piece)
            else:
                ids.append(piece)
            starts.append(len(ids))
        entry = (pieces, ids, starts)
        with self._lock:
            if source is not None and shared >= len(source[0]) - self._OPEN_END:
                # The same conversation, one turn on.
                self._recent = [kept for kept in self._recent if kept is not source]
            self._recent.append(entry)
            while len(self._recent) > self.MAX_PROMPTS or (
                len(self._recent) > 1
                and sum(len(kept[1]) for kept in self._recent) > self.MAX_TOKENS
            ):
                self._recent.pop(0)
        return TokenList(ids), starts, reuse

    def clear(self) -> int:
        with self._lock:
            cleared = len(self._recent)
            self._recent = []
            return cleared


class TurnTextMemo:
    """The text of a conversation's ids, every finished turn decoded once.

    A session's committed ids grow at their end, and all of their text is
    read before a turn's first token and again twice after its answer: 18 ms
    a time at 120K tokens. Where decoding joins each token's own bytes (byte
    level BPE), the text after a turn's closing token does not depend on what
    stands before it, so ids that begin with the finished turns of a stream
    read before begin with its text. The ids themselves are compared, so
    nothing can be mistaken.
    """

    # Of all the streams kept, 8 bytes of ids and about 4 of text a token.
    MAX_TOKENS = 1 << 20
    MAX_STREAMS = 32

    def __init__(self, close_id: int) -> None:
        self._close_id = int(close_id)
        self._lock = threading.Lock()
        # (ids, text, where each finished turn ends in the ids, and in the text), oldest first.
        self._recent: list[tuple[array, str, list[int], list[int]]] = []
        _PIECE_MEMOS.add(self)

    def text(self, ids: list[int] | tuple[int, ...], decode: Callable[[Any], str]) -> str:
        numbers = token_array(ids)
        with self._lock:
            recent = list(self._recent)
        turns, source = 0, None
        for entry in reversed(recent):
            shared = bisect_right(entry[2], common_prefix_len(entry[0], numbers))
            if shared and (source is None or entry[2][shared - 1] > source[2][turns - 1]):
                turns, source = shared, entry
        ends, marks, parts = [], [], []
        if source is not None:
            ends, marks = source[2][:turns], source[3][:turns]
            parts.append(source[1][: marks[-1]])
        start, length = (ends[-1], marks[-1]) if ends else (0, 0)
        while True:
            try:
                end = ids.index(self._close_id, start) + 1
            except ValueError:
                break
            parts.append(decode(ids[start:end]))
            start, length = end, length + len(parts[-1])
            ends.append(end)
            marks.append(length)
        if ends and (source is None or len(ends) > turns):
            self._keep((numbers, "".join(parts), ends, marks), source, turns)
        if start < len(ids):
            parts.append(decode(ids[start:]))
        return "".join(parts)

    def _keep(self, entry: Any, source: Any, turns: int) -> None:
        with self._lock:
            if source is not None and turns == len(source[2]):
                # The same conversation, one turn on.
                self._recent = [kept for kept in self._recent if kept is not source]
            self._recent.append(entry)
            while len(self._recent) > self.MAX_STREAMS or (
                len(self._recent) > 1
                and sum(len(kept[0]) for kept in self._recent) > self.MAX_TOKENS
            ):
                self._recent.pop(0)

    def clear(self) -> int:
        with self._lock:
            cleared = sum(len(kept[2]) for kept in self._recent)
            self._recent = []
            return cleared


# Every memory of what chats said, Inkling's too (``protocol.ReadTurns``): "Clear cache" empties them.
_PIECE_MEMOS: "weakref.WeakSet[Any]" = weakref.WeakSet()


def clear_piece_memos() -> int:
    return sum(memo.clear() for memo in list(_PIECE_MEMOS))
