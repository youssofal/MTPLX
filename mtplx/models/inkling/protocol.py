"""The publisher's typed message records mapped to the serving layer's content channels."""

import json
import re
import threading
from bisect import bisect_left
from collections import OrderedDict

import numpy as np

from mtplx.chat_encode_cache import _PIECE_MEMOS
from mtplx.token_ids import TokenList, TokenTuple, as_token_list, token_array, token_numbers

CONTROL = re.compile(
    r"<\|(?:message_\w+|content_\w+|end_message|unused_200054|begin_of_text)\|>"
)
ANSWER_OPENING = "<|message_model|><|content_text|>"


def literal(text):
    return CONTROL.sub(lambda match: match.group().replace("<|", "< |", 1), text)


def prepare_message(message, images, fetch_image):
    item = (
        dict(message)
        if isinstance(message, dict)
        else message.model_dump(exclude_none=True)
    )
    content = item.get("content")
    if isinstance(content, str):
        item["content"] = literal(content)
    elif isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append({"type": "text", "text": literal(part)})
            elif part.get("type") in ("image_url", "input_image"):
                locator = part.get("image_url")
                url = locator.get("url") if isinstance(locator, dict) else locator
                images.append(fetch_image(str(url or "")))
                parts.append({"type": "image"})
            elif part.get("type") in ("text", "input_text"):
                parts.append(
                    {"type": "text", "text": literal(str(part.get("text", "")))}
                )
            else:
                raise ValueError(
                    f"Unsupported Inkling content part: {part.get('type')}"
                )
        item["content"] = parts
    if isinstance(message, dict):
        return item
    return message.model_copy(update={"content": item.get("content")})


def name_results(messages, template):
    """Put on every tool result the name of the call it answers.

    The template writes that name into the result's header. Without it on
    the message it goes through the whole chat, for every result: half a
    million steps in a chat of 500 calls, at every turn. Only for a template
    that takes the message's own name first and otherwise joins the names of
    all calls with the result's id, as the publisher's does.
    """
    if not (
        isinstance(template, str)
        and "message.name is defined and message.name" in template
        and "tc.id == message.tool_call_id" in template
    ):
        return
    names = {}
    for item in messages:
        if item.get("role") == "assistant":
            for call in item.get("tool_calls") or []:
                if isinstance(call.get("id"), str):
                    names.setdefault(call["id"], []).append(call["function"].get("name"))
    for item in messages:
        called = item.get("tool_call_id")
        if item.get("role") == "tool" and called and isinstance(called, str) and not item.get("name"):
            found = names.get(called)
            if found and all(isinstance(name, str) for name in found):
                item["name"] = "".join(found)


def encode(
    tokenizer,
    messages,
    *,
    tools,
    effort,
    thinking,
    strip_reasoning,
    add_generation_prompt,
    grammar=False,
    encode_text=None,
):
    """The ids of the pack's chat template for `messages`.

    The template leaves the opening of the reply to the model, which may open a thought even at
    level 0. Nobody sees that thought, and a short limit left nothing to show. A prompt that asks
    for neither thought nor tools therefore ends with the opening of the visible answer, written
    as the next turn's render writes it. A `grammar` writes that opening itself.

    `encode_text` turns the written chat into ids (the server's keeps the messages it has seen);
    without it the tokenizer reads all of it."""
    normalized = []
    for message in messages:
        item = (
            dict(message)
            if isinstance(message, dict)
            else message.model_dump(exclude_none=True)
        )
        if item.get("role") == "developer":
            item["role"] = "system"
        if strip_reasoning:
            item.pop("reasoning_content", None)
        calls = []
        for call in item.get("tool_calls") or []:
            function = dict(call["function"])
            args = function.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args or "{}")
            if not isinstance(args, dict):
                raise ValueError("Inkling tool arguments must be a JSON object")
            calls.append({**call, "function": {**function, "arguments": args}})
        if calls:
            item["tool_calls"] = calls
        normalized.append(item)
    name_results(normalized, getattr(tokenizer, "chat_template", None))
    rendered = tokenizer.apply_chat_template(
        normalized,
        tools=tools,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        reasoning_effort=(effort or "high") if thinking else "none",
    )
    if add_generation_prompt and not (thinking or tools or grammar):
        rendered += ANSWER_OPENING
    if encode_text is not None:
        return encode_text(rendered)
    return tokenizer.encode(rendered, add_special_tokens=False)


# A call the server can read as it comes: its name, then its arguments.
_CALL_BEGINS_RE = re.compile(r'\s*\{\s*"name"\s*:\s*("(?:[^"\\]|\\.)*")\s*,\s*"args"\s*:(?=\s*\{)')


class Channels:
    """Streaming state machine. Text and reasoning stream immediately, tool JSON commits at its delimiter.
    With ``live`` a call streams too, from its arguments on."""

    def __init__(self, tokenizer, live=False):
        self.ids = {
            int(tokenizer.convert_tokens_to_ids("<|" + name + "|>")): name
            for name in (
                "message_model",
                "content_text",
                "content_thinking",
                "content_invoke_tool_json",
                "content_invoke_tool_text",
                "end_message",
                "content_model_end_sampling",
            )
        }
        self.mode = "text"
        self.payload = []
        self.live = live
        self.begun = False

    def _content(self, text):
        if self.mode in ("header", "tool"):
            self.payload.append(text)
            if self.begun:
                return text
            if self.live and self.mode == "tool":
                body = "".join(self.payload)
                begin = _CALL_BEGINS_RE.match(body)
                if begin is not None:
                    self.begun = True
                    return f'<tool_call>{{"name":{begin[1]},"arguments":' + body[begin.end():]
            return ""
        return text

    def _close(self):
        if self.begun:
            self.begun = False
            return "</tool_call>"
        if self.mode == "reasoning":
            return "</think>"
        if self.mode == "tool" and self.payload:
            body = "".join(self.payload)
            try:
                call = json.loads(body)
            except json.JSONDecodeError:
                return body
            if (
                isinstance(call, dict)
                and isinstance(call.get("name"), str)
                and isinstance(call.get("args"), dict)
            ):
                return (
                    "<tool_call>"
                    + json.dumps(
                        {"name": call["name"], "arguments": call["args"]},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "</tool_call>"
                )
            return body
        return ""

    def feed(self, tokens, decode, flush):
        pieces, text_ids = [], []
        for token in tokens:
            kind = self.ids.get(int(token))
            if kind is None:
                text_ids.append(token)
                continue
            pieces.append(self._content(decode(text_ids) + flush()))
            text_ids.clear()
            pieces.append(self._close())
            self.payload = []
            self.mode = {
                "message_model": "header",
                "content_thinking": "reasoning",
                "content_invoke_tool_json": "tool",
                "content_invoke_tool_text": "text",
            }.get(kind, "text")
            if self.mode == "reasoning":
                pieces.append("<think>")
        pieces.append(self._content(decode(text_ids)))
        return "".join(pieces)

    def finish(self, flush):
        result = self._content(flush())
        # A call that broke off stays open.
        result += "" if self.begun else self._close()
        self.mode, self.payload, self.begun = "text", [], False
        return result


def completion_text(tokenizer, tokens):
    channels = Channels(tokenizer)
    return channels.feed(
        tokens, lambda ids: tokenizer.decode(ids) if ids else "", lambda: ""
    ) + channels.finish(lambda: "")


# The session bank holds an answer as the ids the model wrote. The client sends that turn back
# as parsed fields and the chat template renders them again (each argument through `tojson`,
# keys sorted), so the next prompt can leave the bank anywhere inside the answer even when it
# means exactly the same thing: the model wrote a run with a token split the encoder never makes
# (a 60-character `=` banner begun with ` =` where the encoder writes ` ` + `========`), escaped a
# character the template writes raw, or ordered keys differently. Everything after that point
# was read again: 65.5 s and 128.9 s to the first token after two big file writes in a Pi
# session. `splice_committed` compares the prompt with the bank one assistant turn at a time,
# framed by the control tokens neither side can write as text, and serves the bank's ids for
# every turn that says the same thing, so only the new tokens are read.

_HEADERS = ("message_user", "message_model", "message_system", "message_tool")
_OPENERS = ("content_text", "content_image", "content_thinking", "content_tool_error",
            "content_xml", "content_invoke_tool_json", "content_invoke_tool_text")
_MARKS = ("end_message", "content_model_end_sampling", "begin_of_text", "endoftext")
_VISIBLE = ("content_text", "content_invoke_tool_text", "content_tool_error")


class Dialect:
    """The control-token ids of Inkling's chat format for one tokenizer."""

    def __init__(self, tokenizer):
        ids = {name: tokenizer.convert_tokens_to_ids("<|" + name + "|>")
               for name in _HEADERS + _OPENERS + _MARKS}
        if not all(isinstance(value, int) for value in ids.values()) or len(set(ids.values())) != len(ids):
            raise ValueError("the tokenizer does not carry Inkling's control tokens")
        self.model = ids["message_model"]
        self.end = ids["end_message"]
        self.turn_end = ids["content_model_end_sampling"]
        self.thinking = ids["content_thinking"]
        self.tool_json = ids["content_invoke_tool_json"]
        self.visible = frozenset(ids[name] for name in _VISIBLE)
        self.openers = frozenset(ids[name] for name in _OPENERS)
        self.others = tuple(ids[name] for name in ("message_user", "message_system", "message_tool"))
        special = getattr(tokenizer, "all_special_ids", None) or ()
        self.control = frozenset(ids.values()).union(int(token) for token in special)
        self.turns = ReadTurns()


def dialect(tokenizer):
    """The tokenizer's `Dialect`, built once per tokenizer."""
    found = getattr(tokenizer, "_mtplx_inkling_dialect", None)
    if found is None:
        found = Dialect(tokenizer)
        try:
            tokenizer._mtplx_inkling_dialect = found
        except AttributeError:
            pass  # a tokenizer that takes no attributes builds it per call
    return found


def same_value(left, right):
    """Whether two parsed JSON values are the same value: types count (a string is never a
    number, `true` is never `1`), except that 1 and 1.0 are one JSON number."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict):
        return (isinstance(right, dict) and left.keys() == right.keys()
                and all(same_value(left[key], right[key]) for key in left))
    if isinstance(left, list):
        return (isinstance(right, list) and len(left) == len(right)
                and all(same_value(a, b) for a, b in zip(left, right)))
    return type(left) is type(right) and left == right


def _unique_keys(pairs):
    found = {}
    for key, value in pairs:
        if key in found:
            raise ValueError(f"duplicate key {key!r}")
        found[key] = value
    return found


def _tool_call(text):
    """The `{"name": ..., "args": {...}}` payload of a tool-call segment, or None when the text
    is not one. A repeated key makes the meaning depend on the parser, so it is none."""
    try:
        value = json.loads(text, object_pairs_hook=_unique_keys)
    except ValueError:
        return None
    if isinstance(value, dict) and isinstance(value.get("name"), str) and isinstance(value.get("args"), dict):
        return value
    return None


def _text(tokenizer, ids):
    """A segment's text, or None when it cannot be compared as text: an image row, or a split
    multi-byte character."""
    if not ids:
        return ""
    from mtplx.vision.splice import is_image_key

    if is_image_key(max(ids)):
        return None
    text = tokenizer.decode(list(ids))
    if not isinstance(text, str) or "\ufffd" in text:
        return None
    return text


def _segments(stream, start, stop, words):
    """(opener, header ids, payload ids, closed) for each segment of the assistant turn
    `stream[start:stop]` (its closing marker excluded), or None when the span is not a run of
    model segments. Only the last one may be open: an answer cut at its length."""
    segments = []
    at = start
    while at < stop:
        if stream[at] != words.model:
            return None
        opener = at + 1
        while opener < stop and stream[opener] not in words.control:
            opener += 1
        if opener == stop or stream[opener] not in words.openers:
            return None
        try:
            close = stream.index(words.end, opener + 1, stop)
        except ValueError:
            close = stop
        payload = stream[opener + 1 : close]
        if not words.control.isdisjoint(payload):
            return None
        segments.append((stream[opener], stream[at + 1 : opener], payload, close < stop))
        at = close + 1 if close < stop else stop
    return segments


class _Turn:
    """What an assistant turn says: its reasoning, its visible text, its tool calls (name and
    parsed payload, in order) and any assistant name on its other segments."""

    __slots__ = ("reasoning", "visible", "calls", "names", "open_tail")

    def __init__(self, reasoning, visible, calls, names, open_tail):
        self.reasoning, self.visible, self.calls = reasoning, visible, calls
        self.names, self.open_tail = names, open_tail


def _read_turn(stream, start, stop, words, tokenizer):
    segments = _segments(stream, start, stop, words)
    if segments is None:
        return None
    reasoning, visible, calls, names = [], [], [], set()
    for opener, header, payload, closed in segments:
        name, text = _text(tokenizer, header), _text(tokenizer, payload)
        if name is None or text is None:
            return None
        if opener == words.tool_json:
            call = _tool_call(text) if closed else None
            if call is None:
                return None
            calls.append((name, call))
            continue
        if name:
            names.add(name)
        if opener == words.thinking:
            reasoning.append(text)
        elif opener in words.visible:
            visible.append(text)
        else:
            return None
    return _Turn("".join(reasoning), "".join(visible), calls, names,
                 bool(segments) and not segments[-1][3])


class ReadTurns:
    """What answers say, by their ids, for the chats that come again.

    A client that leaves the thinking out differs from the stored stream in
    every answer. So each next turn read all answers of the chat again, from
    both sides: 217 of them, twice, at 160,000 tokens, and only the last is
    new. What a run of ids says never changes; nobody writes to a ``_Turn``.
    """

    MAX_TOKENS = 1 << 20

    def __init__(self):
        self._turns, self._tokens, self._lock = OrderedDict(), 0, threading.Lock()
        _PIECE_MEMOS.add(self)

    def clear(self):
        """Emptied with the other models' memories of read chats when the user clears the cache."""
        with self._lock:
            cleared, self._tokens = len(self._turns), 0
            self._turns.clear()
            return cleared

    def read(self, numbers, stream, start, stop, words, tokenizer):
        """``_read_turn`` of ``stream[start:stop]``; ``numbers`` is the stream's ``token_array``."""
        key = numbers[start:stop].tobytes()
        with self._lock:
            turn = self._turns.get(key)
            if turn is not None:
                self._turns.move_to_end(key)
                return turn
        turn = _read_turn(stream, start, stop, words, tokenizer)
        if turn is not None:
            with self._lock:
                if self._turns.setdefault(key, turn) is turn:
                    self._tokens += len(key) // 8
                while self._tokens > self.MAX_TOKENS:
                    self._tokens -= len(self._turns.popitem(last=False)[0]) // 8
        return turn


_TOOL_CALL_KEYS = frozenset(("name", "args"))
_TOOL_HEADER_MAX_CHARS = 64
_TOOL_HEADER_RE = re.compile(r"\A[ \t]*[A-Za-z0-9_.:/-]*[ \t]*\Z")


def _reconcilable_tool_header(sent_name, sent_call, banked_name):
    """Whether an explicit same-session banked `<|content_invoke_tool_json|>` header that
    `Channels` discarded on the wire may stand for the template's canonical `fn.name` header.

    Requires the sent segment to be the template's canonical `{"name", "args"}` render
    (`sent_name == sent_call["name"]`) and bounds the banked header to a short single-line
    ASCII identifier/empty token (never multi-word prose, newlines, markup, or arbitrary text)."""
    return (
        sent_name == sent_call["name"]
        and sent_call.keys() == _TOOL_CALL_KEYS
        and len(banked_name) <= _TOOL_HEADER_MAX_CHARS
        and _TOOL_HEADER_RE.fullmatch(banked_name) is not None
    )


def _verdict(
    sent,
    banked,
    substitute_reasoning,
    visible_gate,
    reconcile_tool_headers=False,
    *,
    header_repaired=False,
):
    """(why the bank's turn may not stand for the sent one, or None; whether it puts back text
    or reasoning the client did not send; mismatch category when `tool_call_changed`; count of
    reconciled drifted tool headers). Leading and trailing whitespace never count: the response
    strips it.

    A drifted tool-header repair never substitutes reasoning or normalized visible text on its
    own turn or any newly reachable turn that follows it (`header_repaired=True`), so a session
    adopted by an anonymous writer can never smuggle another plan into an explicit reader."""
    if len(sent.calls) != len(banked.calls):
        return "tool_call_changed", False, "count", 0
    reconciled_headers = 0
    header_mismatch = False
    for (sent_name, sent_call), (banked_name, banked_call) in zip(sent.calls, banked.calls):
        if sent_call["name"] != banked_call["name"]:
            return "tool_call_changed", False, "name", 0
        if not same_value(sent_call, banked_call):
            return "tool_call_changed", False, "args", 0
        if sent_name != banked_name:
            if reconcile_tool_headers and _reconcilable_tool_header(
                sent_name, sent_call, banked_name
            ):
                reconciled_headers += 1
            else:
                header_mismatch = True
    if header_mismatch:
        return "tool_call_changed", False, "header", 0
    if sent.names != banked.names:
        return "turn_name_changed", False, None, 0
    allow_substitutions = (
        substitute_reasoning and not header_repaired and reconciled_headers == 0
    )
    put_back = False
    if sent.visible.strip() != banked.visible.strip():
        gate = visible_gate if allow_substitutions else None
        if gate is None or gate(sent.visible, bool(sent.calls)) != gate(banked.visible, bool(banked.calls)):
            return "text_changed", False, None, 0
        put_back = True
    if sent.reasoning.strip() != banked.reasoning.strip():
        if not allow_substitutions:
            return "reasoning_changed", False, None, 0
        put_back = True
    return None, put_back, None, reconciled_headers


def _headers(stream, words):
    """Where `stream` holds a message header or an answer's closing marker, in order."""
    numbers = token_numbers(stream)
    return np.flatnonzero(np.isin(numbers, (words.model, words.turn_end, *words.others))).tolist()


def _turn_start(stream, headers, at, floor, words):
    """The first `<|message_model|>` of the assistant turn that holds `stream[at - 1]`, looking
    no further back than `floor`; None when that token is outside an assistant turn. `headers`
    are the stream's (`_headers`): the text between two of them is not looked at."""
    start = None
    for index in range(bisect_left(headers, at) - 1, bisect_left(headers, floor) - 1, -1):
        if stream[headers[index]] != words.model:
            break
        start = headers[index]
    return start


def _earliest_other_header(stream, start, stop, words):
    """Index of the first non-model message header in ``stream[start:stop]``,
    or None when none appears."""
    found = None
    for header in words.others:
        try:
            pos = stream.index(header, start, stop)
        except ValueError:
            continue
        if found is None or pos < found:
            found = pos
    return found


def _turn_end(stream, start, words, *, open_ok):
    """One past the turn's closing marker, or the start of the next message
    when a tool/assistant turn closed cleanly with ``<|end_message|>`` right
    before ``<|message_tool|>`` / ``<|message_user|>`` / ``<|message_system|>``,
    or the stream's end for a turn the bank holds open when ``open_ok``; None
    when another message starts inside an unclosed segment."""
    try:
        turn_end_pos = stream.index(words.turn_end, start)
    except ValueError:
        turn_end_pos = None
    limit = turn_end_pos if turn_end_pos is not None else len(stream)
    other = _earliest_other_header(stream, start, limit, words)
    if other is not None:
        if other > start and stream[other - 1] == words.end:
            return other
        return None
    if turn_end_pos is not None:
        return turn_end_pos + 1
    return len(stream) if open_ok else None


def answer_floor(prompt_ids, tokenizer):
    """One past the first `<|message_model|>` of a prompt whose history holds a finished
    assistant turn, or None when it holds none: a conversation's first request ends with the
    user's message, or with the opening of an answer yet to be written. A stored stream can stand
    for one of the prompt's answers only if it shares at least this many tokens with it."""
    words = dialect(tokenizer)
    prompt = prompt_ids if isinstance(prompt_ids, (list, tuple)) else list(prompt_ids)
    try:
        model_pos = prompt.index(words.model)
    except ValueError:
        return None
    if _turn_end(prompt, model_pos, words, open_ok=False) is None:
        return None
    return model_pos + 1


def splice_committed(
    prompt_ids,
    committed,
    tokenizer,
    *,
    substitute_reasoning=False,
    visible_gate=None,
    reconcile_tool_headers=False,
):
    """Re-express `prompt_ids` with the bank's ids for every assistant turn that says the same
    thing, and return the ids and a receipt.

    The contract. Wherever the two streams differ, the assistant turn around that point is read
    from both sides. The bank's turn is served in place of the sent one when
      - every tool call has the same function name and the same parsed payload (`same_value`),
        in order, and the same pre-opener header (or, when `reconcile_tool_headers` is set for
        an explicit same-session reader, a short single-line banked header that `Channels`
        discarded on the wire when the sent segment is the template's canonical `fn.name`
        render),
      - its non-tool assistant names match,
      - its visible text is the same (or, with `substitute_reasoning` and before any drifted
        tool-header repair, the same after `visible_gate`, the normalizer the client-echo gate
        uses), and
      - its reasoning is the same, or `substitute_reasoning` is set before any drifted
        tool-header repair (preserve mode: the model gets back the reasoning the client
        dropped or changed). Once a drifted tool header is repaired, that turn and every
        newly reachable turn after it require matched reasoning and visible text with zero
        other substitutions.
    The first turn that fails, or a difference outside any assistant turn (the client changed
    a user, tool or system message), ends the walk: the rest of the prompt is served as sent and
    read again, so the model always sees what the client sent. The result is the bank's ids up
    to where the walk ended followed by the prompt's ids from the same point.
    """
    from mtplx.token_prefix import common_prefix_len, common_run_len

    prompt = as_token_list(prompt_ids)
    stream = committed if isinstance(committed, (list, tuple)) else tuple(committed)
    receipt = {"spans": 0, "tokens_in": 0, "tokens_out": 0}
    if not prompt or not stream:
        return prompt, receipt
    common = common_prefix_len(prompt, stream)
    if common >= len(prompt) or common >= len(stream):
        return prompt, receipt
    words = dialect(tokenizer)
    prompt_numbers, stream_numbers = token_array(prompt), token_array(stream)
    headers = _headers(stream_numbers, words)
    p = c = common
    floor = put_back = reconciled_tool_headers = 0
    stopped = tool_call_mismatch = None
    while p < len(prompt) and c < len(stream):
        if prompt[p] == stream[c]:
            run = common_run_len(prompt_numbers, p, stream_numbers, c)
            p += run
            c += run
            continue
        start = _turn_start(stream, headers, c, floor, words)
        if start is None:
            stopped = "outside_assistant_turn"
            break
        sent_start = p - (c - start)
        sent_end = _turn_end(prompt, sent_start, words, open_ok=False)
        banked_end = _turn_end(stream, start, words, open_ok=True)
        if sent_end is None or banked_end is None:
            stopped = "turn_shape"
            break
        sent_closed = prompt[sent_end - 1] == words.turn_end
        banked_closed = stream[banked_end - 1] == words.turn_end
        sent = words.turns.read(
            prompt_numbers, prompt, sent_start, sent_end - 1 if sent_closed else sent_end, words, tokenizer
        )
        banked = words.turns.read(
            stream_numbers, stream, start, banked_end - 1 if banked_closed else banked_end, words, tokenizer
        )
        if sent is None or banked is None:
            stopped = "turn_unreadable"
            break
        reason, restored, mismatch, reconciled = _verdict(
            sent,
            banked,
            substitute_reasoning,
            visible_gate,
            reconcile_tool_headers,
            header_repaired=reconciled_tool_headers > 0,
        )
        if reason is not None:
            stopped = reason
            tool_call_mismatch = mismatch
            break
        resume = sent_end
        out_end = banked_end
        if not banked_closed:
            if sent_closed:
                # The bank holds this answer open (cut at its length or ended at
                # `<|end_message|>` without `<|content_model_end_sampling|>`):
                # the prompt goes on from its own closing marker, or from the end
                # of the segment the bank stops inside.
                resume, mark = (
                    (sent_end - 2, words.end)
                    if banked.open_tail
                    else (sent_end - 1, words.turn_end)
                )
                if resume < sent_start or prompt[resume] != mark:
                    stopped = "turn_shape"
                    break
            elif banked.open_tail:
                # Neither side carries `<|content_model_end_sampling|>` (tool call
                # followed directly by `<|message_tool|>`), and the banked segment
                # was cut before `<|end_message|>`: resume at sent's `<|end_message|>`.
                resume = sent_end - 1
                if resume < sent_start or prompt[resume] != words.end:
                    stopped = "turn_shape"
                    break
        elif not sent_closed:
            # The banked turn ended with `<|content_model_end_sampling|>` while the
            # sent prompt transitions directly from `<|end_message|>` to the next
            # message header (e.g. `<|message_tool|>`). Serve the banked ids up to
            # `<|end_message|>` without injecting a phantom `<|content_model_end_sampling|>`.
            out_end = banked_end - 1
        receipt["spans"] += 1
        receipt["tokens_in"] += resume - sent_start
        receipt["tokens_out"] += out_end - start
        put_back += int(restored)
        reconciled_tool_headers += reconciled
        p, c, floor = resume, out_end, out_end
        if banked_closed != sent_closed:
            # The closing sentinel differs right at this turn boundary, so
            # `stream[:c]` cannot continue contiguously past it into a later
            # turn; end the splice cleanly at this boundary.
            break
    if receipt["spans"]:
        receipt["first_divergence"] = int(common)
        receipt["cp_after"] = int(c)
    if put_back:
        receipt["put_back_turns"] = put_back
    if reconciled_tool_headers:
        receipt["reconciled_tool_headers"] = reconciled_tool_headers
    if stopped is not None:
        receipt["stopped"] = stopped
    if tool_call_mismatch is not None:
        receipt["tool_call_mismatch"] = tool_call_mismatch
    out = [*stream[:c], *prompt[p:]]
    return TokenList(out) if type(stream) is TokenTuple else out, receipt
