"""The arguments of a tool call leave while the model writes them.

They used to leave when the call was complete. An agent that writes a file does nothing else for that time, so its
client showed nothing for up to 41 seconds, and a benchmark that counts the pieces called it 0 tokens a second.

What has left cannot be taken back. So a letter leaves only once nothing the model may still write can change it, and
`LiveArguments.finish` holds what has left against the finished arguments, which are made as they always were. The
pieces put together are those arguments, letter for letter. Three things about an argument are known late, and there,
and only there, its text waits:

- A value written XML-escaped is decoded if all of it is (`decode_escaped_tool_text`). It waits from its first entity
  on, until a bare "<", ">" or "&" says that it stays as written.
- A text wrapped in its type (<string>x</string>) loses the wrapper.
- A misspelt argument name is repaired only if the right one does not follow.

Texts, lists and objects flow. A number, a flag and a value whose type the tool leaves open are sent when written.
A call begins to leave with the first argument somebody waits for (ENOUGH_LETTERS). A shorter call leaves whole, as
before, and its id tells the order of all its arguments (mtplx/server/call_ids.py).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from typing import Any

from mtplx.server.omlx_bridge.tool_calling import _XML_ENTITY_RE, decode_escaped_tool_text

# Of one argument: about a second of one agent's writing.
ENOUGH_LETTERS = 64

# What `_tool_parameter_placeholder_text` takes off a text.
_TEXT_WRAPPERS = ("<str>", "<string>", "<text>", "<value>")
_MARK_RE = re.compile(r"[<>&]")
_ENTITY_SO_FAR_RE = re.compile(r"&(?:[a-z]{0,4}|#[0-9]*|#[xX][0-9a-fA-F]*)\Z")


def as_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _reads_as(text: str, whole: str) -> bool:
    """Whether every reader of JSON has ``whole`` when it has ``text``: of a name written twice it takes the later one,
    as the finished call does."""
    try:
        return as_json(json.loads(text)) == whole
    except ValueError:
        return False


class _AsWritten:
    """What of a value stays as the model writes it, whatever follows."""

    def __init__(self) -> None:
        self._held = ""  # from the first entity on
        self._read = 0  # every mark in this much of it begins an entity
        self._certain = False

    def feed(self, text: str) -> str:
        if self._certain:
            return text
        held = self._held + text
        while (mark := _MARK_RE.search(held, self._read)) is not None:
            at = mark.start()
            entity = _XML_ENTITY_RE.match(held, at)
            if entity is not None:
                self._read = entity.end()
            elif mark[0] == "&" and _ENTITY_SO_FAR_RE.match(held, at):
                break
            else:
                self._certain = True
                return held
        first = held.find("&")
        if first < 0:
            first = len(held)
        self._held = held[first:]
        self._read = max(0, self._read - first)
        return held[:first]

    def rest(self) -> str:
        """What is held at the end of the value, as the finished call has it."""
        held, self._held = self._held, ""
        return decode_escaped_tool_text(held)


class _Text:
    """The JSON of a text argument, as far as it is certain."""

    def __init__(self) -> None:
        self._as_written = _AsWritten()
        self._begin: str | None = ""  # may still be a wrapper; None once it is none
        self._wrapped = False

    def feed(self, text: str) -> str:
        if self._wrapped:
            return ""
        text = self._as_written.feed(text)
        if self._begin is None:
            return as_json(text)[1:-1]
        self._begin += text
        begin = self._begin.lstrip()[:8].lower()
        self._wrapped = begin.startswith(_TEXT_WRAPPERS)
        if self._wrapped or any(wrapper.startswith(begin) for wrapper in _TEXT_WRAPPERS):
            return ""
        text, self._begin = self._begin, None
        return as_json(text)[:-1]


class JsonText:
    """JSON the model writes, as `as_json(json.loads(...))` writes it.

    `done` when the value is complete; `rest` is then what came behind it. `broken` when it is no JSON.
    """

    _LETTERS_RE = re.compile(r'[^"\\\x00-\x1f]+')
    _ESCAPE_RE = re.compile(r'\\(?:["\\/bfnrt]|u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}|u[0-9a-fA-F]{4})')
    # One that may go on. Half an emoji waits for its other half.
    _ESCAPE_SO_FAR_RE = re.compile(r"\\(?:u(?:[0-9a-fA-F]{0,3}|[dD][89abAB][0-9a-fA-F]{2}(?:\\(?:u[0-9a-fA-F]{0,3})?)?))?\Z")
    _SCALAR_RE = re.compile(r"[-+.\w]+")

    def __init__(self) -> None:
        self.done = self.broken = False
        self.rest = ""
        self._tail = ""  # an escape or a number that may go on
        self._open: list[str] = []
        self._comma = ""  # leaves with what follows it
        self._in_string = False
        # "value", "key", ":" or ","; "first value" and "first key" may also close what was opened.
        self._next = "value"

    def feed(self, text: str) -> str:
        text, self._tail = self._tail + text, ""
        out: list[str] = []
        at = 0
        while at < len(text) and not (self.done or self.broken):
            end = self._in_text(text, at, out) if self._in_string else self._between(text, at, out)
            if end == at:
                self._tail = text[at:]
                break
            at = end
        if self.done:
            self.rest += text[at:]
        return "".join(out)

    def _in_text(self, text: str, at: int, out: list[str]) -> int:
        if (letters := self._LETTERS_RE.match(text, at)) is not None:
            out.append(letters[0])
            return letters.end()
        if text[at] == '"':
            out.append('"')
            self._in_string = False
            if self._next.endswith("key"):
                self._next = ":"
            else:
                self._complete()
            return at + 1
        if self._ESCAPE_SO_FAR_RE.match(text, at):
            return at
        escape = self._ESCAPE_RE.match(text, at)
        if escape is None:
            self.broken = True
            return at
        out.append(as_json(json.loads(f'"{escape[0]}"'))[1:-1])
        return escape.end()

    def _between(self, text: str, at: int, out: list[str]) -> int:
        letter, wanted = text[at], self._next
        if letter in " \t\n\r":
            return at + 1
        if letter == wanted == ":":
            out.append(":")
            self._next = "value"
        elif letter == wanted == ",":
            self._comma = ","
            self._next = "key" if self._open[-1] == "{" else "value"
        elif letter in "]}" and wanted in (",", "first value", "first key") and self._open[-1] + letter in ("[]", "{}"):
            self._open.pop()
            out.append(letter)
            self._complete()
        elif letter == '"' and wanted not in (":", ","):
            out.append(self._comma + letter)
            self._comma = ""
            self._in_string = True
        elif letter in "[{" and wanted.endswith("value"):
            out.append(self._comma + letter)
            self._comma = ""
            self._open.append(letter)
            self._next = "first value" if letter == "[" else "first key"
        else:
            scalar = self._SCALAR_RE.match(text, at) if wanted.endswith("value") else None
            if scalar is not None and scalar.end() == len(text):
                return at
            try:
                out.append(self._comma + as_json(json.loads(scalar[0] if scalar else "")))
            except ValueError:
                self.broken = True
                return at
            self._comma = ""
            self._complete()
            return scalar.end()
        return at + 1

    def _complete(self) -> None:
        self._next = ","
        self.done = not self._open


class _ListOrObject:
    """The JSON of a list or an object argument, as far as it is certain."""

    def __init__(self) -> None:
        self._as_written = _AsWritten()
        self._json = JsonText()
        self._begun = False

    def feed(self, text: str) -> str:
        text = self._as_written.feed(text)
        if not self._begun:
            text = text.lstrip()
            if text and text[0] not in "[{":  # in quotes: a text, or a list that is read a second time
                self._json.broken = True
            self._begun = bool(text)
        return self._json.feed(text)

    def rest(self) -> str:
        return self._json.feed(self._as_written.rest())


class _AsItIs:
    def feed(self, text: str) -> str:
        return text


def _reader_for(schema: Any) -> _Text | _ListOrObject | None:
    """What follows a value of this type while it is written; None for one that is sent when written."""
    if not isinstance(schema, Mapping) or schema.get("enum"):
        return None
    kinds = schema.get("type")
    kinds = [kinds] if isinstance(kinds, str) else kinds
    if not kinds or not isinstance(kinds, list) or not all(isinstance(kind, str) for kind in kinds):
        return None
    kinds = set(kinds)
    if kinds <= {"string", "null"}:
        return _Text()
    return _ListOrObject() if kinds <= {"array", "object", "null"} else None


class LiveArguments:
    """What the client has of one call's arguments, and what may leave next.

    `begin`, `add` and `end` follow the arguments as the model writes them, `take` gives what may leave, and `finish`
    what is missing once the call is complete.
    """

    def __init__(self, properties: Mapping[str, Any]) -> None:
        self.declared = properties
        self.names: list[str] = []  # in the model's order
        self._pieces: list[str] = []  # the arguments' JSON, as far as it is certain
        self._sent = 0  # pieces that have left
        self._value_at = 0  # the piece the open argument's value begins with
        self._reader: _Text | _ListOrObject | _AsItIs | None = None
        self._letters = 0  # of the longest argument
        self._waits = False  # nothing more is certain before the call is complete

    def begin(self, name: str, letter: str | None = None) -> None:
        """``letter``: the first one of a value that the model writes as JSON itself (`JsonArguments`)."""
        self._waits = self._waits or name not in self.declared
        if self._waits:
            return
        self._pieces.append(("," if self.names else "{") + as_json(name) + ":")
        self._value_at = len(self._pieces)
        self.names.append(name)
        self._reader = _reader_for(self.declared[name])
        if letter is not None and letter in "[{":
            self._reader = _AsItIs()
        elif letter is not None and not (letter == '"' and isinstance(self._reader, _Text)):
            self._reader = None

    def add(self, text: str) -> None:
        if self._waits or self._reader is None:
            return
        piece = self._reader.feed(text)
        if piece:
            self._pieces.append(piece)
            self._letters += len(piece)

    def end(self, value: Any) -> None:
        """The open argument is complete; ``value`` is what the finished call has for it."""
        if self._waits:
            return
        whole = as_json(value)
        part = "".join(self._pieces[self._value_at :])
        if not whole.startswith(part):
            if isinstance(self._reader, _ListOrObject):
                self._pieces.append(self._reader.rest())
                part += self._pieces[-1]
            if _reads_as(part, whole):
                whole = part
            elif self._sent > self._value_at:
                self._waits = True
                return
            else:
                del self._pieces[self._value_at :]
                part = ""
        self._pieces.append(whole[len(part) :])
        if self._reader is not None:
            self._letters += len(whole) - len(part)

    def take(self) -> str:
        if not self._sent and self._letters < ENOUGH_LETTERS:
            return ""
        text = "".join(self._pieces[self._sent :])
        self._sent = len(self._pieces)
        return text

    def finish(self, arguments: str) -> str | None:
        """The end of ``arguments`` that has not left; None if they do not go on from what has."""
        sent = "".join(self._pieces[: self._sent])
        if arguments.startswith(sent):
            return arguments[len(sent) :]
        rest = "".join(self._pieces[self._sent :]) + "}"
        return rest if _reads_as(sent + rest, arguments) else None


class JsonArguments:
    """Follows arguments that the model writes as one JSON object, for `LiveArguments`.

    ``as_finished`` gives a text argument, by name, as the finished call will have it.
    """

    _NEXT_RE = re.compile(
        r'\s*[{,]\s*("(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})){0,200}")\s*:\s*(?=\S)'
    )

    _END_RE = re.compile(r"\s*(?:\{\s*)?\}")

    def __init__(self, live: LiveArguments, as_finished: Callable[[str, str], Any]) -> None:
        self._live = live
        self._as_finished = as_finished
        self._ahead = ""  # of the next argument
        self._name = ""
        self._value: JsonText | None = None
        self._pieces: list[str] = []  # of the open value

    @property
    def broken(self) -> bool:
        return self._value is not None and self._value.broken

    @property
    def rest(self) -> str | None:
        """What came behind the object, once it is complete."""
        end = self._END_RE.match(self._ahead) if self._value is None else None
        return self._ahead[end.end() :] if end else None

    def feed(self, text: str) -> None:
        text, self._ahead = self._ahead + text, ""
        while text:
            if self._value is None:
                name = self._NEXT_RE.match(text)
                if name is None:  # not complete, or the object ends
                    self._ahead = text
                    return
                self._name, text = json.loads(name[1]), text[name.end() :]
                self._live.begin(self._name, text[0])
                self._value, self._pieces = JsonText(), []
            is_text = (self._pieces or text)[0][0] == '"'
            piece = self._value.feed(text)
            if piece:
                self._pieces.append(piece)
                if is_text:
                    start, end = len(self._pieces) == 1, len(piece) - self._value.done
                    piece = json.loads(f'"{piece[start:end]}"')
                self._live.add(piece)
            if not self._value.done:
                return
            value = json.loads("".join(self._pieces))
            self._live.end(self._as_finished(self._name, value) if is_text else value)
            text, self._value = self._value.rest, None


def live_arguments_for(schema: Mapping[str, Any]) -> LiveArguments | None:
    """None for a tool without names for its arguments, or with more of them than an id can tell apart."""
    properties = schema.get("properties")
    if not isinstance(properties, Mapping) or not 0 < len(properties) <= 26:
        return None
    return LiveArguments(properties)
