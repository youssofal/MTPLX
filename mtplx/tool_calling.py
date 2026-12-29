"""Clean-room tool calling parser, formatter, and stream extractor for Mistral 5 / Tekken v15.

Supports Mistral 5 Nano's ``[TOOL_CALLS]`` / ``[ARGS]`` / ``[CALL_ID]`` protocol:
- Primary v15 wire format: ``[TOOL_CALLS]func_name[ARGS]{"k": "v"}``
- Explicit call ID form: ``[TOOL_CALLS]func_name[CALL_ID]AbCd12345[ARGS]{"k": "v"}``
  (also tolerates trailing ``[CALL_ID]...`` after the JSON object)
- Back-to-back parallel tool calls in a single assistant turn
- Legacy JSON-array form ``[TOOL_CALLS][{"name": "...", "arguments": {...}}]``
- Exact JSON scanning via ``json.JSONDecoder.raw_decode`` so literal markers or
  braces inside JSON string arguments never corrupt parsing.
- Native Mistral 5 sampling defaults: ``temperature=1.0, top_p=1.0, min_p=0.005, top_k=0``.
"""

from __future__ import annotations

import json
import secrets
import string
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from mtplx.reasoning_codecs import split_mistral_reasoning_text

MISTRAL_TOOL_CALLS = "[TOOL_CALLS]"
MISTRAL_ARGS = "[ARGS]"
MISTRAL_CALL_ID = "[CALL_ID]"
MISTRAL_TOOL_RESULTS = "[TOOL_RESULTS]"
MISTRAL_TOOL_RESULTS_END = "[/TOOL_RESULTS]"
MISTRAL_TOOL_CONTENT = "[TOOL_CONTENT]"
MISTRAL_AVAILABLE_TOOLS = "[AVAILABLE_TOOLS]"
MISTRAL_AVAILABLE_TOOLS_END = "[/AVAILABLE_TOOLS]"

NEMOCHONK_SAMPLING_DEFAULTS: dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005,
    "top_k": 0,
}

_ALNUM_CHARS = string.ascii_letters + string.digits
_MISTRAL_CALL_ID_LEN = 9
_JSON_DECODER = json.JSONDecoder()
_STREAM_MARKER_HOLDBACK = len(MISTRAL_TOOL_CALLS) - 1


def generate_mistral_call_id() -> str:
    """Generate a 9-character alphanumeric tool call ID matching Mistral protocol rules."""
    return "".join(secrets.choice(_ALNUM_CHARS) for _ in range(_MISTRAL_CALL_ID_LEN))


def _serialize_arguments(arguments: Any) -> str:
    if isinstance(arguments, Mapping):
        return json.dumps(dict(arguments), ensure_ascii=False, separators=(",", ":"))
    if isinstance(arguments, str):
        stripped = arguments.strip()
        if not stripped:
            return "{}"
        try:
            parsed = json.loads(stripped)
        except (TypeError, ValueError):
            return stripped
        if isinstance(parsed, Mapping):
            return json.dumps(dict(parsed), ensure_ascii=False, separators=(",", ":"))
        return stripped
    return "{}"


def _build_tool_call_dict(
    name: str,
    arguments: Any,
    *,
    call_id: Optional[str] = None,
) -> dict[str, Any]:
    cid = str(call_id).strip() if call_id and str(call_id).strip() else generate_mistral_call_id()
    return {
        "id": cid,
        "type": "function",
        "function": {
            "name": str(name).strip(),
            "arguments": _serialize_arguments(arguments),
        },
    }


@dataclass(frozen=True)
class MistralToolParseResult:
    """Result of parsing Mistral 5 ``[TOOL_CALLS]`` / ``[ARGS]`` output."""

    content: str
    tool_calls: Optional[list[dict[str, Any]]]
    reasoning: str = ""
    status: str = "no_tool"  # "no_tool" | "parsed" | "malformed"
    malformed_reason: Optional[str] = None


def _skip_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos] in " \t\r\n":
        pos += 1
    return pos


def _read_until_next_marker(text: str, pos: int) -> tuple[str, int]:
    """Read raw text until the next Mistral control marker or end of string."""
    n = len(text)
    next_positions = [
        idx
        for marker in (MISTRAL_TOOL_CALLS, MISTRAL_ARGS, MISTRAL_CALL_ID, "</s>")
        if (idx := text.find(marker, pos)) >= 0
    ]
    end = min(next_positions) if next_positions else n
    return text[pos:end], end


def parse_mistral_tool_calls(text: str) -> MistralToolParseResult:
    """Parse all ``[TOOL_CALLS]`` tool invocations from ``text`` without regex fragility."""
    raw = str(text or "")
    first = raw.find(MISTRAL_TOOL_CALLS)
    if first < 0:
        return MistralToolParseResult(
            content=raw.strip(),
            tool_calls=None,
            status="no_tool",
        )

    prefix_content = raw[:first].strip()
    tool_calls: list[dict[str, Any]] = []
    pos = first
    n = len(raw)

    while pos < n:
        pos = _skip_ws(raw, pos)
        if pos >= n or raw.startswith("</s>", pos):
            break
        if not raw.startswith(MISTRAL_TOOL_CALLS, pos):
            # Ignore benign trailing whitespace; flag unexpected trailing garbage only if no calls parsed.
            if not tool_calls:
                return MistralToolParseResult(
                    content=raw.strip(),
                    tool_calls=None,
                    status="malformed",
                    malformed_reason="unexpected text inside tool call block",
                )
            break

        pos += len(MISTRAL_TOOL_CALLS)
        pos = _skip_ws(raw, pos)
        if pos >= n:
            return MistralToolParseResult(
                content=prefix_content,
                tool_calls=tool_calls or None,
                status="malformed",
                malformed_reason="truncated after [TOOL_CALLS]",
            )

        # Legacy JSON-array format: [TOOL_CALLS][{"name": ..., "arguments": ...}]
        if raw[pos] == "[":
            try:
                parsed_arr, next_pos = _JSON_DECODER.raw_decode(raw, pos)
            except ValueError as exc:
                return MistralToolParseResult(
                    content=prefix_content,
                    tool_calls=tool_calls or None,
                    status="malformed",
                    malformed_reason=f"invalid legacy JSON array: {exc}",
                )
            if not isinstance(parsed_arr, list):
                return MistralToolParseResult(
                    content=prefix_content,
                    tool_calls=tool_calls or None,
                    status="malformed",
                    malformed_reason="expected JSON list after [TOOL_CALLS]",
                )
            for item in parsed_arr:
                if not isinstance(item, Mapping):
                    continue
                fn = item.get("function") if isinstance(item.get("function"), Mapping) else item
                name = str(fn.get("name") or "").strip()
                if not name:
                    continue
                # Omitted legacy arguments denote an empty object; an explicit
                # non-object (including null) must not silently become one.
                arguments = fn.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except ValueError:
                        arguments = None
                if not isinstance(arguments, Mapping):
                    return MistralToolParseResult(
                        content=prefix_content,
                        tool_calls=tool_calls or None,
                        status="malformed",
                        malformed_reason="Mistral arguments must be a JSON object",
                    )
                tool_calls.append(
                    _build_tool_call_dict(
                        name,
                        arguments,
                        call_id=item.get("id"),
                    )
                )
            pos = next_pos
            continue

        # Tekken v15 format: [TOOL_CALLS]name([CALL_ID]id)?[ARGS]{...}([CALL_ID]id)?
        name_raw, pos = _read_until_next_marker(raw, pos)
        name = name_raw.strip()
        if not name:
            return MistralToolParseResult(
                content=prefix_content,
                tool_calls=tool_calls or None,
                status="malformed",
                malformed_reason="missing function name after [TOOL_CALLS]",
            )

        call_id: Optional[str] = None
        if raw.startswith(MISTRAL_CALL_ID, pos):
            pos += len(MISTRAL_CALL_ID)
            cid_raw, pos = _read_until_next_marker(raw, pos)
            call_id = cid_raw.strip() or None

        if not raw.startswith(MISTRAL_ARGS, pos):
            return MistralToolParseResult(
                content=prefix_content,
                tool_calls=tool_calls or None,
                status="malformed",
                malformed_reason=f"missing [ARGS] after function name {name!r}",
            )

        pos += len(MISTRAL_ARGS)
        pos = _skip_ws(raw, pos)
        if pos >= n:
            return MistralToolParseResult(
                content=prefix_content,
                tool_calls=tool_calls or None,
                status="malformed",
                malformed_reason=f"missing JSON payload after [ARGS] for {name!r}",
            )

        try:
            args_obj, pos = _JSON_DECODER.raw_decode(raw, pos)
        except ValueError as exc:
            return MistralToolParseResult(
                content=prefix_content,
                tool_calls=tool_calls or None,
                status="malformed",
                malformed_reason=f"invalid JSON arguments for {name!r}: {exc}",
            )

        if not isinstance(args_obj, Mapping):
            return MistralToolParseResult(
                content=prefix_content,
                tool_calls=tool_calls or None,
                status="malformed",
                malformed_reason="Mistral arguments must be a JSON object",
            )

        pos = _skip_ws(raw, pos)
        if call_id is None and raw.startswith(MISTRAL_CALL_ID, pos):
            pos += len(MISTRAL_CALL_ID)
            cid_raw, pos = _read_until_next_marker(raw, pos)
            call_id = cid_raw.strip() or None

        tool_calls.append(_build_tool_call_dict(name, args_obj, call_id=call_id))

    if not tool_calls:
        return MistralToolParseResult(
            content=prefix_content,
            tool_calls=None,
            status="malformed",
            malformed_reason="no valid tool calls found after [TOOL_CALLS]",
        )
    return MistralToolParseResult(
        content=prefix_content,
        tool_calls=tool_calls,
        status="parsed",
    )


def parse_mistral_tool_calls_with_thinking(
    text: str,
    *,
    thinking_enabled: bool = True,
    prefilled_open: bool = False,
) -> MistralToolParseResult:
    """Split ``[THINK]...[/THINK]`` reasoning first, then parse ``[TOOL_CALLS]``."""
    parts = split_mistral_reasoning_text(
        text,
        thinking_enabled=thinking_enabled,
        prefilled_open=prefilled_open,
        allow_tool_implicit_close=True,
    )
    parsed = parse_mistral_tool_calls(parts.content)
    return MistralToolParseResult(
        content=parsed.content,
        tool_calls=parsed.tool_calls,
        reasoning=parts.reasoning,
        status=parsed.status,
        malformed_reason=parsed.malformed_reason,
    )


def format_mistral_tool_calls(
    tool_calls: Sequence[Mapping[str, Any]],
    *,
    include_call_id: bool = False,
) -> str:
    """Serialize OpenAI-format tool calls into Tekken v15 ``[TOOL_CALLS]`` wire text."""
    chunks: list[str] = []
    for tc in tool_calls:
        if not isinstance(tc, Mapping):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        args_str = _serialize_arguments(fn.get("arguments", {}))
        call_id = str(tc.get("id") or "").strip()
        if include_call_id and call_id:
            chunks.append(f"{MISTRAL_TOOL_CALLS}{name}{MISTRAL_CALL_ID}{call_id}{MISTRAL_ARGS}{args_str}")
        else:
            chunks.append(f"{MISTRAL_TOOL_CALLS}{name}{MISTRAL_ARGS}{args_str}")
    return "".join(chunks)


def format_mistral_tool_result(
    content: str | Mapping[str, Any],
    *,
    call_id: Optional[str] = None,
    include_call_id: bool = False,
) -> str:
    """Format a tool result turn for Tekken v15 (no ``[CALL_ID]`` in body by default)."""
    body = (
        json.dumps(dict(content), ensure_ascii=False)
        if isinstance(content, Mapping)
        else str(content)
    )
    if include_call_id and call_id:
        return f"{MISTRAL_TOOL_RESULTS}{MISTRAL_CALL_ID}{call_id}{MISTRAL_TOOL_CONTENT}{body}{MISTRAL_TOOL_RESULTS_END}"
    return f"{MISTRAL_TOOL_RESULTS}{body}{MISTRAL_TOOL_RESULTS_END}"


class MistralToolCallStreamParser:
    """Incremental streaming parser for Mistral 5 ``[TOOL_CALLS]`` / ``[ARGS]`` output.

    Emits visible content chunks while holding back any trailing prefix that could
    begin ``[TOOL_CALLS]``. Once ``[TOOL_CALLS]`` is seen, buffers tool-call syntax
    and yields parsed OpenAI-format tool calls via ``finish()`` (or as each complete
    call closes).
    """

    def __init__(self) -> None:
        self._pending: str = ""
        self._in_tool_calls: bool = False
        self._tool_buffer: str = ""
        self._emitted_calls: list[dict[str, Any]] = []

    @property
    def in_tool_calls(self) -> bool:
        return self._in_tool_calls

    @property
    def tool_calls(self) -> Optional[list[dict[str, Any]]]:
        return list(self._emitted_calls) if self._emitted_calls else None

    def feed(self, text: str) -> tuple[str, list[dict[str, Any]]]:
        """Feed one decoded text delta; returns ``(visible_content, completed_tool_calls)``."""
        if not text:
            return "", []
        if self._in_tool_calls:
            self._tool_buffer += text
            return "", self._drain_complete_calls(final=False)

        self._pending += text
        marker_pos = self._pending.find(MISTRAL_TOOL_CALLS)
        if marker_pos >= 0:
            visible = self._pending[:marker_pos]
            self._tool_buffer = self._pending[marker_pos:]
            self._pending = ""
            self._in_tool_calls = True
            return visible, self._drain_complete_calls(final=False)

        keep = _STREAM_MARKER_HOLDBACK
        emit_len = max(0, len(self._pending) - keep)
        if emit_len <= 0:
            return "", []
        visible = self._pending[:emit_len]
        self._pending = self._pending[emit_len:]
        return visible, []

    def finish(self) -> tuple[str, list[dict[str, Any]]]:
        """Flush any remaining buffered content and parse any final tool calls."""
        if not self._in_tool_calls:
            visible = self._pending
            self._pending = ""
            return visible, []
        return "", self._drain_complete_calls(final=True)

    def _drain_complete_calls(self, *, final: bool) -> list[dict[str, Any]]:
        buf = self._tool_buffer
        if not buf:
            return []
        if final:
            parsed = parse_mistral_tool_calls(buf)
            self._tool_buffer = ""
            new_calls = list(parsed.tool_calls or [])
            self._emitted_calls.extend(new_calls)
            return new_calls

        # Incrementally emit any calls that are unambiguously closed by a subsequent
        # [TOOL_CALLS] marker (so trailing [CALL_ID] or incomplete JSON is never cut early).
        emitted: list[dict[str, Any]] = []
        while True:
            next_start = buf.find(MISTRAL_TOOL_CALLS, len(MISTRAL_TOOL_CALLS))
            if next_start < 0:
                break
            chunk = buf[:next_start]
            parsed = parse_mistral_tool_calls(chunk)
            if parsed.status != "parsed" or not parsed.tool_calls:
                break
            emitted.extend(parsed.tool_calls)
            self._emitted_calls.extend(parsed.tool_calls)
            buf = buf[next_start:]
        self._tool_buffer = buf
        return emitted


__all__ = [
    "MISTRAL_ARGS",
    "MISTRAL_AVAILABLE_TOOLS",
    "MISTRAL_AVAILABLE_TOOLS_END",
    "MISTRAL_CALL_ID",
    "MISTRAL_TOOL_CALLS",
    "MISTRAL_TOOL_CONTENT",
    "MISTRAL_TOOL_RESULTS",
    "MISTRAL_TOOL_RESULTS_END",
    "MistralToolCallStreamParser",
    "MistralToolParseResult",
    "NEMOCHONK_SAMPLING_DEFAULTS",
    "format_mistral_tool_calls",
    "format_mistral_tool_result",
    "generate_mistral_call_id",
    "parse_mistral_tool_calls",
    "parse_mistral_tool_calls_with_thinking",
]
