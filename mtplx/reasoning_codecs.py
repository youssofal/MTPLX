"""Backend-neutral reasoning text codecs.

Public surfaces use this module to split backend-native hidden reasoning from
visible assistant content without importing the HTTP server or MLX runtime.
Each backend owns its wire format; callers only ask for a codec by parser id.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from mtplx.chat_encoding import (
    GEMMA4_THINK_CLOSE,
    GEMMA4_THINK_OPEN,
    GEMMA4_THOUGHT_PREFIX,
    strip_gemma4_thinking_text,
)


QWEN_THINK_OPEN = "<think>"
QWEN_THINK_CLOSE = "</think>"
QWEN4_TOOL_CALL_OPEN = "<tool_call>"
MISTRAL_THINK_OPEN = "[THINK]"
MISTRAL_THINK_CLOSE = "[/THINK]"
MISTRAL_TOOL_CALLS_MARKER = "[TOOL_CALLS]"
MISTRAL_REASONING_PARSERS = {
    "mistral_think",
    "mistral",
    "mistral5",
    "nemochonk",
    "tekken",
    "tekken_v15",
}
QWEN_STYLE_REASONING_PARSERS = {"qwen3", "qwen4", "step3p5", "poolside_v1"}
QWEN_STYLE_REASONING_TAG_NAMES = (
    "think",
    "thinks",
    "thinking",
    "thought",
    "thoughts",
    "reason",
    "reasoning",
)
_QWEN_STYLE_TAG_NAME_PATTERN = "|".join(
    re.escape(name) for name in QWEN_STYLE_REASONING_TAG_NAMES
)
QWEN_STYLE_REASONING_OPEN_RE = re.compile(
    rf"<\s*(?:{_QWEN_STYLE_TAG_NAME_PATTERN})\b[^>\n]*>",
    re.IGNORECASE,
)
QWEN_STYLE_REASONING_CLOSE_RE = re.compile(
    # \b[^>\n]* tolerates suffixed spellings such as Hy3's </think:opensource>
    # (single special tokens whose text carries an :opensource suffix).
    rf"</\s*(?:{_QWEN_STYLE_TAG_NAME_PATTERN})\b[^>\n]*>",
    re.IGNORECASE,
)
QWEN_STYLE_REASONING_CONTROL_RE = re.compile(
    rf"</?\s*(?:{_QWEN_STYLE_TAG_NAME_PATTERN})\b[^>\n]*>",
    re.IGNORECASE,
)
QWEN_STYLE_REASONING_BLOCK_RE = re.compile(
    rf"<\s*(?:{_QWEN_STYLE_TAG_NAME_PATTERN})\b[^>\n]*>"
    rf".*?</\s*(?:{_QWEN_STYLE_TAG_NAME_PATTERN})\b[^>\n]*>",
    re.IGNORECASE | re.DOTALL,
)
QWEN4_TOOL_CALL_OPEN_RE = re.compile(r"<\s*tool_call\b[^>]*>", re.IGNORECASE)
QWEN4_CLOSE_OR_TOOL_RE = re.compile(
    rf"(?P<close></\s*(?:{_QWEN_STYLE_TAG_NAME_PATTERN})\b[^>\n]*>)"
    r"|(?P<tool><\s*tool_call\b[^>]*>)",
    re.IGNORECASE,
)

# Streaming holdback: never emit the tail of the pending buffer while it could
# still be the prefix of an unfinished reasoning tag. Must cover the longest
# concrete spelling including suffixed forms ("</reasoning:opensource>" — Hy3
# renames its chat tokens with an :opensource suffix at the same ids).
STREAM_TAG_HOLDBACK = max(
    max(len(name) for name in QWEN_STYLE_REASONING_TAG_NAMES)
    + len("</:opensource>"),
    32,
)


# What stands in the argument of a call is what the model writes for its user, a
# file for instance. A "<think>" or "<|im_end|>" in it is the file's. So whoever
# looks for tags in a whole reply hides the arguments first: their "<" becomes a
# code point that Unicode keeps free of characters, and is put back afterwards.
_CALL_ARGUMENT_RE = re.compile(
    r"((?:<function=[^<>]+>|</parameter>)\s*<parameter=[^<>\n]+>)(.*?)(?=</parameter>)",
    re.IGNORECASE | re.DOTALL,
)
_HIDDEN_LESS_THAN = "\ufdd0"


def hide_arguments(text: str, *, behind_thinking: bool = False) -> str:
    """``text`` without a tag in its calls' arguments. With ``behind_thinking``
    only behind the first closing tag, if there is one: a call that the thinking
    quotes and never ends must not hide it."""
    if "<parameter=" not in text.lower():
        return text
    close = QWEN_STYLE_REASONING_CLOSE_RE.search(text) if behind_thinking else None
    start = close.end() if close else 0
    return text[:start] + _CALL_ARGUMENT_RE.sub(
        lambda found: found[1] + found[2].replace("<", _HIDDEN_LESS_THAN), text[start:]
    )


def show_arguments(text: str) -> str:
    return text.replace(_HIDDEN_LESS_THAN, "<")


@dataclass(frozen=True)
class ReasoningTextParts:
    reasoning: str
    content: str


def _strip_gemma4_channel_markup(text: str) -> str:
    return (
        str(text)
        .replace(GEMMA4_THINK_OPEN, "")
        .replace(GEMMA4_THINK_CLOSE, "")
        .replace(GEMMA4_THOUGHT_PREFIX, "")
        .strip()
    )


def split_gemma4_reasoning_text(
    text: str,
    *,
    thinking_enabled: bool,
) -> ReasoningTextParts:
    raw = str(text or "")
    if not thinking_enabled:
        return ReasoningTextParts(
            "",
            _strip_gemma4_channel_markup(strip_gemma4_thinking_text(raw)),
        )
    if GEMMA4_THINK_OPEN not in raw and GEMMA4_THINK_CLOSE not in raw:
        return ReasoningTextParts("", raw.strip())

    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    position = 0
    while position < len(raw):
        open_index = raw.find(GEMMA4_THINK_OPEN, position)
        if open_index < 0:
            content_parts.append(raw[position:])
            break
        content_parts.append(raw[position:open_index])
        thought_start = open_index + len(GEMMA4_THINK_OPEN)
        close_index = raw.find(GEMMA4_THINK_CLOSE, thought_start)
        if close_index < 0:
            reasoning = raw[thought_start:]
            position = len(raw)
        else:
            reasoning = raw[thought_start:close_index]
            position = close_index + len(GEMMA4_THINK_CLOSE)
        if reasoning.startswith(GEMMA4_THOUGHT_PREFIX):
            reasoning = reasoning[len(GEMMA4_THOUGHT_PREFIX) :]
        if reasoning:
            reasoning_parts.append(reasoning)
    return ReasoningTextParts(
        "".join(reasoning_parts).strip(),
        _strip_gemma4_channel_markup("".join(content_parts)),
    )


def split_qwen_reasoning_text(
    text: str,
    *,
    thinking_enabled: bool,
) -> ReasoningTextParts:
    raw = str(text or "")
    if not thinking_enabled:
        return ReasoningTextParts("", strip_qwen_style_reasoning_from_content(raw))

    reasoning_parts: list[str] = []

    def _capture(match: re.Match[str]) -> str:
        reasoning_parts.append(match.group(1))
        return ""

    content = re.sub(
        rf"<\s*(?:{_QWEN_STYLE_TAG_NAME_PATTERN})\b[^>\n]*>"
        rf"(.*?)</\s*(?:{_QWEN_STYLE_TAG_NAME_PATTERN})\b[^>\n]*>",
        _capture,
        raw,
        flags=re.IGNORECASE | re.DOTALL,
    )
    first_close = QWEN_STYLE_REASONING_CLOSE_RE.search(content)
    if first_close and not QWEN_STYLE_REASONING_OPEN_RE.search(content):
        before = content[: first_close.start()]
        after = content[first_close.end() :]
        reasoning_parts.insert(0, before)
        content = after
    return ReasoningTextParts(
        "\n".join(part.strip() for part in reasoning_parts if part.strip()).strip(),
        strip_qwen_style_reasoning_control_markup(content).strip(),
    )


def strip_qwen_style_reasoning_control_markup(text: str) -> str:
    """Remove visible control tags used by Qwen/Step-style reasoning parsers."""

    return QWEN_STYLE_REASONING_CONTROL_RE.sub("", str(text or ""))


def split_stripped_qwen_style_reasoning(text: str) -> ReasoningTextParts:
    """Split stripped reasoning and visible content when Qwen/Step thinking is off.

    Matches ``strip_qwen_style_reasoning_from_content`` for visible content
    while capturing any closed (or orphan-closed) reasoning blocks that were
    removed, so usage accounting can report hidden ``reasoning_tokens`` and
    ``truncated_inside_reasoning`` without exposing ``reasoning_content``.
    """

    raw = hide_arguments(str(text or ""))
    stripped_parts: list[str] = []

    def _capture_block(match: re.Match[str]) -> str:
        inner = strip_qwen_style_reasoning_control_markup(match.group(1)).strip()
        if inner:
            stripped_parts.append(inner)
        return ""

    cleaned = re.sub(
        rf"<\s*(?:{_QWEN_STYLE_TAG_NAME_PATTERN})\b[^>\n]*>"
        rf"(.*?)</\s*(?:{_QWEN_STYLE_TAG_NAME_PATTERN})\b[^>\n]*>",
        _capture_block,
        raw,
        flags=re.IGNORECASE | re.DOTALL,
    )
    close_matches = list(QWEN_STYLE_REASONING_CLOSE_RE.finditer(cleaned))
    if close_matches:
        after_last_close = cleaned[close_matches[-1].end() :]
        if after_last_close.strip():
            before_last_close = strip_qwen_style_reasoning_control_markup(
                cleaned[: close_matches[-1].start()]
            ).strip()
            if before_last_close:
                stripped_parts.append(before_last_close)
            cleaned = after_last_close
    cleaned = strip_qwen_style_reasoning_control_markup(cleaned).strip()
    return ReasoningTextParts(
        show_arguments("\n".join(stripped_parts).strip()),
        show_arguments(cleaned),
    )


def strip_qwen_style_reasoning_from_content(text: str) -> str:
    """Return visible content when Qwen/Step reasoning is disabled.

    The Step 3.7 template always opens a ``<think>`` block for generation.
    Runtime integrations normally pre-close an empty thought block when
    reasoning is disabled, but models can still emit orphan close markers such
    as ``</think>`` or ``</thinks>``. Those are backend control markers, not
    assistant text. If a standalone close marker appears and has visible text
    after it, keep the text after the last close marker because that is the
    post-thought answer position in Qwen/Step templates.
    """

    return split_stripped_qwen_style_reasoning(text).content


def _split_qwen_prefilled_thinking_text(
    text: str,
    *,
    thinking_enabled: bool,
) -> ReasoningTextParts:
    """Split Qwen text when the chat template already opened `<think>`.

    Qwen can begin generated text inside a thinking block because the assistant
    generation prompt emitted the opening tag.  This path is intentionally
    separate from `split_qwen_reasoning_text`, which parses complete public
    response text after generation.
    """

    if not thinking_enabled:
        return ReasoningTextParts("", strip_qwen_style_reasoning_from_content(text))
    raw = str(text or "")
    reasoning_parts: list[str] = []
    content_parts: list[str] = []

    def append_reasoning(segment: str) -> None:
        if not segment:
            return
        if (
            reasoning_parts
            and not reasoning_parts[-1].endswith(("\n", " "))
            and not segment.startswith(("\n", " "))
        ):
            reasoning_parts.append("\n")
        reasoning_parts.append(segment)

    position = 0
    inside_thinking = True
    while position < len(raw):
        if inside_thinking:
            close_match = QWEN_STYLE_REASONING_CLOSE_RE.search(raw, position)
            if close_match is None:
                segment = (
                    raw[position:]
                )
                segment = strip_qwen_style_reasoning_control_markup(segment)
                append_reasoning(segment)
                break
            segment = raw[position : close_match.start()]
            segment = strip_qwen_style_reasoning_control_markup(segment)
            append_reasoning(segment)
            position = close_match.end()
            inside_thinking = False
            continue

        open_match = QWEN_STYLE_REASONING_OPEN_RE.search(raw, position)
        if open_match is None:
            segment = strip_qwen_style_reasoning_control_markup(raw[position:])
            if segment:
                content_parts.append(segment)
            break
        segment = strip_qwen_style_reasoning_control_markup(raw[position : open_match.start()])
        if segment:
            content_parts.append(segment)
        position = open_match.end()
        inside_thinking = True
    return ReasoningTextParts(
        "".join(reasoning_parts).strip(),
        "".join(content_parts).strip(),
    )


def _format_qwen_reasoning_history(parts: ReasoningTextParts) -> str:
    pieces: list[str] = []
    if parts.reasoning:
        pieces.append(f"{QWEN_THINK_OPEN}\n{parts.reasoning}\n{QWEN_THINK_CLOSE}")
    if parts.content:
        pieces.append(parts.content)
    return "\n\n".join(pieces)


def split_qwen4_reasoning_text(
    text: str,
    *,
    thinking_enabled: bool,
    prefilled_open: bool = False,
    allow_tool_implicit_close: bool = True,
) -> ReasoningTextParts:
    """Split compact Qwen4 ``<think>...</think>content`` text cleanly.

    Qwen4 uses compact tags with no mandatory newlines around ``<think>`` or
    ``</think>``, and treats ``<tool_call>`` as an implicit close of an active
    thought span (keeping the ``<tool_call>`` markup in visible/tool content)
    when tools are active on the request.
    """

    raw = str(text or "")
    if not thinking_enabled:
        return ReasoningTextParts("", strip_qwen_style_reasoning_from_content(raw))

    close_re = (
        QWEN4_CLOSE_OR_TOOL_RE
        if allow_tool_implicit_close
        else QWEN_STYLE_REASONING_CLOSE_RE
    )
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    pos = 0
    inside_thinking = bool(prefilled_open)
    if not inside_thinking:
        # Also detect an unclosed prefilled close marker (model emitted
        # "thoughts</think>answer" after template prefill).
        first_close = close_re.search(raw)
        first_open = QWEN_STYLE_REASONING_OPEN_RE.search(raw)
        if first_close is not None and (
            first_open is None or first_close.start() < first_open.start()
        ):
            if not allow_tool_implicit_close or first_close.group("close") is not None:
                inside_thinking = True

    while pos < len(raw):
        if inside_thinking:
            match = close_re.search(raw, pos)
            if match is None:
                seg = strip_qwen_style_reasoning_control_markup(raw[pos:])
                if seg:
                    reasoning_parts.append(seg)
                break
            seg = strip_qwen_style_reasoning_control_markup(raw[pos : match.start()])
            if seg:
                reasoning_parts.append(seg)
            if allow_tool_implicit_close and match.group("tool") is not None:
                # Implicit close on <tool_call>: preserve <tool_call> in content.
                pos = match.start()
            else:
                pos = match.end()
            inside_thinking = False
            continue

        open_match = QWEN_STYLE_REASONING_OPEN_RE.search(raw, pos)
        if open_match is None:
            seg = strip_qwen_style_reasoning_control_markup(raw[pos:])
            if seg:
                content_parts.append(seg)
            break
        seg = strip_qwen_style_reasoning_control_markup(raw[pos : open_match.start()])
        if seg:
            content_parts.append(seg)
        pos = open_match.end()
        inside_thinking = True

    return ReasoningTextParts(
        "\n".join(part.strip() for part in reasoning_parts if part.strip()).strip(),
        "".join(content_parts).strip(),
    )


def _format_qwen4_compact_reasoning_history(parts: ReasoningTextParts) -> str:
    if parts.reasoning:
        return f"{QWEN_THINK_OPEN}{parts.reasoning}{QWEN_THINK_CLOSE}{parts.content}"
    return parts.content


def normalize_qwen_thinking_tags(text: str, *, thinking_enabled: bool) -> str:
    """Return Qwen-compatible history text for a Qwen generation."""

    parts = _split_qwen_prefilled_thinking_text(
        text,
        thinking_enabled=thinking_enabled,
    )
    if not thinking_enabled:
        return parts.content
    return _format_qwen_reasoning_history(parts)


def _strip_mistral_reasoning_control_markup(text: str) -> str:
    return (
        str(text or "")
        .replace(MISTRAL_THINK_OPEN, "")
        .replace(MISTRAL_THINK_CLOSE, "")
    )


def _strip_mistral_reasoning_from_content(text: str) -> str:
    raw = str(text or "")
    cleaned = re.sub(
        re.escape(MISTRAL_THINK_OPEN) + r".*?" + re.escape(MISTRAL_THINK_CLOSE),
        "",
        raw,
        flags=re.DOTALL,
    )
    last_close = cleaned.rfind(MISTRAL_THINK_CLOSE)
    if last_close >= 0:
        after = cleaned[last_close + len(MISTRAL_THINK_CLOSE) :]
        if after.strip():
            cleaned = after
    return _strip_mistral_reasoning_control_markup(cleaned).strip()


def split_mistral_reasoning_text(
    text: str,
    *,
    thinking_enabled: bool,
    prefilled_open: bool = False,
    allow_tool_implicit_close: bool = True,
) -> ReasoningTextParts:
    """Split Mistral 5 / Tekken v15 ``[THINK]...[/THINK]`` reasoning from visible content.

    Once ``[TOOL_CALLS]`` starts outside an active thought block (or implicitly
    closes one), everything from ``[TOOL_CALLS]`` onward is preserved verbatim
    in ``content`` so literal ``[THINK]...[/THINK]`` strings inside tool JSON
    arguments are never stripped or misclassified.
    """
    raw = str(text or "")

    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    pos = 0
    inside_thinking = bool(prefilled_open)
    if not inside_thinking:
        first_close = raw.find(MISTRAL_THINK_CLOSE)
        first_open = raw.find(MISTRAL_THINK_OPEN)
        first_tool = raw.find(MISTRAL_TOOL_CALLS_MARKER)
        if (
            first_close >= 0
            and (first_open < 0 or first_close < first_open)
            and (first_tool < 0 or first_close < first_tool)
        ):
            inside_thinking = True

    while pos < len(raw):
        if inside_thinking:
            close_idx = raw.find(MISTRAL_THINK_CLOSE, pos)
            tool_idx = (
                raw.find(MISTRAL_TOOL_CALLS_MARKER, pos)
                if allow_tool_implicit_close
                else -1
            )
            if close_idx >= 0 and (tool_idx < 0 or close_idx <= tool_idx):
                if thinking_enabled:
                    seg = _strip_mistral_reasoning_control_markup(raw[pos:close_idx])
                    if seg:
                        reasoning_parts.append(seg)
                pos = close_idx + len(MISTRAL_THINK_CLOSE)
                inside_thinking = False
                continue
            if tool_idx >= 0:
                if thinking_enabled:
                    seg = _strip_mistral_reasoning_control_markup(raw[pos:tool_idx])
                    if seg:
                        reasoning_parts.append(seg)
                # Preserve [TOOL_CALLS] and everything after it verbatim.
                content_parts.append(raw[tool_idx:])
                break
            if thinking_enabled:
                seg = _strip_mistral_reasoning_control_markup(raw[pos:])
                if seg:
                    reasoning_parts.append(seg)
            break

        open_idx = raw.find(MISTRAL_THINK_OPEN, pos)
        tool_idx = raw.find(MISTRAL_TOOL_CALLS_MARKER, pos)
        if tool_idx >= 0 and (open_idx < 0 or tool_idx < open_idx):
            # Tool calls begin before any further [THINK]: preserve tool section verbatim!
            prefix = _strip_mistral_reasoning_control_markup(raw[pos:tool_idx])
            if prefix:
                content_parts.append(prefix)
            content_parts.append(raw[tool_idx:])
            break
        if open_idx < 0:
            seg = _strip_mistral_reasoning_control_markup(raw[pos:])
            if seg:
                content_parts.append(seg)
            break
        seg = _strip_mistral_reasoning_control_markup(raw[pos:open_idx])
        if seg:
            content_parts.append(seg)
        pos = open_idx + len(MISTRAL_THINK_OPEN)
        inside_thinking = True

    reasoning_out = (
        "\n".join(part.strip() for part in reasoning_parts if part.strip()).strip()
        if thinking_enabled
        else ""
    )
    return ReasoningTextParts(reasoning_out, "".join(content_parts).strip())


def normalize_reasoning_tags(
    text: str,
    *,
    parser: str,
    thinking_enabled: bool,
) -> str:
    """Return Qwen-style history tags from any backend-native reasoning codec."""

    parser_id = str(parser or "none").lower()
    if parser_id == "gemma4":
        parts = split_gemma4_reasoning_text(text, thinking_enabled=thinking_enabled)
        if not thinking_enabled:
            return parts.content
        return _format_qwen_reasoning_history(parts)
    if parser_id in MISTRAL_REASONING_PARSERS:
        parts = split_mistral_reasoning_text(text, thinking_enabled=thinking_enabled)
        if not thinking_enabled:
            return parts.content
        return _format_qwen_reasoning_history(parts)
    if parser_id == "lfm2":
        # LFM templates never prefill an open think tag, so text without one is
        # entirely visible content; the prefilled-thinking normalizer would
        # misfile it as reasoning.
        parts = split_qwen_reasoning_text(text, thinking_enabled=thinking_enabled)
        if not thinking_enabled:
            return parts.content
        return _format_qwen_reasoning_history(parts)
    if parser_id == "qwen4":
        parts = split_qwen4_reasoning_text(
            text,
            thinking_enabled=thinking_enabled,
            prefilled_open=True,
        )
        if not thinking_enabled:
            return parts.content
        return _format_qwen4_compact_reasoning_history(parts)
    if parser_id in QWEN_STYLE_REASONING_PARSERS:
        return normalize_qwen_thinking_tags(
            text,
            thinking_enabled=thinking_enabled,
        )
    return str(text or "").strip()


def split_reasoning_text(
    text: str,
    *,
    parser: str,
    thinking_enabled: bool,
    prefilled_open: bool = False,
    allow_tool_implicit_close: bool = True,
) -> ReasoningTextParts:
    parser_id = str(parser or "none").lower()
    if parser_id == "gemma4":
        return split_gemma4_reasoning_text(text, thinking_enabled=thinking_enabled)
    if parser_id in MISTRAL_REASONING_PARSERS:
        return split_mistral_reasoning_text(
            text,
            thinking_enabled=thinking_enabled,
            prefilled_open=prefilled_open,
            allow_tool_implicit_close=allow_tool_implicit_close,
        )
    if parser_id == "qwen4":
        return split_qwen4_reasoning_text(
            text,
            thinking_enabled=thinking_enabled,
            prefilled_open=prefilled_open,
            allow_tool_implicit_close=allow_tool_implicit_close,
        )
    if parser_id == "lfm2":
        return split_qwen_reasoning_text(text, thinking_enabled=thinking_enabled)
    if parser_id in QWEN_STYLE_REASONING_PARSERS:
        if prefilled_open:
            return _split_qwen_prefilled_thinking_text(
                text, thinking_enabled=thinking_enabled
            )
        return split_qwen_reasoning_text(text, thinking_enabled=thinking_enabled)
    return ReasoningTextParts("", str(text or "").strip())


class ReasoningContentStreamSplitter:
    """Incrementally split backend-native reasoning from visible content.

    This class is the whole contract the server's stream lane reads from a
    splitter, whichever codec built it. It is stated here once because it had
    drifted: the lane read a member that only the server's own Qwen splitter
    defined, so every streamed Gemma 4 turn without tools failed at the finish
    frame after a successful generation (#517).

    * ``start()``, ``feed(text)`` and ``finish(...)`` return ``(field, text)``
      chunks, ``field`` being ``"reasoning_content"`` or ``"content"``.
    * ``finish(recover_unclosed_reasoning_as_content=True)``: the turn stopped
      inside a think block and nothing visible was ever emitted, so the
      reasoning is handed to the content channel instead of leaving the user
      an empty reply.
    * ``reentry_count``: think blocks re-entered after the first.
    * ``suppressed_tool_markup_chars``: characters of tool-call markup the
      splitter withheld from the visible channel because the request declared
      no tools. A codec that never withholds markup reports 0.
    * ``tool_preamble_recovered_content``: pre-tool-call text ``finish`` hands
      back for the content channel, or ``None``.
    * Streamed content concatenates to the same leading edge as the
      non-stream split, which strips it: whitespace before the first visible
      character (the model's "\n\n" after the close tag) is dropped, even
      when it arrives in a later chunk than the tag.

    A codec implements ``_feed`` and ``_finish``; the public methods own the
    bookkeeping, so a new codec cannot satisfy half of the contract.
    """

    def __init__(self, *, thinking_enabled: bool) -> None:
        self._thinking_enabled = thinking_enabled
        self._reentry_count = 0
        self.suppressed_tool_markup_chars = 0
        self.tool_preamble_recovered_content: str | None = None
        self._streamed_reasoning: list[str] = []
        self._streamed_content = False

    @property
    def reentry_count(self) -> int:
        return self._reentry_count

    def start(self) -> list[tuple[str, str]]:
        return []

    def feed(self, text: str) -> list[tuple[str, str]]:
        return self._observe(self._feed(text))

    def finish(
        self,
        *,
        recover_unclosed_reasoning_as_content: bool | None = None,
    ) -> list[tuple[str, str]]:
        chunks = self._observe(self._finish())
        if (
            recover_unclosed_reasoning_as_content
            and self._thinking_enabled
            and not self._streamed_content
        ):
            recovered = "".join(self._streamed_reasoning).strip()
            if recovered:
                self._streamed_content = True
                chunks.append(("content", recovered))
        return chunks

    def _feed(self, text: str) -> list[tuple[str, str]]:
        raise NotImplementedError

    def _finish(self) -> list[tuple[str, str]]:
        raise NotImplementedError

    def _observe(self, chunks: list[tuple[str, str]]) -> list[tuple[str, str]]:
        observed: list[tuple[str, str]] = []
        for field, text in chunks:
            if field == "reasoning_content":
                self._streamed_reasoning.append(text)
            elif field == "content":
                if not self._streamed_content:
                    text = text.lstrip()
                if not text:
                    continue
                self._streamed_content = True
            observed.append((field, text))
        return observed


class QwenThinkingContentStreamSplitter(ReasoningContentStreamSplitter):
    def __init__(self, *, thinking_enabled: bool) -> None:
        super().__init__(thinking_enabled=thinking_enabled)
        self._inside_thinking = thinking_enabled
        self._disabled_inside_reasoning = False
        self._disabled_visible_started = False
        self._pending = ""

    def _feed(self, text: str) -> list[tuple[str, str]]:
        if not text:
            return []
        if not self._thinking_enabled:
            self._pending += text
            return self._drain_disabled(final=False)
        self._pending += text
        return self._drain(final=False)

    def _finish(self) -> list[tuple[str, str]]:
        chunks = (
            self._drain(final=True)
            if self._thinking_enabled
            else self._drain_disabled(final=True)
        )
        self._inside_thinking = False
        return chunks

    def _append_chunk(
        self,
        chunks: list[tuple[str, str]],
        field: str,
        text: str,
    ) -> None:
        cleaned = strip_qwen_style_reasoning_control_markup(text)
        if cleaned:
            chunks.append((field, cleaned))

    def _drain_disabled(self, *, final: bool) -> list[tuple[str, str]]:
        chunks: list[tuple[str, str]] = []
        keep = STREAM_TAG_HOLDBACK
        initial_hold = 384
        while self._pending:
            if self._disabled_inside_reasoning:
                close_match = QWEN_STYLE_REASONING_CLOSE_RE.search(self._pending)
                if close_match is None:
                    if final:
                        self._pending = ""
                    else:
                        self._pending = self._pending[-keep:]
                    break
                self._pending = self._pending[close_match.end() :].lstrip()
                self._disabled_inside_reasoning = False
                self._disabled_visible_started = True
                continue
            block_cleaned = QWEN_STYLE_REASONING_BLOCK_RE.sub("", self._pending)
            if block_cleaned != self._pending:
                self._pending = block_cleaned
                if not self._pending:
                    break
                continue
            close_match = QWEN_STYLE_REASONING_CLOSE_RE.search(self._pending)
            if close_match is not None:
                self._pending = self._pending[close_match.end() :].lstrip()
                self._disabled_visible_started = True
                continue
            open_match = QWEN_STYLE_REASONING_OPEN_RE.search(self._pending)
            if open_match is not None:
                before = self._pending[: open_match.start()]
                if before:
                    self._append_chunk(chunks, "content", before)
                    self._disabled_visible_started = True
                self._reentry_count += 1
                self._pending = self._pending[open_match.end() :]
                self._disabled_inside_reasoning = True
                continue
            if (
                not final
                and not self._disabled_visible_started
                and len(self._pending) < initial_hold
            ):
                break
            emit_len = len(self._pending) if final else max(0, len(self._pending) - keep)
            if emit_len <= 0:
                break
            self._append_chunk(chunks, "content", self._pending[:emit_len])
            self._disabled_visible_started = True
            self._pending = self._pending[emit_len:]
            break
        return chunks

    def _drain(self, *, final: bool) -> list[tuple[str, str]]:
        chunks: list[tuple[str, str]] = []
        # Hold back enough trailing bytes to cover the longest reasoning tag
        # (e.g. "</reasoning>"); using only the "<think>"/"</think>" lengths
        # let a longer alias tag split across chunks leak into visible content.
        # Mirrors _drain_disabled's window.
        keep = STREAM_TAG_HOLDBACK
        while self._pending:
            if self._inside_thinking:
                close_match = QWEN_STYLE_REASONING_CLOSE_RE.search(self._pending)
                if close_match is None:
                    emit_len = (
                        len(self._pending)
                        if final
                        else max(0, len(self._pending) - keep)
                    )
                    if emit_len <= 0:
                        break
                    self._append_chunk(
                        chunks,
                        "reasoning_content",
                        self._pending[:emit_len],
                    )
                    self._pending = self._pending[emit_len:]
                    break
                self._append_chunk(
                    chunks,
                    "reasoning_content",
                    self._pending[: close_match.start()],
                )
                self._pending = self._pending[close_match.end() :].lstrip()
                self._inside_thinking = False
                continue

            open_match = QWEN_STYLE_REASONING_OPEN_RE.search(self._pending)
            if open_match is None:
                emit_len = (
                    len(self._pending) if final else max(0, len(self._pending) - keep)
                )
                if emit_len <= 0:
                    break
                self._append_chunk(chunks, "content", self._pending[:emit_len])
                self._pending = self._pending[emit_len:]
                break
            self._append_chunk(chunks, "content", self._pending[: open_match.start()])
            self._pending = self._pending[open_match.end() :]
            self._inside_thinking = True
            self._reentry_count += 1
        return chunks


class Qwen4ThinkingContentStreamSplitter(QwenThinkingContentStreamSplitter):
    """Streaming splitter for Qwen4's compact ``<think>...</think>`` format.

    Closes an active thought block on either ``</think>`` (consuming the tag)
    or ``<tool_call>`` (keeping ``<tool_call>`` in the visible/tool channel).
    """

    def _drain(self, *, final: bool) -> list[tuple[str, str]]:
        chunks: list[tuple[str, str]] = []
        keep = STREAM_TAG_HOLDBACK
        while self._pending:
            if self._inside_thinking:
                match = QWEN4_CLOSE_OR_TOOL_RE.search(self._pending)
                if match is None:
                    emit_len = (
                        len(self._pending)
                        if final
                        else max(0, len(self._pending) - keep)
                    )
                    if emit_len <= 0:
                        break
                    self._append_chunk(
                        chunks,
                        "reasoning_content",
                        self._pending[:emit_len],
                    )
                    self._pending = self._pending[emit_len:]
                    break
                self._append_chunk(
                    chunks,
                    "reasoning_content",
                    self._pending[: match.start()],
                )
                if match.group("tool") is not None:
                    self._pending = self._pending[match.start() :]
                else:
                    self._pending = self._pending[match.end() :]
                self._inside_thinking = False
                continue

            open_match = QWEN_STYLE_REASONING_OPEN_RE.search(self._pending)
            if open_match is None:
                emit_len = (
                    len(self._pending) if final else max(0, len(self._pending) - keep)
                )
                if emit_len <= 0:
                    break
                self._append_chunk(chunks, "content", self._pending[:emit_len])
                self._pending = self._pending[emit_len:]
                break
            self._append_chunk(chunks, "content", self._pending[: open_match.start()])
            self._pending = self._pending[open_match.end() :]
            self._inside_thinking = True
            self._reentry_count += 1
        return chunks


class Lfm2ThinkingContentStreamSplitter(QwenThinkingContentStreamSplitter):
    """Think-tag splitter for templates that do not prefill the open tag.

    LFM generation prompts end at ``<|im_start|>assistant`` with no opened
    ``<think>``, so the stream starts in visible content and enters the
    reasoning channel only when the model emits a literal open tag. The
    inherited splitter assumes a prefilled open tag and would classify a
    no-thinking response as reasoning until a close tag that never arrives.
    """

    def __init__(self, *, thinking_enabled: bool) -> None:
        super().__init__(thinking_enabled=thinking_enabled)
        self._inside_thinking = False


class Gemma4ThinkingContentStreamSplitter(ReasoningContentStreamSplitter):
    def __init__(self, *, thinking_enabled: bool) -> None:
        super().__init__(thinking_enabled=thinking_enabled)
        self._inside_thinking = False
        self._pending = ""
        self._reasoning_prefix_buffer = ""
        self._reasoning_prefix_stripped = False

    def _feed(self, text: str) -> list[tuple[str, str]]:
        if not text:
            return []
        self._pending += text
        return self._drain(final=False)

    def _finish(self) -> list[tuple[str, str]]:
        chunks = self._drain(final=True)
        self._inside_thinking = False
        return chunks

    def _append_content(
        self,
        chunks: list[tuple[str, str]],
        text: str,
    ) -> None:
        cleaned = self._strip_channel_markup(text)
        if cleaned:
            chunks.append(("content", cleaned))

    def _append_reasoning(
        self,
        chunks: list[tuple[str, str]],
        text: str,
    ) -> None:
        if not text:
            return
        if not self._thinking_enabled:
            return
        if not self._reasoning_prefix_stripped:
            self._reasoning_prefix_buffer += text
            if GEMMA4_THOUGHT_PREFIX.startswith(self._reasoning_prefix_buffer):
                return
            if self._reasoning_prefix_buffer.startswith(GEMMA4_THOUGHT_PREFIX):
                text = self._reasoning_prefix_buffer[len(GEMMA4_THOUGHT_PREFIX) :]
            else:
                text = self._reasoning_prefix_buffer
            self._reasoning_prefix_buffer = ""
            self._reasoning_prefix_stripped = True
        if text:
            chunks.append(("reasoning_content", text))

    def _drain(self, *, final: bool) -> list[tuple[str, str]]:
        chunks: list[tuple[str, str]] = []
        keep = max(len(GEMMA4_THINK_OPEN), len(GEMMA4_THINK_CLOSE)) - 1
        while self._pending:
            if self._inside_thinking:
                close_index = self._pending.find(GEMMA4_THINK_CLOSE)
                if close_index < 0:
                    emit_len = (
                        len(self._pending)
                        if final
                        else max(0, len(self._pending) - keep)
                    )
                    if emit_len <= 0:
                        break
                    self._append_reasoning(chunks, self._pending[:emit_len])
                    self._pending = self._pending[emit_len:]
                    break
                self._append_reasoning(chunks, self._pending[:close_index])
                self._pending = self._pending[
                    close_index + len(GEMMA4_THINK_CLOSE) :
                ].lstrip()
                self._inside_thinking = False
                continue

            open_index = self._pending.find(GEMMA4_THINK_OPEN)
            if open_index < 0:
                emit_len = (
                    len(self._pending) if final else max(0, len(self._pending) - keep)
                )
                if emit_len <= 0:
                    break
                self._append_content(chunks, self._pending[:emit_len])
                self._pending = self._pending[emit_len:]
                break
            self._append_content(chunks, self._pending[:open_index])
            self._pending = self._pending[open_index + len(GEMMA4_THINK_OPEN) :]
            self._inside_thinking = True
            self._reentry_count += 1
        return chunks

    @staticmethod
    def _strip_channel_markup(text: str) -> str:
        return (
            text.replace(GEMMA4_THINK_OPEN + GEMMA4_THOUGHT_PREFIX, "")
            .replace(GEMMA4_THINK_OPEN, "")
            .replace(GEMMA4_THINK_CLOSE, "")
        )


class MistralThinkingContentStreamSplitter(ReasoningContentStreamSplitter):
    """Incremental stream splitter for Mistral 5 ``[THINK]...[/THINK]`` delimiters.

    Tekken v15 generation prompts do not prefill ``[THINK]`` by default, so the
    splitter starts in visible content unless ``prefilled_open=True`` is passed,
    and closes an active thought span on either ``[/THINK]`` (consumed) or
    ``[TOOL_CALLS]`` (kept in the content/tool channel).
    """

    def __init__(
        self,
        *,
        thinking_enabled: bool,
        prefilled_open: bool = False,
    ) -> None:
        super().__init__(thinking_enabled=thinking_enabled)
        self._inside_thinking = bool(prefilled_open)
        self._in_tool_calls = False
        self._pending = ""

    def _feed(self, text: str) -> list[tuple[str, str]]:
        if not text:
            return []
        if self._in_tool_calls:
            return [("content", text)]
        self._pending += text
        return self._drain(final=False)

    def _finish(self) -> list[tuple[str, str]]:
        chunks = self._drain(final=True)
        self._inside_thinking = False
        return chunks

    def _drain(self, *, final: bool) -> list[tuple[str, str]]:
        chunks: list[tuple[str, str]] = []
        keep = max(
            len(MISTRAL_THINK_OPEN),
            len(MISTRAL_THINK_CLOSE),
            len(MISTRAL_TOOL_CALLS_MARKER),
        ) - 1
        while self._pending:
            if self._in_tool_calls:
                chunks.append(("content", self._pending))
                self._pending = ""
                break

            if self._inside_thinking:
                close_idx = self._pending.find(MISTRAL_THINK_CLOSE)
                tool_idx = self._pending.find(MISTRAL_TOOL_CALLS_MARKER)
                if close_idx >= 0 and (tool_idx < 0 or close_idx <= tool_idx):
                    seg = _strip_mistral_reasoning_control_markup(self._pending[:close_idx])
                    if self._thinking_enabled and seg:
                        chunks.append(("reasoning_content", seg))
                    self._pending = self._pending[close_idx + len(MISTRAL_THINK_CLOSE) :]
                    self._inside_thinking = False
                    continue
                if tool_idx >= 0:
                    seg = _strip_mistral_reasoning_control_markup(self._pending[:tool_idx])
                    if self._thinking_enabled and seg:
                        chunks.append(("reasoning_content", seg))
                    tail = self._pending[tool_idx:]
                    self._pending = ""
                    self._inside_thinking = False
                    self._in_tool_calls = True
                    if tail:
                        chunks.append(("content", tail))
                    break
                emit_len = (
                    len(self._pending) if final else max(0, len(self._pending) - keep)
                )
                if emit_len <= 0:
                    break
                seg = _strip_mistral_reasoning_control_markup(self._pending[:emit_len])
                if self._thinking_enabled and seg:
                    chunks.append(("reasoning_content", seg))
                self._pending = self._pending[emit_len:]
                break

            open_idx = self._pending.find(MISTRAL_THINK_OPEN)
            tool_idx = self._pending.find(MISTRAL_TOOL_CALLS_MARKER)
            if tool_idx >= 0 and (open_idx < 0 or tool_idx < open_idx):
                prefix = _strip_mistral_reasoning_control_markup(self._pending[:tool_idx])
                tail = self._pending[tool_idx:]
                self._pending = ""
                self._in_tool_calls = True
                combined = prefix + tail
                if combined:
                    chunks.append(("content", combined))
                break
            if open_idx < 0:
                emit_len = (
                    len(self._pending) if final else max(0, len(self._pending) - keep)
                )
                if emit_len <= 0:
                    break
                seg = _strip_mistral_reasoning_control_markup(self._pending[:emit_len])
                if seg:
                    chunks.append(("content", seg))
                self._pending = self._pending[emit_len:]
                break
            seg = _strip_mistral_reasoning_control_markup(self._pending[:open_idx])
            if seg:
                chunks.append(("content", seg))
            self._pending = self._pending[open_idx + len(MISTRAL_THINK_OPEN) :]
            self._inside_thinking = True
            self._reentry_count += 1
        return chunks


class ThinkingContentStreamNormalizer(QwenThinkingContentStreamSplitter):
    """Compatibility wrapper returning only text chunks."""

    def start(self) -> list[str]:
        return [text for _, text in super().start()]

    def feed(self, text: str) -> list[str]:
        return [chunk for _, chunk in super().feed(text)]

    def finish(
        self,
        *,
        recover_unclosed_reasoning_as_content: bool | None = None,
    ) -> list[str]:
        return [
            chunk
            for _, chunk in super().finish(
                recover_unclosed_reasoning_as_content=(
                    recover_unclosed_reasoning_as_content
                )
            )
        ]


def stream_splitter_for_parser(
    parser: str,
    *,
    thinking_enabled: bool,
) -> ReasoningContentStreamSplitter:
    parser_id = str(parser or "none").lower()
    if parser_id == "gemma4":
        return Gemma4ThinkingContentStreamSplitter(
            thinking_enabled=thinking_enabled,
        )
    if parser_id in MISTRAL_REASONING_PARSERS:
        return MistralThinkingContentStreamSplitter(
            thinking_enabled=thinking_enabled,
        )
    if parser_id == "qwen4":
        return Qwen4ThinkingContentStreamSplitter(thinking_enabled=thinking_enabled)
    if parser_id == "lfm2":
        return Lfm2ThinkingContentStreamSplitter(thinking_enabled=thinking_enabled)
    if parser_id in QWEN_STYLE_REASONING_PARSERS:
        return QwenThinkingContentStreamSplitter(thinking_enabled=thinking_enabled)
    return QwenThinkingContentStreamSplitter(thinking_enabled=False)
