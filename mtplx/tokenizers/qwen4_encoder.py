"""Clean-room segment-wise token-ID encoder for the Qwen4 chat protocol.

This module implements the Qwen4 wire protocol natively in Python without
executing a Jinja template at request time:

* Typed segments (``control``, ``text``, ``media``) separate protocol control
  tokens from untrusted text. Control tokens resolve strictly to their exact
  special-token IDs; user, system, developer, assistant, tool, and parameter
  text segments are tokenized with added/special-token matching disabled so
  literal ``<|im_end|>`` or ``<tool_call>`` strings in text can never inject
  control tokens.
* Consecutive ``tool`` turns following an assistant turn with ``tool_calls``
  are reordered to match ``tool_calls[].id`` **before** media collection so
  multimodal items inside tool outputs remain bound to their exact spans.
* Tool call ``function.arguments`` accepts both JSON strings (standard chat
  API wire format) and Python ``dict`` objects cleanly.
* Effort resolution delegates to
  ``mtplx.reasoning_effort.resolve_qwen4_reasoning_effort`` (mapping
  ``medium -> high`` with a visible receipt note and never emitting
  conflicting ``enable_thinking`` + ``reasoning_effort``).
* ``preserve_thinking`` defaults to ``True``; ``splice_stored_reasoning``
  re-attaches server-stored assistant reasoning when clients strip
  ``<think>...</think>`` from history, avoiding prefix-cache misses.
* Tokenizer asset loading resolves both root ``tokenizer.json`` and
  ``tokenizer-compat/tokenizer.json`` and asserts ``model.ignore_merges``
  survives backend loading.
"""

from __future__ import annotations

import collections
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, NamedTuple, Sequence

from mtplx.chat_encode_cache import PieceMemo, remembering
from mtplx.reasoning_codecs import split_qwen4_reasoning_text
from mtplx.reasoning_effort import (
    QWEN4_DEFAULT_EFFORT,
    ResolvedQwen4Effort,
    effort_aware_prefix_anchor_key,
    resolve_qwen4_reasoning_effort,
)

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
VISION_START = "<|vision_start|>"
IMAGE_PAD = "<|image_pad|>"
VIDEO_PAD = "<|video_pad|>"
VISION_END = "<|vision_end|>"
AUDIO_START = "<|audio_start|>"
AUDIO_PAD = "<|audio_pad|>"
AUDIO_END = "<|audio_end|>"

QWEN4_CONTROL_TOKENS: tuple[str, ...] = (
    IM_START,
    IM_END,
    THINK_OPEN,
    THINK_CLOSE,
    TOOL_CALL_OPEN,
    TOOL_CALL_CLOSE,
    VISION_START,
    IMAGE_PAD,
    VIDEO_PAD,
    VISION_END,
    AUDIO_START,
    AUDIO_PAD,
    AUDIO_END,
)

_CONTROL_TOKEN_SPLIT_RE = re.compile(
    "(" + "|".join(re.escape(tok) for tok in sorted(QWEN4_CONTROL_TOKENS, key=len, reverse=True)) + ")"
)

_TOKENIZER_JSON_RELPATHS: tuple[tuple[str, ...], ...] = (
    ("tokenizer.json",),
    ("tokenizer-compat", "tokenizer.json"),
)

# Bounded LRU cache of added-token-free Rust tokenizers keyed by id(backend)
# with identity verification (PyO3 ``tokenizers.Tokenizer`` is not weakrefable).
_PLAIN_BACKEND_CACHE_MAX = 8
_PLAIN_BACKEND_CACHE: "collections.OrderedDict[int, tuple[Any, Any, dict[frozenset[int], PieceMemo]]]" = (
    collections.OrderedDict()
)


class Qwen4Segment(NamedTuple):
    """One typed piece of a rendered Qwen4 prompt before tokenization."""

    kind: str  # "control" | "text" | "media"
    text: str
    is_assistant: bool = False
    media_kind: str | None = None


@dataclass(frozen=True)
class Qwen4EncodedPrompt:
    """Result of clean-room segment-wise Qwen4 encoding."""

    token_ids: list[int]
    segments: tuple[Qwen4Segment, ...]
    segment_starts: tuple[int, ...]
    media_items: tuple[dict[str, Any], ...]
    ordered_messages: tuple[dict[str, Any], ...]
    effort: str
    enable_thinking: bool
    effort_mapped_from: str | None = None
    effort_note: str | None = None
    prefix_anchor_key: str = ""
    template_kwargs: dict[str, Any] = field(default_factory=dict)
    # What PieceMemo copied of this prompt and what it tokenized.
    reuse: dict[str, int] = field(default_factory=dict)

    @property
    def assistant_mask(self) -> list[int]:
        """1 for each token the assistant wrote (media placeholders never are)."""

        mask: list[int] = []
        for seg, start, end in zip(
            self.segments, self.segment_starts, self.segment_starts[1:]
        ):
            wrote = seg.is_assistant and seg.kind != "media"
            mask += [int(wrote)] * (end - start)
        return mask

    @property
    def rendered_text(self) -> str:
        """Diagnostic string view of all segments (for inspection/tests only)."""

        return "".join(seg.text for seg in self.segments)


# ---------------------------------------------------------------------------
# Tokenizer asset discovery & load-time ignore_merges invariant
# ---------------------------------------------------------------------------


def _is_nonzero_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def resolve_tokenizer_json_path(model_path: Path | str) -> Path | None:
    """Return ``tokenizer.json`` or fallback ``tokenizer-compat/tokenizer.json``."""

    root = Path(model_path)
    for parts in _TOKENIZER_JSON_RELPATHS:
        candidate = root.joinpath(*parts)
        if _is_nonzero_file(candidate):
            return candidate
    return None


def tokenizer_json_declares_ignore_merges(tokenizer_json_path: Path | str) -> bool:
    """True when ``tokenizer.json`` declares ``model.ignore_merges: true``."""

    try:
        payload = json.loads(Path(tokenizer_json_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    model = payload.get("model")
    return isinstance(model, dict) and bool(model.get("ignore_merges"))


def _fast_tokenizer_backend(tokenizer: Any) -> Any | None:
    """Locate the underlying ``tokenizers.Tokenizer`` instance, if any."""

    for candidate in (tokenizer, getattr(tokenizer, "_tokenizer", None)):
        if candidate is None:
            continue
        if hasattr(candidate, "to_str") and hasattr(candidate, "encode") and hasattr(candidate, "token_to_id"):
            return candidate
        backend = getattr(candidate, "backend_tokenizer", None)
        if backend is None:
            inner = getattr(candidate, "_tokenizer", None)
            if inner is not None and hasattr(inner, "to_str") and hasattr(inner, "encode"):
                backend = inner
        if backend is not None and hasattr(backend, "to_str") and hasattr(backend, "encode"):
            return backend
    return None


def assert_ignore_merges_preserved(
    tokenizer: Any,
    model_path: Path | str,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Fail loudly if the loaded tokenizer dropped ``model.ignore_merges=True``.

    Some tokenizer wrapper loaders reconstruct the BPE model from vocab/merges
    and silently discard ``ignore_merges``, changing tokenization on Qwen4
    checkpoints without raising. Checking the live backend state at load time
    catches that silent corruption immediately.
    """

    tok_path = resolve_tokenizer_json_path(model_path)
    if tok_path is None:
        return None
    if not tokenizer_json_declares_ignore_merges(tok_path):
        return None

    rel = str(tok_path.relative_to(Path(model_path)))
    backend = _fast_tokenizer_backend(tokenizer)
    if backend is None:
        # Custom/mock tokenizers may expose an explicit attribute for inspection.
        live_flag = getattr(tokenizer, "ignore_merges", None)
        if live_flag is False:
            raise RuntimeError(
                f"Tokenizer loaded from {model_path} dropped model.ignore_merges=True "
                f"(declared in {rel})."
            )
        if live_flag is True:
            return {"ignore_merges": True, "source": rel}
        return None

    try:
        live_state = json.loads(backend.to_str())
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Unable to verify model.ignore_merges on tokenizer loaded from {model_path}: {exc}"
        ) from exc

    live_model = live_state.get("model") if isinstance(live_state, dict) else None
    preserved = isinstance(live_model, dict) and bool(live_model.get("ignore_merges"))
    if not preserved:
        raise RuntimeError(
            f"Tokenizer loaded from {model_path} silently stripped model.ignore_merges=True "
            f"(declared in {rel}). Refusing to serve with corrupted BPE merge behavior."
        )
    return {"ignore_merges": True, "source": rel}


# ---------------------------------------------------------------------------
# Message normalization, tool-result reordering before media, stored reasoning
# ---------------------------------------------------------------------------


def _normalize_tool_arguments(arguments: Any) -> dict[str, Any]:
    """Normalize OpenAI JSON-string or dict ``function.arguments`` into a dict."""

    if isinstance(arguments, Mapping):
        return dict(arguments)
    if arguments is None:
        return {}
    if isinstance(arguments, str):
        text = arguments.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {"raw": arguments}
        if isinstance(parsed, Mapping):
            return dict(parsed)
        return {"value": parsed}
    return {"value": arguments}


def _normalize_tool_call(call: Mapping[str, Any]) -> dict[str, Any]:
    fn = call.get("function")
    if isinstance(fn, Mapping):
        name = str(fn.get("name") or "")
        args = _normalize_tool_arguments(fn.get("arguments"))
    else:
        name = str(call.get("name") or "")
        args = _normalize_tool_arguments(call.get("arguments"))
    out: dict[str, Any] = {
        "name": name,
        "arguments": args,
    }
    if call.get("id") is not None:
        out["id"] = str(call["id"])
    return out


def _media_kind_of_part(part: Mapping[str, Any]) -> str | None:
    part_type = str(part.get("type") or "").strip().lower()
    if part_type in {"image", "image_url", "input_image"} or "image" in part or "image_url" in part:
        return "image"
    if part_type in {"video", "video_url", "input_video"} or "video" in part or "video_url" in part:
        return "video"
    if part_type in {"audio", "audio_url", "input_audio"} or "audio" in part or "audio_url" in part or "input_audio" in part:
        return "audio"
    return None


def _extract_media_payload(part: Mapping[str, Any], kind: str) -> dict[str, Any]:
    item: dict[str, Any] = {"type": kind}
    for key in ("url", "image", "image_url", "video", "video_url", "audio", "audio_url", "input_audio", "path", "data"):
        if key in part and part[key] is not None:
            val = part[key]
            if isinstance(val, Mapping) and "url" in val:
                item["url"] = val["url"]
            else:
                item[key] = val
    if "tool_call_id" in part:
        item["tool_call_id"] = part["tool_call_id"]
    return item


def order_messages_before_media(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reorder consecutive ``tool`` turns to match ``tool_calls[].id`` BEFORE media collection.

    When an assistant issues parallel tool calls ``[id_A, id_B]`` and tool
    responses arrive out of order ``[tool(id_B, img_B), tool(id_A, img_A)]``,
    the protocol reorders the tool turns to ``[id_A, id_B]``. Collecting media
    **after** reordering guarantees ``media_items[0]`` is ``img_A`` and
    ``media_items[1]`` is ``img_B`` — matching the order of emitted
    ``<|image_pad|>`` / ``<|video_pad|>`` spans.
    """

    ordered: list[dict[str, Any]] = []
    idx = 0
    total = len(messages)
    while idx < total:
        msg = dict(messages[idx])
        role = str(msg.get("role") or "").strip().lower()
        ordered.append(msg)
        idx += 1

        if role == "assistant" and msg.get("tool_calls"):
            raw_calls = msg.get("tool_calls") or []
            expected_ids: list[str] = []
            for call in raw_calls:
                if isinstance(call, Mapping) and call.get("id") is not None:
                    expected_ids.append(str(call["id"]))
            # Gather consecutive tool turns following this assistant turn.
            tool_run: list[dict[str, Any]] = []
            while idx < total and str(messages[idx].get("role") or "").strip().lower() == "tool":
                tool_run.append(dict(messages[idx]))
                idx += 1
            if tool_run and expected_ids:
                by_id: dict[str, list[dict[str, Any]]] = {}
                unmatched: list[dict[str, Any]] = []
                for tmsg in tool_run:
                    tcid = tmsg.get("tool_call_id")
                    key = str(tcid) if tcid is not None else ""
                    if key and key in expected_ids:
                        by_id.setdefault(key, []).append(tmsg)
                    else:
                        unmatched.append(tmsg)
                reordered: list[dict[str, Any]] = []
                for eid in expected_ids:
                    bucket = by_id.pop(eid, None)
                    if bucket:
                        reordered.extend(bucket)
                for remaining in by_id.values():
                    reordered.extend(remaining)
                reordered.extend(unmatched)
                ordered.extend(reordered)
            else:
                ordered.extend(tool_run)

    # Collect media strictly in post-reordering order.
    media_items: list[dict[str, Any]] = []
    for msg_index, msg in enumerate(ordered):
        content = msg.get("content")
        if isinstance(content, (list, tuple)):
            for part in content:
                if not isinstance(part, Mapping):
                    continue
                mkind = _media_kind_of_part(part)
                if mkind is not None:
                    payload = _extract_media_payload(part, mkind)
                    payload["message_index"] = msg_index
                    if msg.get("tool_call_id") is not None:
                        payload.setdefault("tool_call_id", str(msg["tool_call_id"]))
                    media_items.append(payload)

    return ordered, media_items


def splice_stored_reasoning(
    messages: Sequence[Mapping[str, Any]],
    stored_reasoning: Mapping[int, str] | Sequence[str | None] | None,
    *,
    preserve_thinking: bool = True,
) -> list[dict[str, Any]]:
    """Re-attach server-stored reasoning onto assistant turns stripped by clients.

    Many coding clients strip ``<think>...</think>`` (and omit
    ``reasoning_content``) from assistant history on subsequent turns, which
    would invalidate the KV prefix cache when ``preserve_thinking=True``.
    ``stored_reasoning`` may be keyed either by 0-based message index or
    provided as a sequence aligned with assistant turns (0th assistant turn,
    1st assistant turn, ...).
    """

    out = [dict(m) for m in messages]
    if not preserve_thinking or not stored_reasoning:
        return out

    assistant_ordinal = 0
    for msg_idx, msg in enumerate(out):
        if str(msg.get("role") or "").strip().lower() != "assistant":
            continue
        existing = msg.get("reasoning_content") or msg.get("reasoning")
        if not existing:
            candidate: str | None = None
            if isinstance(stored_reasoning, Mapping):
                candidate = stored_reasoning.get(msg_idx)
                if candidate is None:
                    candidate = stored_reasoning.get(assistant_ordinal)  # type: ignore[arg-type]
            elif isinstance(stored_reasoning, Sequence) and not isinstance(stored_reasoning, (str, bytes)):
                if assistant_ordinal < len(stored_reasoning):
                    candidate = stored_reasoning[assistant_ordinal]
            if candidate:
                msg["reasoning_content"] = str(candidate)
        assistant_ordinal += 1
    return out


# ---------------------------------------------------------------------------
# Segment builder (clean-room Qwen4 wire format)
# ---------------------------------------------------------------------------


def _normalize_tool_spec(tool: Mapping[str, Any]) -> dict[str, Any]:
    if tool.get("type") == "function" and "function" in tool:
        return dict(tool)
    if "function" in tool:
        return {"type": "function", "function": tool["function"]}
    return {"type": "function", "function": dict(tool)}


def _format_tool_schema_lines(tools: Sequence[Mapping[str, Any]]) -> str:
    lines: list[str] = []
    for tool in tools:
        lines.append(json.dumps(_normalize_tool_spec(tool), ensure_ascii=False))
    return "\n".join(lines)


def _append_content_segments(
    segments: list[Qwen4Segment],
    content: Any,
    *,
    is_assistant: bool,
) -> None:
    if content is None:
        return
    if isinstance(content, str):
        if content:
            segments.append(Qwen4Segment("text", content, is_assistant=is_assistant))
        return
    if isinstance(content, (list, tuple)):
        for part in content:
            if isinstance(part, str):
                if part:
                    segments.append(Qwen4Segment("text", part, is_assistant=is_assistant))
                continue
            if not isinstance(part, Mapping):
                continue
            mkind = _media_kind_of_part(part)
            if mkind == "image":
                # Media placeholder tokens are NEVER masked as assistant tokens.
                segments.append(Qwen4Segment("media", VISION_START, is_assistant=False, media_kind="image"))
                segments.append(Qwen4Segment("media", IMAGE_PAD, is_assistant=False, media_kind="image"))
                segments.append(Qwen4Segment("media", VISION_END, is_assistant=False, media_kind="image"))
            elif mkind == "video":
                segments.append(Qwen4Segment("media", VISION_START, is_assistant=False, media_kind="video"))
                segments.append(Qwen4Segment("media", VIDEO_PAD, is_assistant=False, media_kind="video"))
                segments.append(Qwen4Segment("media", VISION_END, is_assistant=False, media_kind="video"))
            elif mkind == "audio":
                segments.append(Qwen4Segment("media", AUDIO_START, is_assistant=False, media_kind="audio"))
                segments.append(Qwen4Segment("media", AUDIO_PAD, is_assistant=False, media_kind="audio"))
                segments.append(Qwen4Segment("media", AUDIO_END, is_assistant=False, media_kind="audio"))
            elif "text" in part and part["text"] is not None:
                text = str(part["text"])
                if text:
                    segments.append(Qwen4Segment("text", text, is_assistant=is_assistant))
        return
    text = str(content)
    if text:
        segments.append(Qwen4Segment("text", text, is_assistant=is_assistant))


def _extract_assistant_reasoning_and_content(msg: Mapping[str, Any]) -> tuple[str, Any]:
    explicit = msg.get("reasoning_content")
    if explicit is None:
        explicit = msg.get("reasoning")
    content = msg.get("content")
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip(), content
    if isinstance(content, str) and (THINK_OPEN in content or THINK_CLOSE in content):
        parts = split_qwen4_reasoning_text(content, thinking_enabled=True)
        return parts.reasoning, parts.content
    return "", content


def _build_qwen4_segments(
    ordered_messages: Sequence[Mapping[str, Any]],
    *,
    resolved_effort: ResolvedQwen4Effort,
    tools: Sequence[Mapping[str, Any]] | None = None,
    preserve_thinking: bool = True,
    add_generation_prompt: bool = True,
    continue_final_message: bool | None = None,
) -> list[Qwen4Segment]:
    segments: list[Qwen4Segment] = []

    # 1. System preamble turn: reasoning effort directive + optional tool definitions.
    # Emit each tool schema line and the newline right after TOOL_CALL_OPEN as
    # dedicated segments (matching official encoding_qwen4.py) so BPE cannot merge
    # `\n{`, `}\n{`, `}\n<`, or `\n<` across protocol boundaries and Turn N+1
    # prefix-cache token IDs stay byte-identical with Turn N generation.
    segments.append(Qwen4Segment("control", IM_START))
    segments.append(Qwen4Segment("text", "system\n"))
    segments.append(Qwen4Segment("text", resolved_effort.system_directive))
    if tools:
        segments.append(Qwen4Segment("text", "\n\n"))
        segments.append(
            Qwen4Segment(
                "text",
                "# Tools\n\n"
                "You may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n"
                "<tools>\n",
            )
        )
        for tool in tools:
            segments.append(
                Qwen4Segment(
                    "text",
                    json.dumps(_normalize_tool_spec(tool), ensure_ascii=False),
                )
            )
            segments.append(Qwen4Segment("text", "\n"))
        segments.append(
            Qwen4Segment(
                "text",
                "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
            )
        )
        segments.append(Qwen4Segment("control", TOOL_CALL_OPEN))
        segments.append(Qwen4Segment("text", "\n"))
        segments.append(
            Qwen4Segment(
                "text",
                "<function={function-name}>\n"
                "<parameter={parameter-name}>\n"
                "{parameter-value}\n"
                "</parameter>\n"
                "</function>\n",
            )
        )
        segments.append(Qwen4Segment("control", TOOL_CALL_CLOSE))
    segments.append(Qwen4Segment("control", IM_END))
    segments.append(Qwen4Segment("text", "\n"))

    # Find last real user turn index (for preserve_thinking=False).
    last_user_idx = -1
    for idx, msg in enumerate(ordered_messages):
        if str(msg.get("role") or "").strip().lower() == "user":
            last_user_idx = idx

    # Decide whether the final assistant message is being continued.
    if continue_final_message is None:
        continue_final = (
            not add_generation_prompt
            and bool(ordered_messages)
            and str(ordered_messages[-1].get("role") or "").strip().lower() == "assistant"
        )
    else:
        continue_final = bool(continue_final_message)

    # 2. Conversation turns (user/system/developer/assistant/tool).
    last_idx = len(ordered_messages) - 1
    for idx, msg in enumerate(ordered_messages):
        role = str(msg.get("role") or "").strip().lower()
        is_last = idx == last_idx

        if role in {"system", "developer"}:
            segments.append(Qwen4Segment("control", IM_START))
            segments.append(Qwen4Segment("text", "system\n"))
            _append_content_segments(segments, msg.get("content"), is_assistant=False)
            segments.append(Qwen4Segment("control", IM_END))
            segments.append(Qwen4Segment("text", "\n"))
            continue

        if role == "user":
            segments.append(Qwen4Segment("control", IM_START))
            segments.append(Qwen4Segment("text", "user\n"))
            _append_content_segments(segments, msg.get("content"), is_assistant=False)
            segments.append(Qwen4Segment("control", IM_END))
            segments.append(Qwen4Segment("text", "\n"))
            continue

        if role == "tool":
            segments.append(Qwen4Segment("control", IM_START))
            segments.append(Qwen4Segment("text", "tool\n"))
            _append_content_segments(segments, msg.get("content"), is_assistant=False)
            segments.append(Qwen4Segment("text", "\n"))
            segments.append(Qwen4Segment("control", IM_END))
            segments.append(Qwen4Segment("text", "\n"))
            continue

        if role == "assistant":
            segments.append(Qwen4Segment("control", IM_START))
            segments.append(Qwen4Segment("text", "assistant\n"))
            reasoning, content = _extract_assistant_reasoning_and_content(msg)
            keep_reasoning = preserve_thinking or (idx > last_user_idx)
            reasoning_text = reasoning.strip() if (reasoning and keep_reasoning) else ""
            if isinstance(content, str):
                content = content.strip()
            segments.append(Qwen4Segment("control", THINK_OPEN, is_assistant=False))
            if reasoning_text:
                segments.append(Qwen4Segment("text", reasoning_text, is_assistant=True))
            think_close_trainable = not (resolved_effort.effort == "off" and not reasoning_text)
            segments.append(
                Qwen4Segment("control", THINK_CLOSE, is_assistant=think_close_trainable)
            )
            _append_content_segments(segments, content, is_assistant=True)

            tool_calls = msg.get("tool_calls") or []
            if tool_calls:
                for raw_call in tool_calls:
                    if not isinstance(raw_call, Mapping):
                        continue
                    call = _normalize_tool_call(raw_call)
                    segments.append(Qwen4Segment("control", TOOL_CALL_OPEN, is_assistant=True))
                    segments.append(Qwen4Segment("text", "\n", is_assistant=True))
                    body_parts = [f"<function={call['name']}>\n"]
                    for param_name, param_value in call["arguments"].items():
                        rendered_value = (
                            param_value
                            if isinstance(param_value, str)
                            else json.dumps(param_value, ensure_ascii=False)
                        )
                        body_parts.append(
                            f"<parameter={param_name}>\n{rendered_value}\n</parameter>\n"
                        )
                    body_parts.append("</function>\n")
                    segments.append(
                        Qwen4Segment("text", "".join(body_parts), is_assistant=True)
                    )
                    segments.append(Qwen4Segment("control", TOOL_CALL_CLOSE, is_assistant=True))

            if not (is_last and continue_final):
                segments.append(Qwen4Segment("control", IM_END, is_assistant=True))
                segments.append(Qwen4Segment("text", "\n"))
            continue

        # Fallback for any custom role: treat content as untrusted text.
        segments.append(Qwen4Segment("control", IM_START))
        segments.append(Qwen4Segment("text", f"{role}\n"))
        _append_content_segments(segments, msg.get("content"), is_assistant=False)
        segments.append(Qwen4Segment("control", IM_END))
        segments.append(Qwen4Segment("text", "\n"))

    # 3. Generation prompt.
    if add_generation_prompt and not continue_final:
        segments.append(Qwen4Segment("control", IM_START))
        segments.append(Qwen4Segment("text", "assistant\n"))
        segments.append(Qwen4Segment("control", THINK_OPEN))
        if resolved_effort.effort == "off":
            segments.append(Qwen4Segment("control", THINK_CLOSE))

    return segments


# ---------------------------------------------------------------------------
# Anti-injection segment tokenization
# ---------------------------------------------------------------------------


def _resolve_control_token_id(tokenizer: Any, token: str) -> int:
    """Resolve an exact control/special token ID without splitting it."""

    backend = _fast_tokenizer_backend(tokenizer)
    if backend is not None:
        tid = backend.token_to_id(token)
        if isinstance(tid, int) and tid >= 0:
            return tid

    for target in (tokenizer, getattr(tokenizer, "_tokenizer", None)):
        if target is None:
            continue
        convert = getattr(target, "convert_tokens_to_ids", None)
        if callable(convert):
            tid = convert(token)
            unk = getattr(target, "unk_token_id", None)
            if isinstance(tid, int) and tid >= 0 and (unk is None or tid != unk or token == getattr(target, "unk_token", None)):
                return tid
        get_added = getattr(target, "get_added_vocab", None)
        if callable(get_added):
            added = get_added()
            if isinstance(added, Mapping) and token in added:
                return int(added[token])
        vocab = getattr(target, "vocab", None)
        if isinstance(vocab, Mapping) and token in vocab:
            return int(vocab[token])

    raise ValueError(f"Tokenizer has no registered control token ID for {token!r}.")


def prepare_encoder(tokenizer: Any) -> None:
    """Build the clone below ahead of the first prompt, which otherwise waits 0.7 s for it."""

    backend = _fast_tokenizer_backend(tokenizer)
    if backend is not None:
        _plain_fast_backend(backend)


def _control_token_id_set(tokenizer: Any) -> set[int]:
    ids: set[int] = set()
    for tok in QWEN4_CONTROL_TOKENS:
        try:
            ids.add(_resolve_control_token_id(tokenizer, tok))
        except ValueError:
            continue
    return ids


# The words Qwen's tokenizers cut a text into before BPE. Whatever matches a
# newline ends with the last one of its run, and nothing looks back, so a text
# may be cut after a newline that a visible character follows: both parts have
# the ids they have in the whole.
_QWEN_WORDS = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"
    r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _splits_at_line_ends(tokenizer_json: Mapping[str, Any]) -> bool:
    """Whether this tokenizer cuts a text by ``_QWEN_WORDS`` first."""

    steps = (tokenizer_json.get("pre_tokenizer") or {}).get("pretokenizers") or ()
    return tokenizer_json.get("normalizer") is None and [
        (step.get("pattern") or {}).get("Regex") for step in steps
    ] == [_QWEN_WORDS, None]


def _plain_fast_backend(backend: Any) -> Callable[[str], list[int]] | None:
    """The encode of a cached clone of ``tokenizers.Tokenizer`` with zero added tokens.

    Stripping ``added_tokens`` and ``post_processor`` guarantees that literal
    control tokens in untrusted text (whether registered ``special=True`` or
    ``special=False``) are tokenized purely through the base BPE vocabulary.
    """

    key = id(backend)
    cached = _PLAIN_BACKEND_CACHE.get(key)
    if cached is not None and cached[0] is backend:
        _PLAIN_BACKEND_CACHE.move_to_end(key)
        return cached[1]
    try:
        from tokenizers import Tokenizer

        state = json.loads(backend.to_str())
        if not isinstance(state, dict):
            return None
        state["added_tokens"] = []
        state["post_processor"] = None
        clone = Tokenizer.from_str(json.dumps(state))
        plain = remembering(
            lambda text: clone.encode(text, add_special_tokens=False).ids,
            in_line_runs=_splits_at_line_ends(state),
        )
        _PLAIN_BACKEND_CACHE[key] = (backend, plain, {})
        _PLAIN_BACKEND_CACHE.move_to_end(key)
        while len(_PLAIN_BACKEND_CACHE) > _PLAIN_BACKEND_CACHE_MAX:
            _PLAIN_BACKEND_CACHE.popitem(last=False)
        return plain
    except Exception:  # noqa: BLE001
        return None


def _encode_ordinary_piece(
    tokenizer: Any, text: str, plain_backend: Callable[[str], list[int]] | None
) -> list[int]:
    if not text:
        return []
    if plain_backend is not None:
        return plain_backend(text)

    for target in (tokenizer, getattr(tokenizer, "_tokenizer", None)):
        if target is None:
            continue
        encode_ord = getattr(target, "encode_ordinary", None)
        if callable(encode_ord):
            return [int(i) for i in encode_ord(text)]

    for target in (tokenizer, getattr(tokenizer, "_tokenizer", None)):
        if target is None:
            continue
        encode_fn = getattr(target, "encode", None)
        if not callable(encode_fn):
            continue
        try:
            res = encode_fn(text, add_special_tokens=False, split_special_tokens=True)
        except TypeError:
            try:
                res = encode_fn(text, add_special_tokens=False)
            except TypeError:
                res = encode_fn(text)
        if hasattr(res, "ids"):
            return [int(i) for i in res.ids]
        return [int(i) for i in res]

    raise TypeError(f"Unsupported tokenizer object: {type(tokenizer).__name__}")


def _encode_text_anti_injection(
    tokenizer: Any,
    text: str,
    *,
    plain_backend: Callable[[str], list[int]] | None,
    forbidden_control_ids: set[int],
) -> list[int]:
    """Encode untrusted text while guaranteeing zero control-token IDs appear."""

    if not text:
        return []
    if plain_backend is not None:
        ids = _encode_ordinary_piece(tokenizer, text, plain_backend)
        if forbidden_control_ids.isdisjoint(ids):
            return ids

    # Break around any literal control-token substring and split that literal
    # across a character boundary (e.g. "<" + "|im_end|>") so even mock or
    # non-fast tokenizers cannot collapse a literal control marker into its ID.
    parts = _CONTROL_TOKEN_SPLIT_RE.split(text)
    if len(parts) == 1:
        ids = _encode_ordinary_piece(tokenizer, text, plain_backend)
        if forbidden_control_ids and any(tid in forbidden_control_ids for tid in ids) and len(text) > 1:
            mid = len(text) // 2
            return _encode_ordinary_piece(tokenizer, text[:mid], plain_backend) + _encode_ordinary_piece(
                tokenizer, text[mid:], plain_backend
            )
        return ids

    out: list[int] = []
    for part in parts:
        if not part:
            continue
        if part in QWEN4_CONTROL_TOKENS and len(part) > 1:
            # Split the literal control token string across non-control halves.
            out.extend(_encode_ordinary_piece(tokenizer, part[:1], plain_backend))
            out.extend(_encode_ordinary_piece(tokenizer, part[1:], plain_backend))
        else:
            out.extend(_encode_ordinary_piece(tokenizer, part, plain_backend))
    return out


def _encode_segments(
    tokenizer: Any, segments: Sequence[Qwen4Segment]
) -> tuple[list[int], list[int], dict[str, int]]:
    """The ids of the segments, where each segment's ids start, and what was copied."""

    backend = _fast_tokenizer_backend(tokenizer)
    plain_backend = _plain_fast_backend(backend) if backend is not None else None
    forbidden = frozenset(_control_token_id_set(tokenizer))

    def encode(text: str) -> list[int]:
        return _encode_text_anti_injection(
            tokenizer,
            text,
            plain_backend=plain_backend,
            forbidden_control_ids=forbidden,
        )

    if plain_backend is None:
        # A tokenizer nothing vouches for: it may change, so nothing is kept.
        memo = PieceMemo(encode)
    else:
        memos = _PLAIN_BACKEND_CACHE[id(backend)][2]
        memo = memos.get(forbidden)
        if memo is None:
            memo = memos.setdefault(forbidden, PieceMemo(encode))
    control: dict[str, int] = {}
    pieces: list[int | str] = []
    for seg in segments:
        if seg.kind == "text":
            pieces.append(seg.text)
            continue
        tid = control.get(seg.text)
        if tid is None:
            tid = control[seg.text] = _resolve_control_token_id(tokenizer, seg.text)
        pieces.append(tid)
    return memo.encode(pieces)


# ---------------------------------------------------------------------------
# Public encoder entry point
# ---------------------------------------------------------------------------


def encode_qwen4_chat(
    messages: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    reasoning_effort: Any = None,
    enable_thinking: bool | None = None,
    preserve_thinking: bool = True,
    add_generation_prompt: bool = True,
    continue_final_message: bool | None = None,
    stored_reasoning: Mapping[int, str] | Sequence[str | None] | None = None,
    family: str = "qwen4",
    strict_effort: bool = False,
    log: Callable[[str], None] | None = None,
) -> Qwen4EncodedPrompt:
    """Encode a chat conversation directly to Qwen4 token IDs (segment-wise).

    Returns a ``Qwen4EncodedPrompt`` with exact token IDs, ``assistant_mask``
    (with media placeholder tokens masked to ``0``), post-reordering
    ``media_items``, resolved effort receipt, and effort-aware prefix anchor key.
    """

    resolved_effort = resolve_qwen4_reasoning_effort(
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
        default=QWEN4_DEFAULT_EFFORT,
        strict=strict_effort,
        log=log,
    )

    spliced_messages = splice_stored_reasoning(
        messages,
        stored_reasoning,
        preserve_thinking=preserve_thinking,
    )
    ordered_messages, media_items = order_messages_before_media(spliced_messages)
    segments = _build_qwen4_segments(
        ordered_messages,
        resolved_effort=resolved_effort,
        tools=tools,
        preserve_thinking=preserve_thinking,
        add_generation_prompt=add_generation_prompt,
        continue_final_message=continue_final_message,
    )

    token_ids, segment_starts, reuse = _encode_segments(tokenizer, segments)

    # Build deterministic effort-aware prefix-anchor key over the system preamble.
    tool_digest = hashlib.sha256(
        json.dumps([dict(t) for t in (tools or ())], sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:12]
    prefix_anchor_key = effort_aware_prefix_anchor_key(
        f"qwen4-preamble:tools={tool_digest}",
        family=family,
        effort=resolved_effort.effort,
    )

    return Qwen4EncodedPrompt(
        token_ids=token_ids,
        segments=tuple(segments),
        segment_starts=tuple(segment_starts),
        media_items=tuple(media_items),
        ordered_messages=tuple(ordered_messages),
        effort=resolved_effort.effort,
        enable_thinking=resolved_effort.enable_thinking,
        effort_mapped_from=resolved_effort.mapped_from,
        effort_note=resolved_effort.note,
        prefix_anchor_key=prefix_anchor_key,
        template_kwargs=dict(resolved_effort.template_kwargs),
        reuse=reuse,
    )


__all__ = [
    "AUDIO_END",
    "AUDIO_PAD",
    "AUDIO_START",
    "IMAGE_PAD",
    "IM_END",
    "IM_START",
    "QWEN4_CONTROL_TOKENS",
    "Qwen4EncodedPrompt",
    "Qwen4Segment",
    "THINK_CLOSE",
    "THINK_OPEN",
    "TOOL_CALL_CLOSE",
    "TOOL_CALL_OPEN",
    "VIDEO_PAD",
    "VISION_END",
    "VISION_START",
    "assert_ignore_merges_preserved",
    "encode_qwen4_chat",
    "order_messages_before_media",
    "resolve_tokenizer_json_path",
    "splice_stored_reasoning",
    "tokenizer_json_declares_ignore_merges",
]
