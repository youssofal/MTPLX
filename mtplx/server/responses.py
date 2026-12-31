"""Stateless OpenAI Responses API translation for the MTPLX chat runtime.

This module deliberately knows nothing about ``openai.py``'s request models or
inference implementation.  It converts Responses requests into protocol-neutral
chat data and translates chat payloads/SSE back to Responses objects.  The
server injects those data into its existing chat-completions path.

Supported tools are client-executed top-level function/custom tools and
function tools grouped in a namespace.  Hosted tools (including web search and
tool search) are rejected because MTPLX cannot execute them.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import inspect
import json
import logging
import re
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Iterator, Mapping, Sequence
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict

from .request_policy import SAMPLER_FIELDS


class ResponsesRequest(BaseModel):
    """The deliberately bounded Responses request surface supported by MTPLX."""

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    input: Any = None
    instructions: str | None = None
    max_output_tokens: int | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    seed: int | None = None
    stop: Any = None
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    parallel_tool_calls: bool | None = None
    metadata: dict[str, Any] | None = None
    user: str | None = None
    include: list[str] | None = None
    stream_options: dict[str, Any] | None = None
    prompt_cache_key: str | None = None
    client_metadata: dict[str, Any] | None = None
    service_tier: str | None = None
    reasoning: dict[str, Any] | None = None
    text: dict[str, Any] | None = None
    store: bool | None = None
    background: bool | None = None
    previous_response_id: str | None = None


class ResponsesProtocolError(ValueError):
    """A caller-visible incompatibility with the supported local subset."""


@dataclass(frozen=True)
class NamespaceFunction:
    """Original Responses identity for a flattened chat function name."""

    namespace: str
    name: str


@dataclass
class ToolConversion:
    chat_tools: list[dict[str, Any]] | None
    top_level_tool_names: set[str] = field(default_factory=set)
    custom_tool_names: set[str] = field(default_factory=set)
    namespace_functions: dict[str, NamespaceFunction] = field(default_factory=dict)
    namespace_flat_names: dict[tuple[str, str], str] = field(default_factory=dict)
    hosted_tool_types: list[str] = field(default_factory=list)


@dataclass
class ResponsesConversion:
    """Protocol-neutral chat request plus the reversible output contract."""

    chat: dict[str, Any]
    response_fields: dict[str, Any]
    custom_tool_names: set[str]
    namespace_functions: dict[str, NamespaceFunction]
    inlined_tool_names: frozenset[str] = field(default_factory=frozenset)


def unsupported(message: str) -> ResponsesProtocolError:
    return ResponsesProtocolError(message)


def _text(value: Any, *, field_name: str) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if not isinstance(value, list):
        raise unsupported(f"{field_name} must be text or a list of text parts")
    chunks: list[str] = []
    for index, part in enumerate(value):
        if not isinstance(part, Mapping):
            raise unsupported(f"{field_name}[{index}] must be a text part")
        part_type = str(part.get("type") or "").strip().lower()
        if part_type not in {"input_text", "output_text", "text"}:
            raise unsupported(
                f"{field_name}[{index}].type={part_type or '<missing>'!r} is not "
                "supported; only text content is supported"
            )
        text = part.get("text")
        if not isinstance(text, str):
            raise unsupported(f"{field_name}[{index}].text must be a string")
        chunks.append(text)
    return "".join(chunks)


def _content_to_chat(value: Any, *, field_name: str) -> str | list[dict[str, Any]]:
    """Preserve text-only bytes; translate structured images for the vision path.

    Fetching/decoding remains in the existing chat runtime, with its existing
    limits and policy. File IDs cannot be resolved by this stateless bridge.
    """
    if not isinstance(value, list):
        return _text(value, field_name=field_name)
    parts: list[dict[str, Any]] = []
    text_run: list[str] = []
    saw_image = False

    def flush_text() -> None:
        if text_run:
            parts.append({"type": "text", "text": "".join(text_run)})
            text_run.clear()

    for index, part in enumerate(value):
        name = f"{field_name}[{index}]"
        if not isinstance(part, Mapping):
            raise unsupported(f"{name} must be a text or input_image part")
        part_type = str(part.get("type") or "").strip().lower()
        if part_type != "input_image":
            # Use the original strict text parser, including its errors.
            text_run.append(_text([part], field_name=name))
            continue
        unknown = set(part) - {"type", "image_url", "detail", "file_id"}
        if unknown:
            raise unsupported(f"{name} input_image has unsupported key(s): "
                              + ", ".join(sorted(unknown)))
        if part.get("file_id") is not None:
            raise unsupported(f"{name}.file_id is not supported; use image_url")
        url = part.get("image_url")
        if not isinstance(url, str) or not url or any(c.isspace() for c in url):
            raise unsupported(f"{name}.image_url must be a non-empty URL string without whitespace")
        if url.startswith("data:"):
            header, separator, payload = url.partition(",")
            if (not separator or not re.fullmatch(r"data:image/[A-Za-z0-9.+-]+;base64", header)
                    or not payload):
                raise unsupported(f"{name}.image_url must be a base64 image data URL")
            try:
                base64.b64decode(payload, validate=True)
            except (ValueError, binascii.Error):
                raise unsupported(f"{name}.image_url has invalid base64 image data") from None
        else:
            try:
                parsed = urlsplit(url)
                valid = url.startswith(("http://", "https://")) and bool(parsed.hostname)
                _ = parsed.port  # Validate numeric port/range even when unused.
                valid = valid and parsed.username is None and parsed.password is None
            except ValueError:
                valid = False
            if not valid:
                raise unsupported(f"{name}.image_url must be an http(s) URL or base64 image data URL")
        detail = part.get("detail")
        if detail is not None and (
            not isinstance(detail, str) or detail not in {"auto", "low", "high", "original"}
        ):
            raise unsupported(f"{name}.detail must be auto, low, high, or original")
        image_url: dict[str, Any] = {"url": url}
        if detail is not None:
            image_url["detail"] = detail
        flush_text()
        parts.append({"type": "image_url", "image_url": image_url})
        saw_image = True
    if not saw_image:
        return "".join(text_run)
    flush_text()
    return parts


def _arguments(value: Any, *, field_name: str) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    raise unsupported(f"{field_name} must be a JSON string or object")


def _function_chat_tool(
    tool: Mapping[str, Any],
    *,
    field_name: str,
    chat_name: str | None = None,
) -> dict[str, Any]:
    unknown = sorted(
        set(tool)
        - {
            "type",
            "name",
            "description",
            "parameters",
            "strict",
            "defer_loading",
        }
    )
    if unknown:
        raise unsupported(
            f"{field_name} function tool has unsupported key(s): " + ", ".join(unknown)
        )
    if tool.get("defer_loading"):
        raise unsupported(
            f"{field_name}.defer_loading=true requires hosted tool_search"
        )
    name = str(tool.get("name") or "").strip()
    if not name:
        raise unsupported(f"{field_name}.name is required")
    parameters = tool.get("parameters", {"type": "object", "properties": {}})
    if not isinstance(parameters, Mapping):
        raise unsupported(f"{field_name}.parameters must be an object")
    function: dict[str, Any] = {
        "name": chat_name or name,
        "parameters": dict(parameters),
    }
    if isinstance(tool.get("description"), str):
        function["description"] = tool["description"]
    if "strict" in tool:
        if not isinstance(tool["strict"], bool):
            raise unsupported(f"{field_name}.strict must be boolean")
        function["strict"] = tool["strict"]
    return {"type": "function", "function": function}


def _normalize_custom_tool_format(custom_format: Any, *, field_name: str) -> str:
    """Validate and normalize a Responses API custom tool ``format`` object.

    Real clients (such as Codex Desktop's namespaced ``apply_patch`` tool) send
    ``format: {"type": "grammar", "syntax": "lark", "definition": "..."}`` on
    every turn.  Local chat tool decoding cannot enforce an arbitrary grammar
    at decode time, so we accept ``text``, ``grammar``, ``json_schema``, and
    ``json_object`` cleanly as advisory guidance instead of failing the turn
    with HTTP 400.
    """

    if custom_format is None:
        return ""
    if not isinstance(custom_format, Mapping):
        raise unsupported(f"{field_name}.format must be an object")
    format_type = str(custom_format.get("type") or "").strip().lower()
    if format_type == "text":
        return ""
    if format_type == "grammar":
        syntax = custom_format.get("syntax")
        if syntax is not None and (not isinstance(syntax, str) or not syntax.strip()):
            raise unsupported(f"{field_name}.format.syntax must be a non-empty string")
        definition = custom_format.get("definition")
        if definition is not None and not isinstance(definition, str):
            raise unsupported(f"{field_name}.format.definition must be a string")
        syntax_label = syntax.strip() if isinstance(syntax, str) and syntax.strip() else ""
        logging.getLogger("mtplx.server").debug(
            "Responses API: normalized %s grammar format (syntax=%s) to advisory freeform input",
            field_name,
            syntax_label or "unspecified",
        )
        if syntax_label:
            return (
                "Return the custom tool's freeform input in the input string "
                f"(matching the tool's {syntax_label} format)."
            )
        return "Return the custom tool's freeform input in the input string."
    if format_type == "json_schema":
        schema = custom_format.get("schema")
        if schema is None and isinstance(custom_format.get("json_schema"), Mapping):
            schema = custom_format["json_schema"].get("schema")
        if not isinstance(schema, Mapping):
            raise unsupported(f"{field_name}.format json_schema requires schema")
        schema_json = json.dumps(
            dict(schema), separators=(",", ":"), ensure_ascii=False, sort_keys=True
        )
        return (
            "Return the custom tool's JSON input string in the input field "
            f"matching this schema: {schema_json}"
        )
    if format_type == "json_object":
        return "Return the custom tool's JSON object input as a string in the input field."
    raise unsupported(
        f"{field_name}.format.type={format_type or '<missing>'!r} is not supported"
    )


def _custom_chat_tool(
    tool: Mapping[str, Any], *, field_name: str, chat_name: str | None = None
) -> dict[str, Any]:
    unknown = sorted(
        set(tool) - {"type", "name", "description", "format", "defer_loading"}
    )
    if unknown:
        raise unsupported(
            f"{field_name} custom tool has unsupported key(s): " + ", ".join(unknown)
        )
    if tool.get("defer_loading"):
        raise unsupported(
            f"{field_name}.defer_loading=true requires hosted tool_search"
        )
    name = str(tool.get("name") or "").strip()
    if not name:
        raise unsupported(f"{field_name}.name is required")
    format_instruction = (
        _normalize_custom_tool_format(tool.get("format"), field_name=field_name)
        or "Return the custom tool's freeform input in the input string."
    )
    description = str(tool.get("description") or "").strip()
    return {
        "type": "function",
        "function": {
            "name": chat_name or name,
            "description": (description + "\n\n" if description else "")
            + format_instruction,
            "parameters": {
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"],
                "additionalProperties": False,
            },
        },
    }


_NAME_PART_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _name_part(value: str) -> str:
    return _NAME_PART_RE.sub("_", value).strip("_") or "tool"


def _namespace_chat_name(namespace: str, name: str, used: set[str]) -> str:
    digest = hashlib.sha256(f"{namespace}\0{name}".encode()).hexdigest()[:12]
    base = f"ns_{_name_part(namespace)[:18]}_{_name_part(name)[:18]}_{digest}"
    candidate = base
    suffix = 2
    while candidate in used:
        candidate = f"{base[:60]}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _convert_tools_with_ranges(
    tools: list[dict[str, Any]] | None,
) -> tuple[ToolConversion, list[tuple[int, int]]]:
    """Convert client tools and return per-input-tool slices into ``chat_tools``."""

    if tools is None:
        return ToolConversion(chat_tools=None), []
    converted: list[dict[str, Any]] = []
    ranges: list[tuple[int, int]] = []
    custom_names: set[str] = set()
    namespace_functions: dict[str, NamespaceFunction] = {}
    namespace_flat_names: dict[tuple[str, str], str] = {}
    hosted: list[str] = []
    declared_top_level: dict[str, tuple[int, str]] = {}
    for index, tool in enumerate(tools):
        if not isinstance(tool, Mapping):
            continue
        tool_type = str(tool.get("type") or "").strip().lower()
        if tool_type not in {"function", "custom", "namespace"}:
            continue
        name = str(tool.get("name") or "").strip()
        if not name:
            continue
        previous = declared_top_level.get(name)
        if previous is not None:
            previous_index, previous_type = previous
            raise unsupported(
                f"tools[{index}].name={name!r} duplicates "
                f"tools[{previous_index}].name ({tool_type} vs {previous_type}); "
                "top-level tool names must be unique across function, custom, "
                "and namespace tools"
            )
        declared_top_level[name] = (index, tool_type)
    used_names = set(declared_top_level)
    top_level_names = {
        name
        for name, (_index, tool_type) in declared_top_level.items()
        if tool_type in {"function", "custom"}
    }
    for index, tool in enumerate(tools):
        start = len(converted)
        field_name = f"tools[{index}]"
        if not isinstance(tool, Mapping):
            raise unsupported(f"{field_name} must be an object")
        tool_type = str(tool.get("type") or "").strip().lower()
        if tool_type == "function":
            converted.append(_function_chat_tool(tool, field_name=field_name))
            ranges.append((start, len(converted)))
            continue
        if tool_type == "custom":
            converted.append(_custom_chat_tool(tool, field_name=field_name))
            custom_names.add(str(tool.get("name") or "").strip())
            ranges.append((start, len(converted)))
            continue
        if tool_type == "namespace":
            unknown = sorted(
                set(tool) - {"type", "name", "description", "tools", "defer_loading"}
            )
            if unknown:
                raise unsupported(
                    f"{field_name} namespace has unsupported key(s): "
                    + ", ".join(unknown)
                )
            if tool.get("defer_loading"):
                raise unsupported(
                    f"{field_name}.defer_loading=true requires hosted tool_search"
                )
            namespace = str(tool.get("name") or "").strip()
            if not namespace:
                raise unsupported(f"{field_name}.name is required")
            if not isinstance(tool.get("description"), str):
                raise unsupported(
                    f"{field_name}.description is required for namespace tools"
                )
            nested_tools = tool.get("tools")
            if not isinstance(nested_tools, list) or not nested_tools:
                raise unsupported(f"{field_name}.tools must be a non-empty list")
            for nested_index, nested in enumerate(nested_tools):
                nested_field = f"{field_name}.tools[{nested_index}]"
                if not isinstance(nested, Mapping):
                    raise unsupported(f"{nested_field} must be an object")
                nested_type = str(nested.get("type") or "").strip().lower()
                if nested_type not in {"function", "custom"}:
                    raise unsupported(
                        f"{nested_field}.type={nested_type or '<missing>'!r} is not "
                        "supported; namespace entries must be client-executed "
                        "function or custom tools"
                    )
                nested_name = str(nested.get("name") or "").strip()
                if not nested_name:
                    raise unsupported(f"{nested_field}.name is required")
                pair = (namespace, nested_name)
                if pair in namespace_flat_names:
                    raise unsupported(
                        f"{field_name} repeats namespace function {namespace}.{nested_name}"
                    )
                flat_name = _namespace_chat_name(namespace, nested_name, used_names)
                if nested_type == "custom":
                    # A freeform tool in a namespace (the Codex desktop app's
                    # functions namespace has one): called back as a
                    # custom_tool_call carrying its namespace.
                    converted.append(
                        _custom_chat_tool(
                            nested, field_name=nested_field, chat_name=flat_name
                        )
                    )
                    custom_names.add(flat_name)
                else:
                    converted.append(
                        _function_chat_tool(
                            nested, field_name=nested_field, chat_name=flat_name
                        )
                    )
                identity = NamespaceFunction(namespace=namespace, name=nested_name)
                namespace_functions[flat_name] = identity
                namespace_flat_names[pair] = flat_name
            ranges.append((start, len(converted)))
            continue
        if not tool_type:
            raise unsupported(f"{field_name}.type is required")
        hosted.append(tool_type)
        ranges.append((start, len(converted)))
    return (
        ToolConversion(
            chat_tools=converted,
            top_level_tool_names=top_level_names,
            custom_tool_names=custom_names,
            namespace_functions=namespace_functions,
            namespace_flat_names=namespace_flat_names,
            hosted_tool_types=sorted(set(hosted)),
        ),
        ranges,
    )


def convert_tools(tools: list[dict[str, Any]] | None) -> ToolConversion:
    """Convert client tools without rejecting hosted entries yet.

    Keeping hosted-tool detection in the result makes the contract testable:
    all function and namespace definitions are validated/flattened before the
    caller rejects the hosted capability that MTPLX cannot execute.
    """

    conversion, _ranges = _convert_tools_with_ranges(tools)
    return conversion


def _extract_reasoning_item_text(item: Mapping[str, Any]) -> str:
    """Extract readable summary/content text from a ``type == "reasoning"`` item.

    Opaque ``encrypted_content`` payloads are ignored cleanly; readable text
    parts in ``content`` or ``summary`` (e.g. ``reasoning_text`` /
    ``summary_text``) are returned so replayed Codex turns never HTTP 400.
    """

    for field_name in ("content", "summary"):
        raw = item.get(field_name)
        if isinstance(raw, str):
            text = raw.strip()
            if text:
                return text
        elif isinstance(raw, list):
            parts: list[str] = []
            for part in raw:
                if isinstance(part, str):
                    if part.strip():
                        parts.append(part.strip())
                elif isinstance(part, Mapping):
                    text_val = part.get("text")
                    if isinstance(text_val, str) and text_val.strip():
                        parts.append(text_val.strip())
            if parts:
                return "\n".join(parts)
    return ""


def _inline_additional_tools_block(chat_tools: Sequence[Mapping[str, Any]]) -> str:
    """Format mid-thread ``additional_tools`` in-place as a tool-definition block.

    Matches MTPLX's inline ``<tools>`` JSON-lines encoding so adding tools mid-
    thread appends a developer/system turn in place without rewriting the
    leading ``<tools>`` prefix cache.
    """

    lines = [
        json.dumps(dict(tool), sort_keys=True, ensure_ascii=False)
        for tool in chat_tools
    ]
    return (
        "You now have access to the following functions:\n\n<tools>\n"
        + "\n".join(lines)
        + "\n</tools>"
    )


def _input_to_chat_messages(
    input_value: Any,
    *,
    namespace_flat_names: Mapping[tuple[str, str], str],
    inlined_tools_by_index: Mapping[int, list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    if isinstance(input_value, str):
        return [{"role": "user", "content": input_value}]
    if not isinstance(input_value, list) or not input_value:
        raise unsupported("input must be a non-empty text string or item list")

    messages: list[dict[str, Any]] = []
    seen_function_calls: set[str] = set()
    pending_reasoning: list[str] = []
    for index, item in enumerate(input_value):
        if not isinstance(item, Mapping):
            raise unsupported(f"input[{index}] must be an object")
        item_type = str(item.get("type") or "message").strip().lower()
        if item_type == "reasoning":
            extracted = _extract_reasoning_item_text(item)
            if extracted:
                pending_reasoning.append(extracted)
            continue
        if item_type == "additional_tools":
            pending_reasoning.clear()
            inlined = (
                inlined_tools_by_index.get(index)
                if inlined_tools_by_index is not None
                else None
            )
            if inlined:
                messages.append(
                    {
                        "role": "system",
                        "content": _inline_additional_tools_block(inlined),
                    }
                )
            continue
        if item_type in {"function_call", "custom_tool_call"}:
            call_id = str(item.get("call_id") or "").strip()
            name = str(item.get("name") or "").strip()
            if not call_id or not name:
                raise unsupported(
                    f"input[{index}] {item_type} requires call_id and name"
                )
            namespace = str(item.get("namespace") or "").strip()
            chat_name = name
            if namespace:
                # A tool in the history need not be declared any more: Codex
                # compacts with no tools at all, and a tool server can be gone.
                # The call keeps the name it had while it was declared, so the
                # prompt still begins as the chat in memory does (#824).
                chat_name = namespace_flat_names.get(
                    (namespace, name)
                ) or _namespace_chat_name(namespace, name, set())
            arguments = (
                json.dumps(
                    {
                        "input": _text(
                            item.get("input"), field_name=f"input[{index}].input"
                        )
                    },
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
                if item_type == "custom_tool_call"
                else _arguments(
                    item.get("arguments", ""),
                    field_name=f"input[{index}].arguments",
                )
            )
            tool_call = {
                "id": call_id,
                "type": "function",
                "function": {"name": chat_name, "arguments": arguments},
            }
            while (
                len(messages) > 1
                and messages[-1]["role"] == messages[-2]["role"] == "assistant"
                and not messages[-1].get("tool_calls")
            ):
                # Codex sends an answer's items in the order they closed: the
                # sentence in front of a call, the one behind it, then the call.
                behind = messages.pop()
                messages[-1]["content"] += behind["content"]
                if behind.get("reasoning_content"):
                    messages[-1].setdefault("reasoning_content", behind["reasoning_content"])
            if messages and messages[-1]["role"] == "assistant":
                # One response is one assistant turn: a message item (Codex's
                # preamble, or the text MTPLX itself returned with its tool
                # calls) followed by its calls is that turn's content and
                # calls, as output_from_chat wrote them. Rendered as two
                # assistant turns, every tool call in the history reads as
                # "announce, end the turn", and the model copies it: Codex
                # agents stopped after 10 to 25 tool calls (#603).
                if pending_reasoning and not messages[-1].get("reasoning_content"):
                    messages[-1]["reasoning_content"] = "\n\n".join(pending_reasoning)
                pending_reasoning.clear()
                messages[-1].setdefault("tool_calls", []).append(tool_call)
            else:
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [tool_call],
                }
                if pending_reasoning:
                    assistant_msg["reasoning_content"] = "\n\n".join(pending_reasoning)
                    pending_reasoning.clear()
                messages.append(assistant_msg)
            seen_function_calls.add(call_id)
            continue
        if item_type in {"function_call_output", "custom_tool_call_output"}:
            pending_reasoning.clear()
            call_id = str(item.get("call_id") or "").strip()
            if not call_id:
                raise unsupported(f"input[{index}] {item_type} requires call_id")
            if call_id not in seen_function_calls:
                raise unsupported(
                    "function_call_output continuation requires the matching "
                    "function_call earlier in this request; previous responses "
                    "are not stored"
                )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": _content_to_chat(
                        item.get("output"), field_name=f"input[{index}].output"
                    ),
                }
            )
            continue
        if item_type != "message":
            raise unsupported(f"input[{index}].type={item_type!r} is not supported")
        role = str(item.get("role") or "user").strip().lower()
        if role == "developer":
            role = "system"
        if role not in {"system", "user", "assistant"}:
            raise unsupported(f"input[{index}].role={role!r} is not supported")
        msg: dict[str, Any] = {
            "role": role,
            "content": (_content_to_chat if role == "user" else _text)(
                item.get("content"), field_name=f"input[{index}].content"
            ),
        }
        if role == "assistant" and messages and messages[-1].get("tool_calls"):
            # A sentence behind a call, with no result in between: still the same answer.
            messages[-1]["content"] += msg["content"]
            pending_reasoning.clear()
            continue
        if role == "assistant" and pending_reasoning:
            msg["reasoning_content"] = "\n\n".join(pending_reasoning)
        pending_reasoning.clear()
        messages.append(msg)
    if not messages:
        raise unsupported("input must contain at least one supported item")
    return messages


def _additional_tool_groups(input_value: Any) -> list[tuple[int, list[dict[str, Any]]]]:
    """Return ``[(input_index, [tool_dicts...]), ...]`` for each ``additional_tools`` item."""

    if not isinstance(input_value, list):
        return []
    groups: list[tuple[int, list[dict[str, Any]]]] = []
    for index, item in enumerate(input_value):
        if not isinstance(item, Mapping):
            continue
        if str(item.get("type") or "").strip().lower() != "additional_tools":
            continue
        role = str(item.get("role") or "developer").strip().lower()
        if role not in {"developer", "system"}:
            raise unsupported(
                f"input[{index}] additional_tools must have the developer role"
            )
        declared = item.get("tools")
        if not isinstance(declared, list) or not all(
            isinstance(tool, Mapping) for tool in declared
        ):
            raise unsupported(f"input[{index}].tools must be a list of tool objects")
        groups.append((index, [dict(tool) for tool in declared]))
    return groups


def _additional_tools(input_value: Any) -> list[dict[str, Any]]:
    """Tools an ``additional_tools`` input item adds during a thread.

    A client that keeps its prompt prefix stable adds tools with a developer
    item instead of changing ``tools`` and replays that item in its place on
    every later request (the Codex desktop app does). These are inlined in
    place as a developer/system ``<tools>`` block so the leading ``<tools>``
    prefix cache stays untouched while parser ``tool_specs`` still recognizes
    every added tool.
    """

    tools: list[dict[str, Any]] = []
    for _index, declared in _additional_tool_groups(input_value):
        tools.extend(declared)
    return tools


def _tool_choice_to_chat(tool_choice: Any, tools: ToolConversion) -> Any:
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        if tool_choice not in {"auto", "none", "required"}:
            raise unsupported(
                "tool_choice must be auto, none, required, or a function selector"
            )
        return tool_choice
    if not isinstance(tool_choice, Mapping):
        raise unsupported("tool_choice must be a string or function selector")
    unknown = sorted(set(tool_choice) - {"type", "name"})
    if unknown:
        if "namespace" in unknown:
            raise unsupported(
                "tool_choice cannot qualify a namespace function: the current "
                "Responses function-selector schema has only type and name; use "
                "auto or required for namespace tools"
            )
        raise unsupported(
            "tool_choice function selector has unsupported key(s): "
            + ", ".join(unknown)
        )
    choice_type = str(tool_choice.get("type") or "").strip().lower()
    if choice_type not in {"function", "custom"}:
        raise unsupported(
            f"tool_choice.type={choice_type or '<missing>'!r} is not supported"
        )
    name = str(tool_choice.get("name") or "").strip()
    if not name:
        raise unsupported("tool_choice function selector requires name")
    nested_matches = {
        identity.namespace
        for identity in tools.namespace_functions.values()
        if identity.name == name
    }
    if name not in tools.top_level_tool_names and nested_matches:
        raise unsupported(
            "tool_choice cannot explicitly select namespace function "
            f"{name!r}: the current Responses selector has no namespace field; "
            "use auto or required"
        )
    return {"type": "function", "function": {"name": name}}


def _text_format_to_chat(text: Any) -> tuple[Any, str | None]:
    if text is None:
        return None, None
    if not isinstance(text, Mapping):
        raise unsupported("text must be an object")
    unknown = sorted(set(text) - {"format", "verbosity"})
    if unknown:
        raise unsupported("text has unsupported key(s): " + ", ".join(unknown))
    verbosity = text.get("verbosity")
    if verbosity is not None and verbosity not in {"low", "medium", "high"}:
        raise unsupported("text.verbosity must be low, medium, or high")
    response_format = text.get("format")
    if response_format is None:
        return None, verbosity
    if not isinstance(response_format, Mapping):
        raise unsupported("text.format must be an object")
    format_type = str(response_format.get("type") or "").strip().lower()
    if format_type == "text":
        return {"type": "text"}, verbosity
    if format_type == "json_object":
        return {"type": "json_object"}, verbosity
    if format_type != "json_schema":
        raise unsupported(
            f"text.format.type={format_type or '<missing>'!r} is not supported"
        )
    schema = response_format.get("schema")
    if not isinstance(schema, Mapping):
        raise unsupported("text.format json_schema requires schema")
    wrapper: dict[str, Any] = {"schema": dict(schema)}
    for key in ("name", "description", "strict"):
        if key in response_format:
            wrapper[key] = response_format[key]
    return {"type": "json_schema", "json_schema": wrapper}, verbosity


# Codex (CLI and desktop app, from October 2026) sends this in both reasoning
# and stream_options to choose how reasoning summaries are delivered. MTPLX
# writes no reasoning summary item (see _reasoning_to_chat), so every delivery
# choice is met as sent. Refusing it answered every Codex turn with a 400 (#658).
_SUMMARY_DELIVERY_KEY = "reasoning_summary_delivery"


def _validate_summary_delivery(options: Mapping[str, Any], *, field_name: str) -> None:
    value = options.get(_SUMMARY_DELIVERY_KEY)
    if value is not None and not isinstance(value, str):
        raise unsupported(f"{field_name}.{_SUMMARY_DELIVERY_KEY} must be a string")


def _reasoning_to_chat(reasoning: Any) -> tuple[str | None, str | None]:
    if reasoning is None:
        return None, None
    if not isinstance(reasoning, Mapping):
        raise unsupported("reasoning must be an object")
    unknown = sorted(
        set(reasoning) - {"effort", "summary", "context", _SUMMARY_DELIVERY_KEY}
    )
    if unknown:
        raise unsupported("reasoning has unsupported key(s): " + ", ".join(unknown))
    _validate_summary_delivery(reasoning, field_name="reasoning")
    # MTPLX writes no separate reasoning summary item, so every summary style
    # (auto, concise, detailed, none) gets the same answer; refusing the ones
    # other than auto/none answered every turn of the Codex desktop app, which
    # asks for "detailed", with a 400. Which earlier turns' reasoning the model
    # sees ("context") is the loaded family's own preserve-thinking policy.
    for key in ("summary", "context"):
        value = reasoning.get(key)
        if value is not None and not isinstance(value, str):
            raise unsupported(f"reasoning.{key} must be a string")
    raw_effort = reasoning.get("effort")
    if raw_effort is None:
        return None, None
    requested = str(raw_effort).strip().lower()
    if requested not in {
        "auto",
        "off",
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    }:
        raise unsupported(
            "reasoning.effort must be one of: auto, off, none, minimal, low, medium, high, xhigh, max"
        )
    if requested in {"off", "none"}:
        return "off", "off"
    if requested == "minimal":
        return "low", "low"
    if requested == "max":
        logging.getLogger("mtplx.server").info(
            "Responses API: mapped reasoning.effort='max' to 'xhigh'"
        )
        return "xhigh", "xhigh"
    # RequestPolicy resolves this vocabulary against the loaded backend. Keep
    # only the client request here so observability cannot claim an effective
    # level before family policy has accepted, clamped, or rejected it.
    return requested, requested


def _validate_stream_options(stream_options: Any) -> None:
    if stream_options is None:
        return
    if not isinstance(stream_options, Mapping):
        raise unsupported("stream_options must be an object")
    unknown = sorted(
        set(stream_options)
        - {"include_usage", "include_obfuscation", _SUMMARY_DELIVERY_KEY}
    )
    if unknown:
        raise unsupported(
            "stream_options has unsupported key(s): " + ", ".join(unknown)
        )
    _validate_summary_delivery(stream_options, field_name="stream_options")
    for key in ("include_usage", "include_obfuscation"):
        if key in stream_options and not isinstance(stream_options[key], bool):
            raise unsupported(f"stream_options.{key} must be a boolean")
    if stream_options.get("include_obfuscation") is True:
        raise unsupported(
            "stream_options.include_obfuscation=true is not supported: "
            "MTPLX does not implement Responses stream padding"
        )


def response_fields(request: ResponsesRequest) -> dict[str, Any]:
    max_output_tokens = next(
        (
            value
            for value in (
                request.max_output_tokens,
                request.max_tokens,
                request.max_completion_tokens,
            )
            if value is not None
        ),
        None,
    )
    return {
        "instructions": request.instructions,
        "metadata": (
            {str(key): str(value) for key, value in request.metadata.items()}
            if request.metadata is not None
            else None
        ),
        "temperature": request.temperature,
        "tool_choice": request.tool_choice or "auto",
        "tools": list(request.tools or []),
        "parallel_tool_calls": (
            True if request.parallel_tool_calls is None else request.parallel_tool_calls
        ),
        "top_p": request.top_p,
        "background": False,
        "max_output_tokens": max_output_tokens,
        "previous_response_id": None,
        "prompt_cache_key": request.prompt_cache_key,
        "reasoning": request.reasoning,
        "service_tier": request.service_tier,
        "text": request.text,
        "user": request.user,
    }


def translate_request(request: ResponsesRequest) -> ResponsesConversion:
    from mtplx.mongrelkv import escape_mtplx_cache_salt, request_has_mongrel_kv_fields

    if request_has_mongrel_kv_fields(request):
        raise unsupported(
            "MongrelKV page injection is not supported on /v1/responses; "
            "use /v1/chat/completions, /v1/messages, or /v1/completions"
        )
    # Sampler settings that this API does not have work here as on the other routes.
    sampler = {name: value for name, value in (request.model_extra or {}).items() if name in SAMPLER_FIELDS}
    extras = sorted((request.model_extra or {}).keys() - sampler.keys())
    if extras:
        raise unsupported("unsupported field(s): " + ", ".join(extras))
    if request.background:
        raise unsupported("background=true is not supported")
    if request.store not in {None, False}:
        raise unsupported("store=true is not supported; MTPLX has no Responses storage")
    if request.previous_response_id:
        raise unsupported(
            "previous_response_id is not supported; send the full conversation in input"
        )
    unsupported_includes = sorted(
        set(request.include or []) - {"reasoning.encrypted_content"}
    )
    if unsupported_includes:
        raise unsupported(
            "include has unsupported value(s): " + ", ".join(unsupported_includes)
        )
    _validate_stream_options(request.stream_options)
    if request.prompt_cache_key is not None and not request.prompt_cache_key.strip():
        raise unsupported("prompt_cache_key must not be empty")
    if request.client_metadata is not None and not isinstance(
        request.client_metadata, Mapping
    ):
        raise unsupported("client_metadata must be an object")
    if request.service_tier not in {None, "auto", "default"}:
        raise unsupported(
            "service_tier is only supported as auto or default on this local server"
        )
    max_values = [
        value
        for value in (
            request.max_output_tokens,
            request.max_tokens,
            request.max_completion_tokens,
        )
        if value is not None
    ]
    if len(set(max_values)) > 1:
        raise unsupported(
            "max_output_tokens, max_tokens, and max_completion_tokens disagree"
        )

    base_tools = list(request.tools or [])
    additional_groups = _additional_tool_groups(request.input)
    added_tools = [tool for _idx, group in additional_groups for tool in group]
    tool_conversion, raw_tool_ranges = _convert_tools_with_ranges(
        [*base_tools, *added_tools] if added_tools else request.tools
    )
    inlined_tools_by_index: dict[int, list[dict[str, Any]]] = {}
    inlined_tool_names: set[str] = set()
    if additional_groups and tool_conversion.chat_tools is not None:
        raw_cursor = len(base_tools)
        for input_idx, group in additional_groups:
            group_converted: list[dict[str, Any]] = []
            for _raw_tool in group:
                start, end = raw_tool_ranges[raw_cursor]
                raw_cursor += 1
                group_converted.extend(tool_conversion.chat_tools[start:end])
            if group_converted:
                inlined_tools_by_index[input_idx] = group_converted
                for converted_tool in group_converted:
                    fn = converted_tool.get("function")
                    if isinstance(fn, Mapping) and fn.get("name"):
                        inlined_tool_names.add(str(fn["name"]))
    messages = _input_to_chat_messages(
        request.input,
        namespace_flat_names=tool_conversion.namespace_flat_names,
        inlined_tools_by_index=inlined_tools_by_index or None,
    )
    first_message_is_inlined_tools = False
    if isinstance(request.input, list) and inlined_tools_by_index:
        for idx, item in enumerate(request.input):
            if not isinstance(item, Mapping):
                break
            itype = str(item.get("type") or "message").strip().lower()
            if itype == "reasoning":
                continue
            if itype == "additional_tools":
                if idx in inlined_tools_by_index:
                    first_message_is_inlined_tools = True
                    break
                continue
            break
    if request.instructions is not None:
        if (
            messages
            and messages[0]["role"] == "system"
            and not first_message_is_inlined_tools
        ):
            messages[0]["content"] = (
                f"{request.instructions}\n\n{messages[0].get('content') or ''}"
            )
        else:
            messages.insert(0, {"role": "system", "content": request.instructions})
    response_format, verbosity = _text_format_to_chat(request.text)
    reasoning_effort, reasoning_requested = _reasoning_to_chat(request.reasoning)
    metadata = dict(request.metadata or {})
    for internal_key in (
        "responses_reasoning_effort_requested",
        "responses_reasoning_effort_effective",
        "responses_reasoning_effort_downgraded",
    ):
        metadata.pop(internal_key, None)
    if request.prompt_cache_key is not None:
        metadata.setdefault(
            "session_id", escape_mtplx_cache_salt(request.prompt_cache_key)
        )
    if request.client_metadata is not None:
        metadata["responses_client_metadata"] = dict(request.client_metadata)
    if request.include:
        metadata["responses_include"] = list(request.include)
    if request.service_tier is not None:
        metadata["responses_service_tier"] = request.service_tier
    if verbosity is not None:
        metadata["responses_text_verbosity"] = verbosity
    if request.reasoning and request.reasoning.get("summary") is not None:
        metadata["responses_reasoning_summary"] = request.reasoning["summary"]
    if request.reasoning and request.reasoning.get("context") is not None:
        metadata["responses_reasoning_context"] = request.reasoning["context"]
    if reasoning_requested is not None:
        metadata["responses_reasoning_effort_requested"] = reasoning_requested
    if request.stream_options:
        metadata["responses_stream_options"] = dict(request.stream_options)
    if any(
        value is not None
        for value in (
            request.temperature,
            request.top_p,
            request.top_k,
            request.presence_penalty,
            request.frequency_penalty,
            reasoning_effort,
            *sampler.values(),
        )
    ):
        metadata["allow_client_controls"] = True

    # Reject only after all client-executed tools and the real structured input
    # have been converted.  This distinguishes unavailable hosted execution
    # from a false claim that Codex's namespace schema is unsupported.
    if tool_conversion.hosted_tool_types:
        joined = ", ".join(tool_conversion.hosted_tool_types)
        raise unsupported(
            f"hosted tool type(s) unavailable on local MTPLX: {joined}; "
            "client-executed function and namespace tools are supported"
        )

    chat = {
        "model": request.model,
        "messages": messages,
        "max_tokens": max_values[0] if max_values else None,
        "temperature": request.temperature,
        "top_p": request.top_p,
        "top_k": request.top_k,
        "presence_penalty": request.presence_penalty,
        "frequency_penalty": request.frequency_penalty,
        "seed": request.seed,
        "stop": request.stop,
        "stream": bool(request.stream),
        "tools": tool_conversion.chat_tools,
        "tool_choice": _tool_choice_to_chat(request.tool_choice, tool_conversion),
        "parallel_tool_calls": (
            True if request.parallel_tool_calls is None else request.parallel_tool_calls
        ),
        "response_format": response_format,
        "metadata": metadata or None,
        "user": request.user,
        "reasoning_effort": reasoning_effort,
        **(
            {"enable_thinking": False}
            if reasoning_effort == "off"
            else {}
        ),
        "suppress_stats_footer": True,
        **sampler,
    }
    return ResponsesConversion(
        chat=chat,
        response_fields=response_fields(request),
        custom_tool_names=tool_conversion.custom_tool_names,
        namespace_functions=tool_conversion.namespace_functions,
        inlined_tool_names=frozenset(inlined_tool_names),
    )


def _usage(chat_usage: Any) -> dict[str, Any]:
    usage = chat_usage if isinstance(chat_usage, Mapping) else {}
    input_tokens = int(usage.get("prompt_tokens") or 0)
    output_tokens = int(usage.get("completion_tokens") or 0)
    cached_tokens = int(
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    )
    completion_details = usage.get("completion_tokens_details")
    completion_details = (
        completion_details if isinstance(completion_details, Mapping) else {}
    )
    try:
        reasoning_tokens = int(completion_details.get("reasoning_tokens") or 0)
    except (TypeError, ValueError, OverflowError):
        reasoning_tokens = 0
    reasoning_tokens = max(0, min(reasoning_tokens, max(0, output_tokens)))
    return {
        "input_tokens": input_tokens,
        "input_tokens_details": {
            "cached_tokens": cached_tokens,
            "cache_write_tokens": 0,
        },
        "output_tokens": output_tokens,
        "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
        "total_tokens": input_tokens + output_tokens,
    }


class _CustomInput:
    """The text of a custom tool's one argument, ``{"input": "..."}``, while its JSON arrives."""

    _BEGIN = '{"input":"'
    _TEXT_RE = re.compile(r'(?:[^"\\]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*')

    def __init__(self) -> None:
        self._held = ""  # what comes ahead of the text, then an escape that is not complete
        self._begun = False
        self.sent = ""

    def feed(self, arguments: str) -> str:
        held = self._held + arguments
        if not self._begun and held.startswith(self._BEGIN):
            self._begun, held = True, held[len(self._BEGIN) :]
        text = self._TEXT_RE.match(held)[0] if self._begun else ""
        self._held = held[len(text) :]
        text = json.loads(f'"{text}"')
        self.sent += text
        return text


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
    except json.JSONDecodeError:
        return False
    return True


def _custom_input(arguments: Any) -> str:
    text = str(arguments or "")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return text
    if isinstance(parsed, Mapping) and "input" in parsed:
        raw_input = parsed.get("input")
        if isinstance(raw_input, str):
            return raw_input
        if raw_input is not None:
            return json.dumps(raw_input, separators=(",", ":"), ensure_ascii=False)
    return text


def _function_identity(
    chat_name: str,
    namespace_functions: Mapping[str, NamespaceFunction],
) -> tuple[str, str | None]:
    identity = namespace_functions.get(chat_name)
    if identity is None:
        return chat_name, None
    return identity.name, identity.namespace


def output_from_chat(
    chat_payload: Mapping[str, Any],
    *,
    custom_tool_names: set[str] | None = None,
    namespace_functions: Mapping[str, NamespaceFunction] | None = None,
) -> list[dict[str, Any]]:
    choice = (chat_payload.get("choices") or [{}])[0]
    message = choice.get("message") if isinstance(choice, Mapping) else {}
    message = message if isinstance(message, Mapping) else {}
    output: list[dict[str, Any]] = []
    custom_tool_names = custom_tool_names or set()
    namespace_functions = namespace_functions or {}
    item_status = (
        "incomplete" if choice.get("finish_reason") == "length" else "completed"
    )
    text = message.get("content")
    if text is not None:
        output.append(
            {
                "id": "msg_" + uuid.uuid4().hex,
                "type": "message",
                "status": item_status,
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": str(text),
                        "annotations": [],
                        "logprobs": [],
                    }
                ],
            }
        )
    for tool_call in message.get("tool_calls") or []:
        if not isinstance(tool_call, Mapping):
            continue
        function = tool_call.get("function")
        if not isinstance(function, Mapping):
            continue
        chat_name = str(function.get("name") or "").strip()
        if not chat_name:
            continue
        name, namespace = _function_identity(chat_name, namespace_functions)
        if chat_name in custom_tool_names:
            item = {
                "id": "ctc_" + uuid.uuid4().hex,
                "type": "custom_tool_call",
                "call_id": str(tool_call.get("id") or "call_" + uuid.uuid4().hex),
                "name": name,
                "input": _custom_input(function.get("arguments")),
            }
            if namespace is not None:
                item["namespace"] = namespace
            output.append(item)
            continue
        item = {
            "id": "fc_" + uuid.uuid4().hex,
            "type": "function_call",
            "status": item_status,
            "call_id": str(tool_call.get("id") or "call_" + uuid.uuid4().hex),
            "name": name,
            "arguments": str(function.get("arguments") or ""),
        }
        if namespace is not None:
            item["namespace"] = namespace
        output.append(item)
    return output


def payload_from_chat(
    chat_payload: Mapping[str, Any],
    *,
    response_id: str,
    created_at: int | None = None,
    status: str | None = None,
    output: list[dict[str, Any]] | None = None,
    response_fields: Mapping[str, Any] | None = None,
    custom_tool_names: set[str] | None = None,
    namespace_functions: Mapping[str, NamespaceFunction] | None = None,
    error: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    choice = (chat_payload.get("choices") or [{}])[0]
    finish_reason = choice.get("finish_reason") if isinstance(choice, Mapping) else None
    final_status = status or (
        "incomplete" if finish_reason == "length" else "completed"
    )
    fields = {"tool_choice": "auto", "tools": [], **dict(response_fields or {})}
    payload: dict[str, Any] = {
        "id": response_id,
        "object": "response",
        "created_at": int(
            created_at
            if created_at is not None
            else (chat_payload.get("created") or time.time())
        ),
        "status": final_status,
        "error": dict(error) if error is not None else None,
        "incomplete_details": (
            {"reason": "max_output_tokens"} if final_status == "incomplete" else None
        ),
        "model": chat_payload.get("model"),
        "output": (
            output_from_chat(
                chat_payload,
                custom_tool_names=custom_tool_names,
                namespace_functions=namespace_functions,
            )
            if output is None
            else output
        ),
        "parallel_tool_calls": bool(fields.pop("parallel_tool_calls", True)),
        "usage": _usage(chat_payload.get("usage")),
        **fields,
    }
    if final_status == "completed":
        payload["completed_at"] = time.time()
    return payload


def _sse(event: str, payload: Mapping[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


async def _iter_sse_data(body_iterator: Any) -> AsyncIterator[str]:
    pending = ""
    async for raw in body_iterator:
        pending += raw.decode() if isinstance(raw, bytes) else str(raw)
        while "\n\n" in pending:
            frame, pending = pending.split("\n\n", 1)
            data_lines = [
                line[6:] for line in frame.splitlines() if line.startswith("data: ")
            ]
            if data_lines:
                yield "\n".join(data_lines)
            elif frame.startswith(":"):
                # SSE comment-only frame — the pre-first-token keep-alive
                # from the chat lane (#358). Without this branch a long prefill
                # puts zero bytes on the wire between response.in_progress and
                # the first token, so strict client and proxy read-timeouts kill
                # the connection while the engine is still computing. Forward it
                # verbatim so stream_from_chat_sse restates it; the leading ":"
                # is unambiguous because data payloads here are JSON or
                # "[DONE]".
                yield frame
    if pending.strip():
        data_lines = [
            line[6:] for line in pending.splitlines() if line.startswith("data: ")
        ]
        if data_lines:
            yield "\n".join(data_lines)
        elif pending.startswith(":"):
            # The body can end inside a frame; a trailing comment is still
            # liveness, so apply the same rule instead of dropping it.
            yield pending


def _safe_non_neg_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if parsed >= 0 else None


async def stream_from_chat_sse(
    body_iterator: Any,
    *,
    response_id: str,
    model: str,
    response_fields: Mapping[str, Any],
    custom_tool_names: set[str],
    namespace_functions: Mapping[str, NamespaceFunction],
    prompt_tokens: int = 0,
    on_error: Callable[..., None] | None = None,
) -> AsyncIterator[str]:
    created = int(time.time())
    output: list[dict[str, Any]] = []
    text_item: dict[str, Any] | None = None
    text_chunks: list[str] = []
    tool_items: dict[int, dict[str, Any]] = {}
    terminal_chat: dict[str, Any] | None = None
    latest_usage: Mapping[str, Any] | None = None
    latest_stats: Mapping[str, Any] | None = None
    latest_completion_tokens: Any = None
    tracked_prompt_tokens = max(0, int(prompt_tokens or 0))
    observed_completion_tokens: int | None = None
    emitted_delta_chunks = 0
    sequence_number = 0

    on_error_accepts_counts = False
    on_error_accepts_authoritative = False
    if callable(on_error):
        try:
            sig = inspect.signature(on_error)
            params = sig.parameters
            has_var_kw = any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            on_error_accepts_counts = has_var_kw or (
                "prompt_tokens" in params and "completion_tokens" in params
            )
            on_error_accepts_authoritative = (
                has_var_kw or "authoritative_completion_tokens" in params
            )
        except (TypeError, ValueError):
            on_error_accepts_counts = False
            on_error_accepts_authoritative = False

    def _note_chunk_token_counts(chunk: Mapping[str, Any]) -> None:
        nonlocal tracked_prompt_tokens, observed_completion_tokens
        for source in (
            chunk,
            chunk.get("usage"),
            chunk.get("mtplx_stats"),
            chunk.get("mtplx_progress"),
        ):
            if not isinstance(source, Mapping):
                continue
            p_tok = _safe_non_neg_int(source.get("prompt_tokens"))
            if p_tok is not None and p_tok > 0:
                tracked_prompt_tokens = p_tok
            c_tok = _safe_non_neg_int(source.get("completion_tokens"))
            if c_tok is not None and (
                observed_completion_tokens is None or c_tok > observed_completion_tokens
            ):
                observed_completion_tokens = c_tok

    def _report_adapter_error(exc: BaseException) -> None:
        if callable(on_error):
            has_authoritative = observed_completion_tokens is not None
            effective_completion = (
                observed_completion_tokens
                if has_authoritative
                else emitted_delta_chunks
            )
            with suppress(Exception):
                if on_error_accepts_counts:
                    if on_error_accepts_authoritative:
                        on_error(
                            exc,
                            prompt_tokens=tracked_prompt_tokens,
                            completion_tokens=effective_completion,
                            authoritative_completion_tokens=has_authoritative,
                        )
                    else:
                        on_error(
                            exc,
                            prompt_tokens=tracked_prompt_tokens,
                            completion_tokens=effective_completion,
                        )
                else:
                    on_error(exc)

    def event_payload(event_type: str, **payload: Any) -> dict[str, Any]:
        nonlocal sequence_number
        sequence_number += 1
        return {"type": event_type, "sequence_number": sequence_number, **payload}

    def base(status: str) -> dict[str, Any]:
        fields = dict(response_fields)
        return {
            "id": response_id,
            "object": "response",
            "created_at": created,
            "status": status,
            "error": None,
            "incomplete_details": None,
            "model": model,
            "output": output,
            "parallel_tool_calls": bool(fields.pop("parallel_tool_calls", True)),
            "usage": None,
            **fields,
        }

    def close_text(status: str) -> Iterator[str]:
        """The sentence is whole. A client takes an open one for one that is still being
        written: Codex hides its "Working" line meanwhile, and with a long file behind
        the sentence its window stood still until the answer was over."""
        nonlocal text_item
        place = {"item_id": text_item["id"], "output_index": output.index(text_item), "content_index": 0}
        part = text_item["content"][0]
        yield _sse(
            "response.output_text.done",
            event_payload("response.output_text.done", **place, text=part["text"], logprobs=[]),
        )
        yield _sse(
            "response.content_part.done",
            event_payload("response.content_part.done", **place, part=part),
        )
        text_item["status"] = status
        yield _sse(
            "response.output_item.done",
            event_payload(
                "response.output_item.done", output_index=place["output_index"], item=text_item
            ),
        )
        text_item = None

    yield _sse(
        "response.created",
        event_payload("response.created", response=base("in_progress")),
    )
    yield _sse(
        "response.in_progress",
        event_payload("response.in_progress", response=base("in_progress")),
    )
    try:
        async for data in _iter_sse_data(body_iterator):
            if data == "[DONE]":
                break
            if data.startswith(":"):
                # Keep-alive comment from the chat lane (#358), emitted only
                # while a long prefill has produced no token yet. Forwarding
                # the comment alone would not be enough: it resets
                # read-timeouts but produces no event, and clients that arm
                # a watchdog over the parsed event stream (codex-rs:
                # timeout(idle_timeout, stream.next()) in
                # codex-api/src/sse/responses.rs) never see a comment disarm
                # it. Restating it as a real response.in_progress does; base()
                # already reports that status, and event_payload keeps
                # sequence_number monotonic.
                yield _sse(
                    "response.in_progress",
                    event_payload("response.in_progress", response=base("in_progress")),
                )
                continue
            try:
                chat_chunk = json.loads(data)
            except json.JSONDecodeError as exc:
                logging.getLogger("mtplx.server").error(
                    "unhandled streaming error request_id=%s path=/v1/responses: %s: %s",
                    response_id,
                    type(exc).__name__,
                    exc,
                    exc_info=(type(exc), exc, exc.__traceback__),
                )
                _report_adapter_error(exc)
                message = f"failed to parse MTPLX SSE: {exc}"
                yield _sse(
                    "error",
                    event_payload(
                        "error", code="server_error", message=message, param=None
                    ),
                )
                failed = base("failed")
                failed["error"] = {"code": "server_error", "message": message}
                yield _sse(
                    "response.failed",
                    event_payload("response.failed", response=failed),
                )
                return
            if "error" in chat_chunk:
                raw_error = chat_chunk.get("error") or {}
                if not isinstance(raw_error, Mapping):
                    raw_error = {"message": str(raw_error)}
                message = str(raw_error.get("message") or raw_error)
                code = str(raw_error.get("code") or "server_error")
                logging.getLogger("mtplx.server").error(
                    "upstream streaming error response_id=%s path=/v1/responses code=%s: %s",
                    response_id,
                    code,
                    message,
                )
                yield _sse(
                    "error",
                    event_payload(
                        "error",
                        code=code,
                        message=message,
                        param=raw_error.get("param"),
                    ),
                )
                failed = base("failed")
                failed["error"] = {"code": code, "message": message}
                yield _sse(
                    "response.failed",
                    event_payload("response.failed", response=failed),
                )
                return
            if isinstance(chat_chunk, Mapping):
                _note_chunk_token_counts(chat_chunk)
            if isinstance(chat_chunk.get("usage"), Mapping):
                latest_usage = chat_chunk["usage"]
            if isinstance(chat_chunk.get("mtplx_stats"), Mapping):
                latest_stats = chat_chunk["mtplx_stats"]
            if chat_chunk.get("completion_tokens") is not None:
                latest_completion_tokens = chat_chunk["completion_tokens"]
            choices = chat_chunk.get("choices") or []
            choice = choices[0] if choices else {}
            if isinstance(choice, Mapping) and choice.get("finish_reason") is not None:
                # Retain the terminal choice chunk separately so a trailing
                # usage-only packet (choices=[]) never clobbers finish_reason
                # and an abnormal EOF after partial deltas never completes.
                terminal_chat = dict(chat_chunk)
            delta = choice.get("delta") if isinstance(choice, Mapping) else {}
            delta = delta if isinstance(delta, Mapping) else {}
            text = delta.get("content")
            if isinstance(text, str) and text:
                if text_item is None:
                    text_chunks.clear()
                    text_item = {
                        "id": "msg_" + uuid.uuid4().hex,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    }
                    output.append(text_item)
                    output_index = len(output) - 1
                    yield _sse(
                        "response.output_item.added",
                        event_payload(
                            "response.output_item.added",
                            output_index=output_index,
                            item=text_item,
                        ),
                    )
                    part = {"type": "output_text", "text": "", "annotations": []}
                    text_item["content"].append(part)
                    yield _sse(
                        "response.content_part.added",
                        event_payload(
                            "response.content_part.added",
                            item_id=text_item["id"],
                            output_index=output_index,
                            content_index=0,
                            part=part,
                        ),
                    )
                text_chunks.append(text)
                text_item["content"][0]["text"] = "".join(text_chunks)
                emitted_delta_chunks += 1
                yield _sse(
                    "response.output_text.delta",
                    event_payload(
                        "response.output_text.delta",
                        item_id=text_item["id"],
                        output_index=output.index(text_item),
                        content_index=0,
                        delta=text,
                        logprobs=[],
                    ),
                )
            for raw_tool in delta.get("tool_calls") or []:
                if not isinstance(raw_tool, Mapping):
                    continue
                index = int(raw_tool.get("index") or 0)
                item = tool_items.setdefault(
                    index,
                    {
                        "id": None,
                        "call_id": None,
                        "chat_name": None,
                        "name": None,
                        "namespace": None,
                        "arguments": "",
                        "raw_arguments": "",
                        "custom": False,
                        "input": _CustomInput(),
                        "output_index": None,
                    },
                )
                if raw_tool.get("id"):
                    item["call_id"] = str(raw_tool["id"])
                function = raw_tool.get("function")
                if isinstance(function, Mapping):
                    if function.get("name"):
                        item["chat_name"] = str(function["name"])
                        item["name"], item["namespace"] = _function_identity(
                            item["chat_name"], namespace_functions
                        )
                    arguments = function.get("arguments")
                    if arguments is not None:
                        argument_text = str(arguments)
                        item["arguments"] += argument_text
                        item["raw_arguments"] += argument_text
                if item["output_index"] is None and item["name"]:
                    if text_item is not None:
                        for event in close_text("completed"):
                            yield event
                    item["custom"] = item["chat_name"] in custom_tool_names
                    item["id"] = (
                        "ctc_" if item["custom"] else "fc_"
                    ) + uuid.uuid4().hex
                    item["call_id"] = item["call_id"] or "call_" + uuid.uuid4().hex
                    item["output_index"] = len(output)
                    if item["custom"]:
                        output_item = {
                            "id": item["id"],
                            "type": "custom_tool_call",
                            "call_id": item["call_id"],
                            "name": item["name"],
                            "input": "",
                        }
                    else:
                        output_item = {
                            "id": item["id"],
                            "type": "function_call",
                            "status": "in_progress",
                            "call_id": item["call_id"],
                            "name": item["name"],
                            "arguments": "",
                        }
                    if item["namespace"] is not None:
                        output_item["namespace"] = item["namespace"]
                    output.append(output_item)
                    yield _sse(
                        "response.output_item.added",
                        event_payload(
                            "response.output_item.added",
                            output_index=item["output_index"],
                            item=output[-1],
                        ),
                    )
                if (
                    item["output_index"] is not None
                    and item["arguments"]
                    and not item["custom"]
                ):
                    output[item["output_index"]]["arguments"] += item["arguments"]
                    emitted_delta_chunks += 1
                    yield _sse(
                        "response.function_call_arguments.delta",
                        event_payload(
                            "response.function_call_arguments.delta",
                            item_id=item["id"],
                            output_index=item["output_index"],
                            delta=item["arguments"],
                        ),
                    )
                    item["arguments"] = ""
                elif item["custom"]:
                    if item["arguments"]:
                        emitted_delta_chunks += 1
                        written = item["input"].feed(item["arguments"])
                        if written:
                            yield _sse(
                                "response.custom_tool_call_input.delta",
                                event_payload(
                                    "response.custom_tool_call_input.delta",
                                    item_id=item["id"],
                                    output_index=item["output_index"],
                                    delta=written,
                                ),
                            )
                    item["arguments"] = ""
    except (asyncio.CancelledError, GeneratorExit):
        raise
    except Exception as exc:
        logging.getLogger("mtplx.server").error(
            "unhandled streaming error request_id=%s path=/v1/responses: %s: %s",
            response_id,
            type(exc).__name__,
            exc,
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        _report_adapter_error(exc)
        message = str(exc)
        yield _sse(
            "error",
            event_payload("error", code="server_error", message=message, param=None),
        )
        failed = base("failed")
        failed["error"] = {"code": "server_error", "message": message}
        yield _sse("response.failed", event_payload("response.failed", response=failed))
        return
    finally:
        if hasattr(body_iterator, "aclose"):
            with suppress(Exception):
                await body_iterator.aclose()

    if terminal_chat is None:
        message = "MTPLX stream ended without a terminal chat chunk"
        logging.getLogger("mtplx.server").error(
            "unhandled streaming error request_id=%s path=/v1/responses: %s",
            response_id,
            message,
        )
        _report_adapter_error(RuntimeError(message))
        yield _sse(
            "error",
            event_payload("error", code="server_error", message=message, param=None),
        )
        failed = base("failed")
        failed["error"] = {"code": "server_error", "message": message}
        yield _sse("response.failed", event_payload("response.failed", response=failed))
        return

    try:
        final_chat = dict(terminal_chat)
        if latest_usage is not None:
            final_chat["usage"] = dict(latest_usage)
        if latest_stats is not None:
            final_chat["mtplx_stats"] = dict(latest_stats)
        if latest_completion_tokens is not None and "completion_tokens" not in final_chat:
            final_chat["completion_tokens"] = latest_completion_tokens

        # Validate usage/finalization payload BEFORE emitting item `.done` events
        # so malformed trailing chunks (e.g. prompt_tokens="oops") fail cleanly
        # into `error` + `response.failed` + `on_error` instead of escaping.
        _usage(final_chat.get("usage"))

        final_choice = (final_chat.get("choices") or [{}])[0]
        finish_reason = (
            final_choice.get("finish_reason")
            if isinstance(final_choice, Mapping)
            else None
        )
        if (latest_stats or {}).get("tool_call_left_open") == "stop" and all(
            not item["custom"] or item["chat_name"] == "apply_patch"
            for item in tool_items.values()
        ):
            # The model stopped inside a call. At "incomplete" Codex ends the whole
            # turn. Arguments that are no JSON, or a patch without its end, it
            # refuses, and the model hears of it and writes the call again.
            finish_reason = "tool_calls"
            final_chat["choices"] = [{**final_choice, "finish_reason": finish_reason}]
        terminal_status = "incomplete" if finish_reason == "length" else "completed"
        if text_item is not None:
            for event in close_text(terminal_status):
                yield event
        for item in tool_items.values():
            output_index = item.get("output_index")
            if output_index is None:
                continue
            output_item = output[int(output_index)]
            if terminal_status == "incomplete" and not _is_json(item["raw_arguments"]):
                # The answer ended inside this call. A client runs a call that
                # is done, so this one is not; the response says "incomplete".
                if not item["custom"]:
                    output_item["status"] = terminal_status
                continue
            if item["custom"]:
                custom_input = (
                    _custom_input(item["raw_arguments"])
                    if _is_json(item["raw_arguments"])
                    else item["input"].sent
                )
                unsent = custom_input.removeprefix(item["input"].sent)
                if unsent:
                    yield _sse(
                        "response.custom_tool_call_input.delta",
                        event_payload(
                            "response.custom_tool_call_input.delta",
                            item_id=item["id"],
                            output_index=output_index,
                            delta=unsent,
                        ),
                    )
                output_item["input"] = custom_input
                yield _sse(
                    "response.custom_tool_call_input.done",
                    event_payload(
                        "response.custom_tool_call_input.done",
                        item_id=item["id"],
                        output_index=output_index,
                        input=custom_input,
                    ),
                )
                yield _sse(
                    "response.output_item.done",
                    event_payload(
                        "response.output_item.done",
                        output_index=output_index,
                        item=output_item,
                    ),
                )
                continue
            yield _sse(
                "response.function_call_arguments.done",
                event_payload(
                    "response.function_call_arguments.done",
                    item_id=item["id"],
                    output_index=output_index,
                    name=item["name"],
                    arguments=output_item["arguments"],
                ),
            )
            output_item["status"] = terminal_status
            yield _sse(
                "response.output_item.done",
                event_payload(
                    "response.output_item.done",
                    output_index=output_index,
                    item=output_item,
                ),
            )
        final = payload_from_chat(
            final_chat,
            response_id=response_id,
            created_at=created,
            output=output,
            response_fields=response_fields,
            custom_tool_names=custom_tool_names,
            namespace_functions=namespace_functions,
        )
        terminal_event = (
            "response.incomplete"
            if final["status"] == "incomplete"
            else "response.completed"
        )
        yield _sse(terminal_event, event_payload(terminal_event, response=final))
    except (asyncio.CancelledError, GeneratorExit):
        raise
    except Exception as exc:
        logging.getLogger("mtplx.server").error(
            "unhandled streaming error request_id=%s path=/v1/responses: %s: %s",
            response_id,
            type(exc).__name__,
            exc,
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        _report_adapter_error(exc)
        message = str(exc)
        yield _sse(
            "error",
            event_payload("error", code="server_error", message=message, param=None),
        )
        failed = base("failed")
        failed["error"] = {"code": "server_error", "message": message}
        yield _sse("response.failed", event_payload("response.failed", response=failed))
        return
