"""Grammar-constrained decoding (structured output) for the serial lanes.

Issue #186: ``response_format`` of type ``json_object`` / ``json_schema`` (and
opt-in strict tool calls) is enforced with llguidance token bitmasks applied
to target logits before sampling. Constrained requests run on the serial AR
lane and the serial MTP lane and bypass the batched AR pump. The AR lane masks
each step's row; an MTP verify window masks each of its rows at that row's own
grammar position (``mask_window_logits``), so both lanes commit every token
from the same masked law.

llguidance is installed as a core dependency so structured output works out of
the box across pip, Homebrew, and the Mac app. If an environment installs
without dependencies or carries an incompatible build, requests that do not use
``response_format`` never touch it, and requests that do get a clear 400
instead of silent non-enforcement (which is what shipped before this module
existed).

The mask must hit the logits row before any shaping (temperature, top-p/k,
penalties) so that both the greedy argmax branch and the sampled branch of
``_sample_from_logits`` operate on the constrained distribution. Illegal
tokens are set to -inf, which survives every downstream shaping step.
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import os
import re
import shlex
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

_log = logging.getLogger(__name__)

# The floor declared in pyproject.toml (raised for #547).
LLGUIDANCE_REQUIREMENT = "llguidance>=1.8"
_LLGUIDANCE_MIN_RELEASE = (1, 8)


def _installed_llguidance_version() -> str | None:
    """The installed llguidance distribution's version, read without importing it."""
    try:
        return importlib.metadata.version("llguidance")
    except importlib.metadata.PackageNotFoundError:
        return None


def _below_llguidance_floor(version: str | None) -> bool:
    match = re.match(r"(\d+)\.(\d+)", version or "")
    if match is None:
        return False
    return (int(match.group(1)), int(match.group(2))) < _LLGUIDANCE_MIN_RELEASE


def _llguidance_unavailable_reason(exc: BaseException, installed: str | None) -> str:
    """Why llguidance cannot be used, in words that point at the fix.

    "Not installed" is only true when the package itself is missing. An
    installed llguidance can still fail to load: 1.3.0 has no get_version()
    (#643), and a submodule can fail on its own imports. Saying "not installed"
    then sends the user to a pip install that reports it is already satisfied.
    """
    if isinstance(exc, ModuleNotFoundError) and exc.name == "llguidance":
        return "llguidance is not installed"
    version = f" {installed}" if installed else ""
    reason = (
        f"llguidance{version} is installed but failed to load "
        f"({type(exc).__name__}: {exc})"
    )
    if _below_llguidance_floor(installed):
        reason += "; MTPLX needs llguidance 1.8 or later"
    return reason


def llguidance_install_command() -> str:
    """The pip command that gives the Python running MTPLX a usable llguidance.

    It names this interpreter because a bare ``pip`` often belongs to another
    Python (Homebrew installs MTPLX into its own environment).
    """
    return f"{shlex.quote(sys.executable)} -m pip install -U '{LLGUIDANCE_REQUIREMENT}'"


try:  # pragma: no cover - exercised via LLGUIDANCE_AVAILABLE branches
    import llguidance as _llg
    import llguidance.hf as _llg_hf
    import llguidance.mlx as _llg_mlx

    LLGUIDANCE_VERSION = str(_llg.get_version())
    LLGUIDANCE_AVAILABLE = True
    LLGUIDANCE_UNAVAILABLE_REASON: str | None = None
except Exception as _llg_import_error:  # pragma: no cover
    # Keep startup resilient: no failure to load llguidance may stop the server
    # from starting. Every failure is kept as the reason the refusals and
    # `mtplx doctor` report.
    _llg = None
    _llg_hf = None
    _llg_mlx = None
    LLGUIDANCE_AVAILABLE = False
    LLGUIDANCE_VERSION = None
    LLGUIDANCE_UNAVAILABLE_REASON = _llguidance_unavailable_reason(
        _llg_import_error, _installed_llguidance_version()
    )


def llguidance_unavailable_message(feature: str) -> str:
    """The refusal text for a feature that needs llguidance when it cannot load."""
    return (
        f"{feature} cannot be enforced without the llguidance "
        f"dependency ({LLGUIDANCE_REQUIREMENT}): {LLGUIDANCE_UNAVAILABLE_REASON}. "
        f"Install it with: {llguidance_install_command()}"
    )


def llguidance_status() -> dict[str, Any]:
    """Structured-output readiness for `mtplx doctor`."""
    installed = _installed_llguidance_version()
    if LLGUIDANCE_AVAILABLE:
        # The loaded library's own version is the truth when it loaded.
        release = _llguidance_release()
        meets_requirement = release is not None and release[:2] >= _LLGUIDANCE_MIN_RELEASE
    else:
        meets_requirement = installed is not None and not _below_llguidance_floor(installed)
    return {
        "available": LLGUIDANCE_AVAILABLE,
        "version": LLGUIDANCE_VERSION,
        "installed_version": installed,
        "required": LLGUIDANCE_REQUIREMENT,
        "meets_requirement": meets_requirement,
        "reason": LLGUIDANCE_UNAVAILABLE_REASON,
        "install_command": llguidance_install_command(),
    }

SUPPORTED_RESPONSE_FORMAT_TYPES = ("text", "json_object", "json_schema")

# ``json_object`` promises a JSON object (OpenAI semantics), not merely any
# JSON value, so the generic grammar pins the top-level type.
_JSON_OBJECT_SCHEMA: dict[str, Any] = {"type": "object"}

# Whitespace the JSON grammars admit wherever JSON allows it: a bounded
# `space` rule (`| " " | "\n"{1,2} [ \t]{0,20}`), i.e.
# one space, or one or two newlines followed by at most 20 spaces or tabs.
# llguidance's default is `[\x20\x0A\x0D\x09]+` at every such point: unbounded,
# CR included. Whitespace leaves the grammar exactly where it was, so once a
# whitespace token narrowly beats every legal value token under greedy decoding
# it wins again at the next step, and the document never finishes (#547:
# `"tests_run":`, two spaces, then 640 CR tokens until max_tokens).
_JSON_WHITESPACE_PATTERN = r"\x20|\x0A{1,2}[\x20\x09]{0,20}"


def _llguidance_release() -> tuple[int, int, int] | None:
    match = re.search(r"llguidance@(\d+)\.(\d+)\.(\d+)", LLGUIDANCE_VERSION or "")
    if match is None:
        return None
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


# llguidance matches the JSON whitespace pattern at most once per position from
# 1.8.0 on (guidance-ai/llguidance#370, "single-match skip lexemes"). Earlier
# releases re-apply it any number of times at one position, so a bound written
# into the pattern bounds nothing there.
_JSON_WHITESPACE_SINGLE_MATCH = (_llguidance_release() or (0, 0, 0)) >= (1, 8, 0)


def _json_compile_options() -> dict[str, Any]:
    """llguidance JSON options under which no whitespace run is unbounded."""
    if _JSON_WHITESPACE_SINGLE_MATCH:
        return {"whitespace_pattern": _JSON_WHITESPACE_PATTERN}
    # Without single-match whitespace the only finite layout is whitespace the
    # grammar matches exactly once: one optional space after each separator,
    # as in {"a": 1, "b": [true, false]} (no pretty-printed newlines).
    return {
        "whitespace_flexible": False,
        "item_separator": r",\x20?",
        "key_separator": r":\x20?",
    }


# The x-guidance keys that together decide JSON whitespace. They interact:
# whitespace_pattern overrides whitespace_flexible, and with flexible
# whitespace off the separators carry whatever whitespace is allowed. A client
# that sets any of them therefore gets exactly its own policy, none of ours.
_WHITESPACE_OPTION_KEYS = frozenset(
    {"whitespace_flexible", "whitespace_pattern", "item_separator", "key_separator"}
)


def _grammar_schema_json(schema: dict[str, Any]) -> str:
    """The JSON Schema text llguidance compiles for a request.

    llguidance fixes object properties to the order they appear in the schema
    (and resolves allOf/anyOf/additionalProperties precedence by position), so
    key order is part of the grammar: this text keeps the client's order, and
    the grammar caches key on exactly this text. Sorting the keys here used to
    force alphabetical properties (#547).

    The compile options travel as the schema's own top-level ``x-guidance``
    object, the one place both ``grammar_from_json_schema`` and a lark
    ``%json`` block read them. The bounded-whitespace defaults apply only when
    the client's ``x-guidance`` sets no whitespace option of its own.
    """
    client_options = schema.get("x-guidance", {})
    if not isinstance(client_options, dict):
        raise ResponseFormatError("JSON Schema 'x-guidance' must be an object")
    if _WHITESPACE_OPTION_KEYS.isdisjoint(client_options):
        options = {**_json_compile_options(), **client_options}
    else:
        options = dict(client_options)
    return json.dumps({**schema, "x-guidance": options}, separators=(",", ":"))


# Strict tool-call constraint markers. These are the Qwen/Hermes-family
# native tool-call and thinking tokens; strict mode only activates when the
# runtime tokenizer encodes each marker as a single (special) token, so the
# grammar can reference it as a hard boundary rather than bytes.
TOOL_CALL_START = "<tool_call>"
TOOL_CALL_END = "</tool_call>"
THINK_START = "<think>"
THINK_END = "</think>"

# Inkling typed message/channel markers (see mtplx/models/inkling/protocol.py).
# Unlike Qwen/Hermes templates, Inkling does not pre-open thinking in the
# generation prompt: the model emits `<|message_model|><|content_thinking|> ...
# <|end_message|>` followed by `<|message_model|><|content_text|> ...
# <|end_message|>`. When reasoning is off, the chat template emits the system
# message below with effort level 0.
INKLING_MESSAGE_MODEL = "<|message_model|>"
INKLING_MESSAGE_SYSTEM = "<|message_system|>"
INKLING_CONTENT_THINKING = "<|content_thinking|>"
INKLING_CONTENT_TEXT = "<|content_text|>"
INKLING_END_MESSAGE = "<|end_message|>"
INKLING_THINKING_OFF_MARKER = (
    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
)


def tool_call_strict_enabled() -> bool:
    """Opt-in via MTPLX_TOOL_CALL_STRICT=1/true/on. Default off."""
    return (os.environ.get("MTPLX_TOOL_CALL_STRICT") or "").strip().lower() in {
        "1",
        "true",
        "on",
    }


# Tool-call body formats the strict grammar can force after <tool_call>.
# "json" is the Hermes envelope ({"name": ..., "arguments": {...}}). "qwen_xml"
# is the Qwen3-Coder format Qwen4 templates render:
#   <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n
#   </function>\n</tool_call>
TOOL_CALL_FORMAT_JSON = "json"
TOOL_CALL_FORMAT_QWEN_XML = "qwen_xml"
_QWEN_XML_TEMPLATE_MARKERS = ("<tool_call>\n<function=", "<tool_call>\\n<function=")


def tool_call_format(tokenizer: Any) -> str:
    """The tool-call body format for the strict grammar.

    Returns ``qwen_xml`` when mlx-lm picked its ``qwen3_coder`` tool parser
    for this tokenizer or when the chat template renders
    ``<tool_call>\\n<function=``, and ``json`` otherwise.
    """
    unwrapped = _unwrap_hf_tokenizer(tokenizer)
    candidates = [tokenizer] if unwrapped is tokenizer else [tokenizer, unwrapped]
    for candidate in candidates:
        parser = getattr(candidate, "tool_parser", None)
        if parser is not None:
            module = getattr(parser, "__module__", None) or getattr(parser, "__name__", "")
            if str(module).endswith("qwen3_coder"):
                return TOOL_CALL_FORMAT_QWEN_XML
    for candidate in candidates:
        template = getattr(candidate, "chat_template", None)
        templates = template.values() if isinstance(template, dict) else [template]
        for text in templates:
            if isinstance(text, str) and any(m in text for m in _QWEN_XML_TEMPLATE_MARKERS):
                return TOOL_CALL_FORMAT_QWEN_XML
    return TOOL_CALL_FORMAT_JSON


class ResponseFormatError(ValueError):
    """Invalid or unsupported ``response_format``; message is client-safe."""


@dataclass(frozen=True)
class ConstraintSpec:
    """A validated, tokenizer-independent grammar for one request.

    Built once at request-validation time (so bad schemas 400 before any
    model work) and bound to the runtime tokenizer lazily via ``build`` —
    once per generation attempt, because matcher state is consumed by a
    generation and blank-retry attempts must start fresh.

    ``grammar_with_prelude`` exists for response_format grammars on
    thinking templates: it accepts a leading ``TEXT </think>`` so the model
    can close reasoning the chat template opened inside the prompt. It is
    selected only when the prompt actually ends inside an open think block —
    otherwise the prelude's free-text rule would let the model write prose
    forever without ever starting the document.
    """

    grammar: str
    source_type: str
    grammar_with_prelude: str | None = None
    think_start_id: int | None = None
    think_end_id: int | None = None
    prelude_dialect: str = "think"
    thinking_off_ids: tuple[int, ...] = ()
    grammar_open_think: str | None = None
    # Tool-call body format ("json" or "qwen_xml") for strict tool-call specs.
    tool_call_format: str | None = None

    def build(
        self, tokenizer: Any, prompt_ids: list[int] | None = None
    ) -> "GrammarConstraint":
        grammar = self.grammar
        if self.prelude_dialect == "inkling":
            if self.grammar_open_think is not None and _prompt_ends_inside_think(
                prompt_ids, self.think_start_id, self.think_end_id
            ):
                grammar = self.grammar_open_think
            elif self.grammar_with_prelude is not None and not _prompt_has_subsequence(
                prompt_ids, self.thinking_off_ids
            ):
                grammar = self.grammar_with_prelude
        elif self.grammar_with_prelude is not None and _prompt_ends_inside_think(
            prompt_ids, self.think_start_id, self.think_end_id
        ):
            grammar = self.grammar_with_prelude
        return GrammarConstraint(grammar, tokenizer)


def _prompt_ends_inside_think(
    prompt_ids: list[int] | None,
    think_start_id: int | None,
    think_end_id: int | None,
) -> bool:
    if not prompt_ids or think_start_id is None:
        return False
    for token in reversed(prompt_ids):
        if token == think_start_id:
            return True
        if think_end_id is not None and token == think_end_id:
            return False
    return False


def _prompt_has_subsequence(
    prompt_ids: Sequence[int] | None,
    needle: tuple[int, ...],
) -> bool:
    if not prompt_ids or not needle:
        return False
    n = len(needle)
    if len(prompt_ids) < n:
        return False
    first = needle[0]
    limit = len(prompt_ids) - n + 1
    for idx in range(limit):
        if int(prompt_ids[idx]) == first and all(
            int(prompt_ids[idx + offset]) == needle[offset] for offset in range(1, n)
        ):
            return True
    return False


def _inkling_channel_markers(tokenizer: Any) -> tuple[int, int, int, int] | None:
    """Return ``(model, thinking, text, end_message)`` single-token ids for
    Inkling's message protocol, or None when absent."""
    if tokenizer is None:
        return None
    ids = (
        _single_token_id(tokenizer, INKLING_MESSAGE_MODEL),
        _single_token_id(tokenizer, INKLING_CONTENT_THINKING),
        _single_token_id(tokenizer, INKLING_CONTENT_TEXT),
        _single_token_id(tokenizer, INKLING_END_MESSAGE),
    )
    if any(token_id is None for token_id in ids) or len(set(ids)) != 4:
        return None
    return (int(ids[0]), int(ids[1]), int(ids[2]), int(ids[3]))


def _inkling_thinking_off_ids(tokenizer: Any) -> tuple[int, ...]:
    """Token sequence emitted by Inkling's template when reasoning is off."""
    if tokenizer is None:
        return ()
    sys_id = _single_token_id(tokenizer, INKLING_MESSAGE_SYSTEM)
    text_id = _single_token_id(tokenizer, INKLING_CONTENT_TEXT)
    end_id = _single_token_id(tokenizer, INKLING_END_MESSAGE)
    if sys_id is None or text_id is None or end_id is None:
        return ()
    unwrapped = _unwrap_hf_tokenizer(tokenizer)
    try:
        ids = unwrapped.encode(
            INKLING_THINKING_OFF_MARKER, add_special_tokens=False
        )
    except Exception:
        return ()
    seq = tuple(int(t) for t in ids)
    if len(seq) < 4 or seq[0] != sys_id or seq[1] != text_id or seq[-1] != end_id:
        return ()
    return seq


def constraint_spec_from_response_format(
    response_format: Any,
    tokenizer: Any | None = None,
) -> ConstraintSpec | None:
    """Parse/validate a request's ``response_format`` into a ConstraintSpec.

    Returns None when no constraint applies (absent or ``type: text``).
    Raises ResponseFormatError for anything the server cannot honestly
    enforce — the caller turns that into a 400.

    When a tokenizer is provided and its template family uses native
    thinking markers, the grammar accepts an optional leading thinking
    close (chat templates open ``<think>`` inside the generation prompt, so
    the model's reasoning must be allowed to finish before the document).
    """
    if response_format is None:
        return None
    if not isinstance(response_format, dict):
        raise ResponseFormatError(
            "response_format must be an object with a 'type' field"
        )
    format_type = response_format.get("type")
    if format_type not in SUPPORTED_RESPONSE_FORMAT_TYPES:
        raise ResponseFormatError(
            "unsupported response_format type "
            f"{format_type!r}; supported: {', '.join(SUPPORTED_RESPONSE_FORMAT_TYPES)}"
        )
    if format_type == "text":
        return None
    if not LLGUIDANCE_AVAILABLE:
        raise ResponseFormatError(
            llguidance_unavailable_message(f"response_format type {format_type!r}")
            + "; refusing to silently return unconstrained output"
        )
    if format_type == "json_object":
        schema = _JSON_OBJECT_SCHEMA
    else:
        wrapper = response_format.get("json_schema")
        if wrapper is None and isinstance(response_format.get("schema"), dict):
            # Lenient shape some clients send: {"type": "json_schema",
            # "schema": {...}} without the OpenAI wrapper object.
            schema = response_format["schema"]
        elif isinstance(wrapper, dict):
            schema = wrapper.get("schema")
        else:
            schema = None
        if not isinstance(schema, dict):
            raise ResponseFormatError(
                "response_format type 'json_schema' requires json_schema.schema "
                "to be a JSON Schema object"
            )
    schema_json = _grammar_schema_json(schema)
    think_start_id = (
        _single_token_id(tokenizer, THINK_START) if tokenizer is not None else None
    )
    think_end_id = (
        _single_token_id(tokenizer, THINK_END) if tokenizer is not None else None
    )
    if think_start_id is not None and think_end_id is not None:
        grammar = _cached_grammar_for_schema(schema_json, think_prelude=False)
        grammar_with_prelude = _cached_grammar_for_schema(
            schema_json, think_prelude=True
        )
        return ConstraintSpec(
            grammar=grammar,
            source_type=str(format_type),
            grammar_with_prelude=grammar_with_prelude,
            think_start_id=think_start_id,
            think_end_id=think_end_id,
        )
    inkling_markers = _inkling_channel_markers(tokenizer)
    if inkling_markers is not None:
        _, inkling_think_id, _, inkling_end_id = inkling_markers
        return ConstraintSpec(
            grammar=_cached_grammar_for_schema(
                schema_json, think_prelude=False, dialect="inkling"
            ),
            source_type=str(format_type),
            grammar_with_prelude=_cached_grammar_for_schema(
                schema_json, think_prelude=True, dialect="inkling"
            ),
            think_start_id=inkling_think_id,
            think_end_id=inkling_end_id,
            prelude_dialect="inkling",
            thinking_off_ids=_inkling_thinking_off_ids(tokenizer),
            grammar_open_think=_cached_grammar_for_schema(
                schema_json, think_prelude=True, dialect="inkling_open_think"
            ),
        )
    grammar = _cached_grammar_for_schema(schema_json, think_prelude=False)
    return ConstraintSpec(
        grammar=grammar,
        source_type=str(format_type),
        grammar_with_prelude=None,
        think_start_id=think_start_id,
        think_end_id=think_end_id,
    )


def _resolve_strict_tool_choice(
    functions: list[tuple[str, dict[str, Any]]],
    tool_choice: Any,
) -> tuple[str, bool, list[tuple[str, dict[str, Any]]]]:
    if tool_choice is None or tool_choice == "auto":
        return "auto", False, functions
    if tool_choice == "required":
        return "required", True, functions
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        fn = tool_choice.get("function")
        target = fn.get("name") if isinstance(fn, dict) else None
        if not isinstance(target, str) or not target.strip():
            raise ResponseFormatError("tool_choice function must specify a non-empty name")
        matched = [(name, schema) for name, schema in functions if name == target]
        if not matched:
            raise ResponseFormatError(
                f"tool_choice references undeclared tool {target!r}"
            )
        return f"function:{target}", True, matched
    raise ResponseFormatError(
        "strict tool calls support tool_choice 'auto', 'required', 'none', "
        f"or a named function tool; got {tool_choice!r}"
    )


def tool_call_constraint_spec(
    tools: Any,
    tool_choice: Any,
    tokenizer: Any,
) -> ConstraintSpec | None:
    """Build a strict tool-call ConstraintSpec from a request's tools.

    The grammar allows free text (and native thinking blocks) but forces any
    tool-call envelope the model opens to carry a declared tool name and
    schema-valid arguments. Returns None when no constraint applies
    (tool_choice "none", or no function tools declared). Raises
    ResponseFormatError for shapes strict mode cannot honestly enforce.
    """
    if isinstance(tool_choice, str) and tool_choice == "none":
        return None
    functions = _function_tools(tools)
    if not functions:
        return None
    normalized_choice, require_call, selected_functions = _resolve_strict_tool_choice(
        functions, tool_choice
    )
    if not LLGUIDANCE_AVAILABLE:
        raise ResponseFormatError(llguidance_unavailable_message("strict tool calls"))
    if (
        _single_token_id(tokenizer, TOOL_CALL_START) is None
        or _single_token_id(tokenizer, TOOL_CALL_END) is None
    ):
        raise ResponseFormatError(
            "strict tool calls require the chat template's tool-call markers "
            f"({TOOL_CALL_START} / {TOOL_CALL_END}) to be single special "
            "tokens; this model's template is not supported yet"
        )
    include_think = (
        _single_token_id(tokenizer, THINK_START) is not None
        and _single_token_id(tokenizer, THINK_END) is not None
    )
    call_format = tool_call_format(tokenizer)
    # Key order inside each tool schema is part of its grammar (see
    # _grammar_schema_json), so the key keeps it rather than sorting it away.
    cache_key = "structtool:" + json.dumps(
        {
            "functions": [[name, schema] for name, schema in selected_functions],
            "tool_choice": normalized_choice,
            "think": include_think,
            "format": call_format,
            "pmax": _think_prelude_max_chars() if include_think else 0,
            "llg": LLGUIDANCE_VERSION,
            "json_options": _json_compile_options(),
        },
        separators=(",", ":"),
    )
    with _CACHE_LOCK:
        cached = _GRAMMAR_CACHE.get(cache_key)
        if cached is not None:
            _GRAMMAR_CACHE.move_to_end(cache_key)
            return ConstraintSpec(
                grammar=cached,
                source_type="tool_call_strict",
                tool_call_format=call_format,
            )
    if call_format == TOOL_CALL_FORMAT_QWEN_XML:
        grammar = _tool_call_xml_lark_grammar(
            selected_functions,
            include_think=include_think,
            require_call=require_call,
        )
    else:
        grammar = _tool_call_lark_grammar(
            selected_functions,
            include_think=include_think,
            require_call=require_call,
        )
    err = _llg.LLMatcher.validate_grammar(grammar)
    if err:
        raise ResponseFormatError(f"unsupported tool schema: {err}")
    with _CACHE_LOCK:
        _GRAMMAR_CACHE[cache_key] = grammar
        while len(_GRAMMAR_CACHE) > _GRAMMAR_CACHE_MAX:
            _GRAMMAR_CACHE.popitem(last=False)
    return ConstraintSpec(
        grammar=grammar,
        source_type="tool_call_strict",
        tool_call_format=call_format,
    )


def _function_tools(tools: Any) -> list[tuple[str, dict[str, Any]]]:
    if not isinstance(tools, list):
        return []
    functions: list[tuple[str, dict[str, Any]]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            raise ResponseFormatError("each tool must be an object")
        function = tool.get("function") if tool.get("type") == "function" else None
        if function is None and "name" in tool:
            function = tool
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise ResponseFormatError("each function tool must declare a name")
        parameters = function.get("parameters")
        if parameters is None:
            parameters = {"type": "object"}
        if not isinstance(parameters, dict):
            raise ResponseFormatError(
                f"tool {name!r} parameters must be a JSON Schema object"
            )
        functions.append((name, parameters))
    return functions


def _lark_string(text: str) -> str:
    """A lark string literal; JSON escaping is a valid subset."""
    return json.dumps(text)


_THINK_PRELUDE_DEFAULT_MAX_CHARS = 4000

def _think_prelude_max_chars() -> int:
    """Character cap on the reasoning segment that precedes constrained output.

    The think prelude exists because Qwen-style templates open ``<think>`` inside
    the generation prompt, so generation starts mid-reasoning and the grammar must
    allow the model back out (see #186). That prelude was unbounded free text, which
    makes one failure mode *legal*: a model that never emits ``</think>`` stays inside
    the prelude and fills ``max_tokens`` with prose, returning no document at all.
    Reported symptom on the tool-call side in #196 ("the content channel fills with
    the model's reasoning narration ... until finish: length, no tool call emitted").

    Bounding the prelude regex makes the grammar itself force the close. Because the
    bound is carried by the sampling-time token mask rather than by scheduler state,
    it cannot go stale under speculative decoding.

    ``MTPLX_THINK_PRELUDE_MAX_CHARS=0`` restores the previous unbounded behaviour.
    """
    raw = os.environ.get("MTPLX_THINK_PRELUDE_MAX_CHARS")
    if raw is None or raw.strip() == "":
        return _THINK_PRELUDE_DEFAULT_MAX_CHARS
    try:
        value = int(raw)
    except ValueError:
        return _THINK_PRELUDE_DEFAULT_MAX_CHARS
    return value if value > 0 else 0


def _prelude_terminal(max_chars: int) -> str:
    """The prelude's own terminal, so bounding it never touches tail/free text."""
    if max_chars <= 0:
        return "PRELUDE_TEXT: /(.|\\n)*/\n"
    return f"PRELUDE_TEXT: /(.|\\n){{0,{max_chars}}}/\n"


def _wrap_tool_call_segments(
    call_alternatives: list[str],
    *,
    include_think: bool,
    require_call: bool,
    extra_terminals: str = "",
    extra_rules: str = "",
) -> str:
    # The optional prelude closes a thinking block the chat template opened
    # inside the generation prompt (Qwen renders `<|im_start|>assistant\n
    # <think>\n`, so generation begins mid-think and must be allowed out).
    prelude = "prelude: PRELUDE_TEXT </think>\n" if include_think else ""
    prelude_terminal = (
        _prelude_terminal(_think_prelude_max_chars()) if include_think else ""
    )
    if require_call:
        call_seg = "call_seg: " + "\n        | ".join(call_alternatives) + "\n"
        if include_think:
            think_seg = "think_seg: TAG_TEXT <think> TAG_TEXT </think>\n"
            seg = "seg: call_seg | think_seg\n"
            start = "start: prelude? (think_seg)* call_seg (seg)* tail\n"
        else:
            think_seg = ""
            seg = "seg: call_seg\n"
            start = "start: call_seg (seg)* tail\n"
        seg_block = f"{call_seg}{think_seg}{seg}"
    else:
        alternatives = list(call_alternatives)
        if include_think:
            alternatives.append("TAG_TEXT <think> TAG_TEXT </think>")
        seg_block = "seg: " + "\n   | ".join(alternatives) + "\n"
        start = "start: prelude? (seg)* tail\n" if include_think else "start: (seg)* tail\n"
    return (
        "%llguidance {}\n"
        f"{start}"
        f"{prelude}"
        "tail: TAG_TEXT\n"
        "TAG_TEXT: /(.|\\n)*/\n"
        f"{prelude_terminal}"
        f"{extra_terminals}"
        f"{seg_block}"
        f"{extra_rules}"
    )


def _tool_call_lark_grammar(
    functions: list[tuple[str, dict[str, Any]]],
    *,
    include_think: bool,
    require_call: bool = False,
) -> str:
    """Free text + forced tool-call envelopes as a lark grammar.

    Special tokens must appear at the rule level (llguidance rejects them
    inside terminals), and the closing marker must be a bare special-token
    reference. Inside a quoted string it would match bytes the special
    token never produces.
    """
    call_alternatives = []
    for name, schema in functions:
        name_inner = json.dumps(name)[1:-1]
        head = f'\n{{"name": "{name_inner}", "arguments": '
        call_alternatives.append(
            f"TAG_TEXT <tool_call> {_lark_string(head)} %json "
            f"{_grammar_schema_json(schema)} {_lark_string('}')} "
            f"{_lark_string(chr(10))} </tool_call>"
        )
    return _wrap_tool_call_segments(
        call_alternatives,
        include_think=include_think,
        require_call=require_call,
    )


# A raw string parameter value plus the template's closing "\n</parameter>\n".
# The lexeme holds the delimiter, so it ends at the first "\n</parameter>":
# the value itself can never contain that text (no lexer backtracking is
# needed, and no max_tokens/stop options that would break MTP rollback).
_XML_STRVAL_TERMINAL = (
    "XML_STRVAL: /(?s:.*)\\n<\\/parameter>\\n/"
    " & ~/(?s:.*)\\n<\\/parameter>(?s:.){2,}/\n"
)
# A parameter key (the server's XML tool-call parser reads
# "<parameter=([^>\\s]+)>"). A tool's undeclared keys are this minus the ones it
# declares, so a declared parameter never passes as a raw undeclared one.
_XML_KEY = "/[^>\\s]+/"
# Name under which a %json subschema carries a copy of the tool's root
# parameters schema, so "#/..." refs outside $defs/definitions still resolve.
_XML_ROOT_DEF = "__mtplx_tool_root"
# Keywords whose values are data, not subschemas: a "$ref" key in them is
# not a reference.
_XML_DATA_KEYWORDS = frozenset({"const", "enum", "default", "examples"})
_XML_JSON_TYPES: tuple[tuple[type, str], ...] = (
    (bool, "boolean"),
    (str, "string"),
    (int, "integer"),
    (float, "number"),
    (dict, "object"),
    (list, "array"),
)


def _xml_json_type(value: Any) -> str:
    if value is None:
        return "null"
    for py_type, name in _XML_JSON_TYPES:
        if isinstance(value, py_type):
            return name
    return "unknown"


def _xml_resolve_ref(ref: Any, root: dict[str, Any]) -> Any:
    """The target of a local JSON pointer ref ("#" or "#/...") in ``root``.

    Returns None when the ref is not local or does not resolve.
    """
    if not isinstance(ref, str) or not (ref == "#" or ref.startswith("#/")):
        return None
    node: Any = root
    for part in ref[2:].split("/") if ref != "#" else []:
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return None
    return node


def _xml_schema_types(
    schema: Any,
    root: dict[str, Any],
    seen: frozenset[str] = frozenset(),
) -> set[str] | None:
    """The JSON types a parameter schema can admit, or None when unknown.

    Only used to decide whether the template writes the value raw (a
    string) or as JSON. The result is a superset: ``type`` and the
    ``anyOf``/``oneOf``/``allOf`` branches are united, not intersected, so a
    string is never missed. None means "anything" (no type keyword, ``{}``,
    ``true``, an unresolvable or cyclic ``$ref``). Local ``$ref`` pointers
    resolve against ``root``, the tool's parameters schema. A keyword with
    the wrong JSON shape raises ResponseFormatError (a 400, as on the JSON
    path) instead of a TypeError.
    """
    if not isinstance(schema, dict):
        return None
    known = False
    types: set[str] = set()
    ref = schema.get("$ref")
    if ref is not None:
        if not isinstance(ref, str):
            raise ResponseFormatError("unsupported tool schema: '$ref' must be a string")
        target = _xml_resolve_ref(ref, root)
        if target is None or ref in seen:
            return None
        sub_types = _xml_schema_types(target, root, seen | {ref})
        if sub_types is None:
            return None
        known = True
        types |= sub_types
    raw = schema.get("type")
    if raw is not None:
        if isinstance(raw, str):
            types.add(raw)
        elif isinstance(raw, list) and all(isinstance(t, str) for t in raw):
            types.update(raw)
        else:
            raise ResponseFormatError(
                "unsupported tool schema: 'type' must be a string or a list of strings"
            )
        known = True
    for key in ("enum", "const"):
        if key not in schema:
            continue
        values = schema[key] if key == "enum" else [schema[key]]
        if not isinstance(values, list):
            raise ResponseFormatError("unsupported tool schema: 'enum' must be an array")
        types.update(_xml_json_type(v) for v in values)
        known = True
    for key in ("anyOf", "oneOf", "allOf"):
        if key not in schema:
            continue
        branches = schema[key]
        if not isinstance(branches, list):
            raise ResponseFormatError(f"unsupported tool schema: '{key}' must be an array")
        for branch in branches:
            sub_types = _xml_schema_types(branch, root, seen)
            if sub_types is None:
                if key != "allOf":
                    return None
                continue
            types |= sub_types
            known = True
    return types if known else None


def _xml_rewrite_refs(node: Any) -> Any:
    """``node`` with each "#/..." ref outside $defs/definitions moved under
    the embedded root copy (see _XML_ROOT_DEF)."""
    if isinstance(node, list):
        return [_xml_rewrite_refs(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "$ref" and isinstance(value, str):
            if value == "#":
                value = f"#/$defs/{_XML_ROOT_DEF}"
            elif value.startswith("#/") and not value.startswith(
                ("#/$defs/", "#/definitions/")
            ):
                value = f"#/$defs/{_XML_ROOT_DEF}/{value[2:]}"
            out[key] = value
        elif key in _XML_DATA_KEYWORDS:
            out[key] = value
        else:
            out[key] = _xml_rewrite_refs(value)
    return out


def _xml_needs_root(node: Any) -> bool:
    if isinstance(node, list):
        return any(_xml_needs_root(item) for item in node)
    if not isinstance(node, dict):
        return False
    for key, value in node.items():
        if key == "$ref" and isinstance(value, str):
            if value == "#" or (
                value.startswith("#/")
                and not value.startswith(("#/$defs/", "#/definitions/"))
            ):
                return True
        elif key not in _XML_DATA_KEYWORDS and _xml_needs_root(value):
            return True
    return False


def _xml_json_subschema(sub: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    """``sub`` as a standalone schema with the root context it needs.

    A %json block compiles ``sub`` on its own, so it gets the root's
    ``$defs``/``definitions`` (local refs keep working) and the root's
    ``x-guidance`` (the JSON path applies it to the whole call). A ref into
    the root outside those (for example "#/properties/a") is rewritten to a
    copy of the root embedded under ``$defs``.
    """
    sub = dict(sub)
    for defs_key in ("$defs", "definitions"):
        if defs_key in root:
            root_defs = root[defs_key]
            if defs_key not in sub:
                sub[defs_key] = root_defs
            elif isinstance(root_defs, dict) and isinstance(sub[defs_key], dict):
                sub[defs_key] = {**root_defs, **sub[defs_key]}
    if "x-guidance" in root:
        root_options = root["x-guidance"]
        if not isinstance(root_options, dict):
            raise ResponseFormatError("JSON Schema 'x-guidance' must be an object")
        sub_options = sub.get("x-guidance", {})
        if isinstance(sub_options, dict):
            sub["x-guidance"] = {**root_options, **sub_options}
    if _xml_needs_root(sub):
        root_copy = {k: v for k, v in root.items() if k != "x-guidance"}
        sub = _xml_rewrite_refs(sub)
        defs = sub.get("$defs")
        defs = dict(defs) if isinstance(defs, dict) else {}
        defs[_XML_ROOT_DEF] = _xml_rewrite_refs(root_copy)
        sub["$defs"] = defs
    return sub


def _xml_value_expr(sub: Any, root: dict[str, Any]) -> str:
    """The grammar for one parameter value, closing delimiter included.

    The template writes a string raw and anything else as JSON. So a value
    whose schema could be a string (or whose type is unknown: no type,
    ``{}``, a key in ``required`` with no ``properties`` entry, an enum or
    const with a string member next to other types) takes the raw
    XML_STRVAL, which also accepts every JSON text. An all-string enum or a
    string const is a closed set of literals. Only a schema that cannot be
    a string is compiled as %json.
    """
    close = _lark_string("\n</parameter>\n")
    target = sub
    seen: set[str] = set()
    while (
        isinstance(target, dict)
        and "enum" not in target
        and "const" not in target
        and isinstance(target.get("$ref"), str)
    ):
        ref = target["$ref"]
        resolved = _xml_resolve_ref(ref, root)
        if ref in seen or not isinstance(resolved, dict):
            break
        seen.add(ref)
        target = resolved
    if isinstance(target, dict):
        enum = target.get("enum")
        if "const" in target:
            enum = [target["const"]]
        if isinstance(enum, list) and enum and all(isinstance(v, str) for v in enum):
            options = " | ".join(_lark_string(v) for v in enum)
            return f"({options}) {close}"
    types = _xml_schema_types(sub, root)
    if types is None or "string" in types or "unknown" in types:
        return "XML_STRVAL"
    if not isinstance(sub, dict):
        return "XML_STRVAL"
    return f"%json {_grammar_schema_json(_xml_json_subschema(sub, root))} {close}"


def _xml_check_name(kind: str, text: str) -> None:
    """Reject a name the XML parser cannot split back out ("[^>\\s]+")."""
    if not text or any(ch == ">" or ch.isspace() for ch in text):
        raise ResponseFormatError(
            f"unsupported tool schema: {kind} {text!r} has '>' or whitespace, "
            "which the Qwen XML tool-call format cannot carry"
        )


def _tool_call_xml_lark_grammar(
    functions: list[tuple[str, dict[str, Any]]],
    *,
    include_think: bool,
    require_call: bool = False,
) -> str:
    """Free text + forced Qwen3-Coder XML tool calls as a lark grammar.

    Same outer structure as ``_tool_call_lark_grammar`` (prelude, think
    segments, free tail). The body is fixed to the declared tool names.
    Required parameters are forced, in schema order. Optional ones can be
    skipped or come at any point, and keep their type there. Unless
    ``additionalProperties`` is ``false``, undeclared parameters (raw values)
    can follow the required ones.
    """
    rules: list[str] = []
    terminals = [_XML_STRVAL_TERMINAL]
    call_alternatives = []
    for index, (name, schema) in enumerate(functions):
        _xml_check_name("tool name", name)
        if not isinstance(schema.get("x-guidance", {}), dict):
            # Same 400 as the JSON path, which compiles the root schema.
            raise ResponseFormatError("JSON Schema 'x-guidance' must be an object")
        properties = schema.get("properties")
        properties = properties if isinstance(properties, dict) else {}
        required = schema.get("required")
        required = (
            [k for k in required if isinstance(k, str)] if isinstance(required, list) else []
        )
        required_set = set(required)
        keys = list(properties) + list(dict.fromkeys(k for k in required if k not in properties))
        forced: list[str] = []
        optional: list[str] = []
        for p_index, key in enumerate(keys):
            _xml_check_name("parameter key", key)
            rule = f"c{index}_p{p_index}"
            rules.append(
                f"{rule}: {_lark_string('<parameter=')} "
                f"{_lark_string(key + '>' + chr(10))} "
                f"{_xml_value_expr(properties.get(key, {}), schema)}"
            )
            (forced if key in required_set else optional).append(rule)
        anywhere = f"({' | '.join(optional)})*" if optional else ""
        parts = [_lark_string(f"\n<function={name}>\n")]
        for rule in forced:
            parts += [anywhere, rule]
        if schema.get("additionalProperties") is not False:
            declared = " | ".join(_lark_string(key) for key in keys)
            terminals.append(
                f"XML_KEY_{index}: {_XML_KEY}" + (f" & ~({declared})" if keys else "") + "\n"
            )
            rules.append(
                f"c{index}_x: {_lark_string('<parameter=')} XML_KEY_{index} "
                f"{_lark_string('>' + chr(10))} XML_STRVAL"
            )
            anywhere = f"({' | '.join([*optional, f'c{index}_x'])})*"
        parts += [anywhere, _lark_string("</function>\n")]
        rules.append(f"c{index}: " + " ".join(parts))
        call_alternatives.append(f"TAG_TEXT <tool_call> c{index} </tool_call>")
    return _wrap_tool_call_segments(
        call_alternatives,
        include_think=include_think,
        require_call=require_call,
        extra_terminals="".join(terminals),
        extra_rules="".join(rule + "\n" for rule in rules),
    )


def _single_token_id(tokenizer: Any, text: str) -> int | None:
    unwrapped = _unwrap_hf_tokenizer(tokenizer)
    try:
        ids = unwrapped.encode(text, add_special_tokens=False)
    except Exception:
        return None
    return int(ids[0]) if len(ids) == 1 else None


# llguidance's built-in LLParserLimits.max_lexer_states is 250,000, which long
# thinking preludes before a JSON schema cross at ~53,700 characters, stopping
# constrained decoding silently (#716). Lexer states allocate lazily as prefixes
# are visited, so raising the shipping default costs zero memory on normal
# generations while unblocking long reasoning preludes.
_DEFAULT_MAX_LEXER_STATES = 2_000_000


def _max_lexer_states() -> int:
    """Configured llguidance lexer-state cap (``MTPLX_MAX_LEXER_STATES``).

    Unset, empty, non-positive, or non-integer values keep the shipping
    default (``_DEFAULT_MAX_LEXER_STATES``); a positive integer overrides it.
    """
    raw = (os.environ.get("MTPLX_MAX_LEXER_STATES") or "").strip()
    if not raw:
        return _DEFAULT_MAX_LEXER_STATES
    try:
        value = int(raw)
    except ValueError:
        return _DEFAULT_MAX_LEXER_STATES
    return value if value > 0 else _DEFAULT_MAX_LEXER_STATES


def _llguidance_parser_limits() -> Any | None:
    """llguidance parser limits carrying the configured ``max_lexer_states``."""
    if _llg is None or not hasattr(_llg, "LLParserLimits"):
        return None
    return _llg.LLParserLimits(max_lexer_states=_max_lexer_states())


class GrammarConstraint:
    """Per-generation matcher state: mask logits rows, advance per token.

    The llguidance tokenizer wrap needs the model's logits width (which can
    exceed the tokenizer vocab on padded lm_heads), so binding is deferred to
    the first ``mask_logits_row`` call, where the row's shape provides it.
    Tokens beyond the tokenizer vocab are always masked out.
    """

    def __init__(self, grammar: str, tokenizer: Any):
        self._grammar = grammar
        self._tokenizer = tokenizer
        self._matcher: Any | None = None
        self._bitmask: Any | None = None
        self._max_lexer_states: int | None = None
        self._logged_error = False
        self.masked_steps = 0
        self.mask_time_s = 0.0

    def _check_matcher_error(self) -> None:
        if self._logged_error or self._matcher is None:
            return
        err = self._matcher.get_error()
        if not err:
            return
        self._logged_error = True
        text = str(err)
        headline = text.splitlines()[0] if text else text
        if "too many states" in text or "LexerTooComplex" in text:
            _log.warning(
                "constrained decoding stopped after hitting llguidance "
                "max_lexer_states=%s (%s); raise MTPLX_MAX_LEXER_STATES to "
                "allow longer preludes or larger grammars",
                self._max_lexer_states,
                headline,
            )
        else:
            _log.warning(
                "constrained decoding matcher stopped with error: %s",
                headline,
            )

    def _bind(self, n_vocab: int) -> None:
        ll_tokenizer = _cached_ll_tokenizer(self._tokenizer, n_vocab)
        self._max_lexer_states = _max_lexer_states()
        limits = _llguidance_parser_limits()
        matcher = (
            _llg.LLMatcher(ll_tokenizer, self._grammar, limits=limits)
            if limits is not None
            else _llg.LLMatcher(ll_tokenizer, self._grammar)
        )
        err = matcher.get_error()
        if err:
            raise ResponseFormatError(f"response_format grammar rejected: {err}")
        self._matcher = matcher
        self._bitmask = _llg_mlx.allocate_token_bitmask(1, n_vocab)

    def mask_logits_row(
        self, row: Any, *, prefix: list[int] | tuple[int, ...] = ()
    ) -> Any:
        """Return a masked copy of a 1-D logits row (mx.array).

        The mask is the grammar's at the current step or, with ``prefix``, at
        the step after those tokens (the bonus row that follows accepted
        drafts). ``row`` itself is left raw: a row that outlives this request
        (the next cycle's row, the session bank's final state) must never
        carry its grammar. The matcher ends where it started.
        """
        if self._matcher is None:
            self._bind(int(row.shape[-1]))
        if self._matcher.is_stopped():
            self._check_matcher_error()
            return row
        prefix = [int(t) for t in prefix]
        if prefix and self._matcher.validate_tokens(prefix) != len(prefix):
            return row
        started = time.perf_counter()
        if prefix and not self._matcher.consume_tokens(prefix):
            raise RuntimeError(
                f"constrained decoding desync on a mask prefix: {self._matcher.get_error()}"
            )
        try:
            _llg_mlx.fill_next_token_bitmask(self._matcher, self._bitmask)
            self._check_matcher_error()
        finally:
            if prefix and not self._matcher.rollback(len(prefix)):
                raise RuntimeError("constrained decoding could not roll back a mask prefix")
        masked = _llg_mlx.apply_token_bitmask(row.reshape(1, -1), self._bitmask)
        self.mask_time_s += time.perf_counter() - started
        self.masked_steps += 1
        return masked.reshape(row.shape)

    def allowed(self, n_vocab: int) -> Any:
        """The tokens legal next, one bit each (NumPy, ``uint32``). All of them once the grammar has ended."""
        if self._matcher is None:
            self._bind(n_vocab)
        started = time.perf_counter()
        bits = self._bitmask[0].view("uint32")
        if self._matcher.is_stopped():
            bits.fill(0xFFFFFFFF)
        else:
            _llg_mlx.fill_next_token_bitmask(self._matcher, self._bitmask)
        self._check_matcher_error()
        self.mask_time_s += time.perf_counter() - started
        self.masked_steps += 1
        return bits

    def mask_window_logits(self, logits: Any, window_tokens: list[int]) -> Any:
        """Return a copy of a speculative window's rows, each masked at its own
        grammar position.

        ``logits`` is ``(1, T, V)``: row ``j`` scores the token after the
        committed stream and ``window_tokens[:j]``. Every row up to the
        grammar-legal prefix of the window gets exactly the mask
        ``mask_logits_row`` computes at that position, so a verify window
        accepts, corrects and samples from the same masked law the AR lane
        samples each step from. Rows past an illegal window token are copied
        as they are: the row before them gives that token zero probability, so
        no window commits past it. ``logits`` itself is left raw (see
        ``mask_logits_row``); use the copy only to verify and sample. The
        matcher ends where it started (llguidance advances through the window
        and rolls back).
        """
        import mlx.core as mx

        if self._matcher is None:
            self._bind(int(logits.shape[-1]))
        if self._matcher.is_stopped():
            self._check_matcher_error()
            return logits
        started = time.perf_counter()
        rows = int(logits.shape[1])
        drafts = [int(t) for t in window_tokens[: max(0, rows - 1)]]
        # One mask row per window position; rows llguidance does not reach
        # (past an illegal token, or after the document ends) stay all-legal.
        bitmask = _llg_mlx.allocate_token_bitmask(len(drafts) + 1, int(logits.shape[-1]))
        self._matcher.unsafe_compute_mask_ptr_with_draft_token(
            bitmask.ctypes.data, bitmask.shape[1] * bitmask.itemsize, drafts
        )
        self._check_matcher_error()
        head = _llg_mlx.apply_token_bitmask(logits[0, : len(drafts) + 1, :], bitmask)
        masked = (
            mx.concatenate([head[None], logits[:, len(drafts) + 1 :, :]], axis=1)
            if len(drafts) + 1 < rows
            else head[None]
        )
        self.mask_time_s += time.perf_counter() - started
        self.masked_steps += len(drafts) + 1
        return masked

    def advance(self, token_id: int) -> None:
        if self._matcher is None:
            return
        if self._matcher.is_stopped():
            self._check_matcher_error()
            return
        self._matcher.consume_token(int(token_id))
        err = self._matcher.get_error()
        if err:
            self._check_matcher_error()
            # A committed token the grammar rejects means the decode loop
            # desynced from the matcher — fail loudly rather than stream
            # unconstrained output labeled as completed.
            raise RuntimeError(
                f"constrained decoding desync on token {int(token_id)}: {err}"
            )

    def advance_many(self, token_ids: list[int]) -> None:
        for token_id in token_ids:
            self.advance(token_id)

    def validate_prefix(self, token_ids: list[int]) -> int:
        """How many of token_ids extend the current state legally (no mutation).

        Speculative windows get clamped to this prefix; the matcher itself
        only ever advances through tokens that were actually committed.
        """
        if not token_ids:
            return 0
        if self._matcher is None or self._matcher.is_stopped():
            return 0
        return int(self._matcher.validate_tokens([int(t) for t in token_ids]))

    @property
    def stopped(self) -> bool:
        return self._matcher is not None and bool(self._matcher.is_stopped())

    @property
    def completed(self) -> bool:
        """True when the emitted text is a complete document per the grammar."""
        if self._matcher is None or self._matcher.get_error():
            return False
        return bool(self._matcher.is_accepting() or self._matcher.is_stopped())


def allowed_next(grammars: list[Any], n_vocab: int) -> Any | None:
    """``[len(grammars), words]`` bits for a round of several streams, None for a stream without
    a grammar. None when no stream has one."""
    if not any(grammar is not None for grammar in grammars):
        return None
    import numpy as np

    bits = np.full((len(grammars), (n_vocab + 31) // 32), 0xFFFFFFFF, dtype=np.uint32)
    for row, grammar in zip(bits, grammars):
        if grammar is not None:
            row[:] = grammar.allowed(n_vocab)
    return bits


# --- caches ---------------------------------------------------------------
#
# A compiled grammar is schema- and engine-version-specific (key order
# included: two schemas that differ only in property order are different
# grammars); the LLTokenizer wrap is tokenizer-object- and vocab-width-specific.
# Both caches hold strong references (the server keeps one tokenizer for its
# lifetime) and are bounded, so id() reuse after GC cannot alias a live entry.

_GRAMMAR_CACHE: OrderedDict[str, str] = OrderedDict()
_GRAMMAR_CACHE_MAX = 64
_TOKENIZER_CACHE: OrderedDict[tuple[int, int], tuple[Any, Any]] = OrderedDict()
_TOKENIZER_CACHE_MAX = 4
_CACHE_LOCK = threading.Lock()


def _cached_grammar_for_schema(
    schema_json: str, *, think_prelude: bool = False, dialect: str = "default"
) -> str:
    prelude_max = _think_prelude_max_chars() if think_prelude else 0
    key = (
        f"{LLGUIDANCE_VERSION}:dialect={dialect}:think={int(think_prelude)}"
        f":pmax={prelude_max}:{schema_json}"
    )
    with _CACHE_LOCK:
        cached = _GRAMMAR_CACHE.get(key)
        if cached is not None:
            _GRAMMAR_CACHE.move_to_end(key)
            return cached
    try:
        if dialect == "inkling":
            if think_prelude:
                grammar = (
                    "%llguidance {}\n"
                    f"start: prelude? {INKLING_MESSAGE_MODEL} {INKLING_CONTENT_TEXT} doc {INKLING_END_MESSAGE}\n"
                    f"prelude: {INKLING_MESSAGE_MODEL} {INKLING_CONTENT_THINKING} PRELUDE_TEXT {INKLING_END_MESSAGE}\n"
                    f"{_prelude_terminal(prelude_max)}"
                    f"doc: %json {schema_json}\n"
                )
            else:
                grammar = (
                    "%llguidance {}\n"
                    f"start: {INKLING_MESSAGE_MODEL} {INKLING_CONTENT_TEXT} doc {INKLING_END_MESSAGE}\n"
                    f"doc: %json {schema_json}\n"
                )
        elif dialect == "inkling_open_think":
            grammar = (
                "%llguidance {}\n"
                f"start: PRELUDE_TEXT {INKLING_END_MESSAGE} {INKLING_MESSAGE_MODEL} {INKLING_CONTENT_TEXT} doc {INKLING_END_MESSAGE}\n"
                f"{_prelude_terminal(prelude_max)}"
                f"doc: %json {schema_json}\n"
            )
        elif think_prelude:
            grammar = (
                "%llguidance {}\n"
                "start: prelude? doc\n"
                "prelude: PRELUDE_TEXT </think>\n"
                f"{_prelude_terminal(prelude_max)}"
                f"doc: %json {schema_json}\n"
            )
        else:
            grammar = _llg.LLMatcher.grammar_from_json_schema(schema_json)
    except Exception as exc:
        raise ResponseFormatError(f"unsupported JSON Schema: {exc}") from exc
    err = _llg.LLMatcher.validate_grammar(grammar)
    if err:
        raise ResponseFormatError(f"unsupported JSON Schema: {err}")
    with _CACHE_LOCK:
        _GRAMMAR_CACHE[key] = grammar
        while len(_GRAMMAR_CACHE) > _GRAMMAR_CACHE_MAX:
            _GRAMMAR_CACHE.popitem(last=False)
    return grammar


def _unwrap_hf_tokenizer(tokenizer: Any) -> Any:
    """Return the underlying fast tokenizer llguidance requires.

    The runtime hands us mlx_lm's TokenizerWrapper, which delegates
    attribute access to the fast tokenizer it holds but fails llguidance's
    strict isinstance check; unwrap it when present.
    """
    import transformers

    if isinstance(tokenizer, transformers.PreTrainedTokenizerFast):
        return tokenizer
    inner = getattr(tokenizer, "_tokenizer", None)
    if inner is not None and isinstance(inner, transformers.PreTrainedTokenizerFast):
        return inner
    return tokenizer


def require_response_format_tokenizer(tokenizer: Any) -> None:
    """Refuse response_format when llguidance cannot read this tokenizer.

    llguidance.hf accepts only fast tokenizers. The matcher is built at the
    first mask, so without this check the request fails late: as HTTP 500, or
    as an error inside a stream that has already started.
    Unwraps exactly as _cached_ll_tokenizer does, so the two cannot disagree.
    """
    import transformers

    if isinstance(
        _unwrap_hf_tokenizer(tokenizer), transformers.PreTrainedTokenizerFast
    ):
        return
    raise ResponseFormatError(
        "response_format is not supported with this model's tokenizer: "
        "constrained decoding requires a Hugging Face fast tokenizer"
    )


def _cached_ll_tokenizer(tokenizer: Any, n_vocab: int) -> Any:
    tokenizer = _unwrap_hf_tokenizer(tokenizer)
    key = (id(tokenizer), int(n_vocab))
    with _CACHE_LOCK:
        entry = _TOKENIZER_CACHE.get(key)
        if entry is not None and entry[0] is tokenizer:
            _TOKENIZER_CACHE.move_to_end(key)
            return entry[1]
    ll_tokenizer = _llg_hf.from_tokenizer(tokenizer, n_vocab=int(n_vocab))
    with _CACHE_LOCK:
        _TOKENIZER_CACHE[key] = (tokenizer, ll_tokenizer)
        while len(_TOKENIZER_CACHE) > _TOKENIZER_CACHE_MAX:
            _TOKENIZER_CACHE.popitem(last=False)
    return ll_tokenizer
