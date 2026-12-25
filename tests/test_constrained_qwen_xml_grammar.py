"""Qwen3-Coder XML strict tool-call grammar, tool_choice='required', and named tools.

These tests build strict tool grammars via ``mtplx.constrained`` and run them
in ``llguidance`` with a byte-level stand-in tokenizer (one token per byte,
plus the special tokens the grammar names), so every test executes on CPU
without any model download or skips.
"""

from __future__ import annotations

import json

import llguidance as llg
import pytest

from mtplx import constrained
from mtplx.constrained import (
    TOOL_CALL_FORMAT_JSON,
    TOOL_CALL_FORMAT_QWEN_XML,
    ResponseFormatError,
    _llguidance_parser_limits,
    _tool_call_lark_grammar,
    _tool_call_xml_lark_grammar,
    tool_call_constraint_spec,
    tool_call_format,
)

_SPECIAL = ("<tool_call>", "</tool_call>", "<think>", "</think>", "<eos>")
_EOS_ID = 256 + _SPECIAL.index("<eos>")


class _ByteTokenizer:
    """One token per byte, then the special tokens (0xFF + name)."""

    eos_token_id = _EOS_ID
    bos_token_id = None
    tokens = [bytes([i]) for i in range(256)] + [b"\xff" + s.encode() for s in _SPECIAL]
    special_token_ids = list(range(256, 256 + len(_SPECIAL)))

    def __call__(self, text):
        return list(text) if isinstance(text, bytes) else list(text.encode())


_LLTOK = llg.LLTokenizer(llg.TokenizerWrapper(_ByteTokenizer()))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("MTPLX_THINK_PRELUDE_MAX_CHARS", raising=False)


def _ids(text):
    out = []
    i = 0
    while i < len(text):
        for k, special in enumerate(_SPECIAL):
            if text.startswith(special, i):
                out.append(256 + k)
                i += len(special)
                break
        else:
            out.extend(text[i].encode())
            i += 1
    return out


def _grammar(params, name="f"):
    grammar = _tool_call_xml_lark_grammar([(name, params)], include_think=True)
    assert llg.LLMatcher.validate_grammar(grammar) == "", grammar
    return grammar


def _legal(grammar, text):
    """(legal prefix length in tokens, total tokens)."""
    ids = _ids(text)
    matcher = llg.LLMatcher(_LLTOK, grammar)
    assert not matcher.is_error(), matcher.get_error()
    return matcher.validate_tokens(ids), len(ids)


def _accepts_full(grammar: str, text: str) -> bool:
    """True when ``text`` is a complete legal generation (accepts EOS)."""
    matcher = llg.LLMatcher(_LLTOK, grammar, limits=_llguidance_parser_limits())
    assert not matcher.is_error(), matcher.get_error()
    ids = _ids(text)
    if matcher.validate_tokens(ids) != len(ids):
        return False
    assert matcher.consume_tokens(ids)
    return bool(matcher.is_accepting()) and matcher.validate_tokens([_EOS_ID]) == 1


def _value(value):
    """The template's text for one value: raw string, else tojson."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _call(args, name="f"):
    body = "".join(
        f"<parameter={k}>\n{_value(v)}\n</parameter>\n" for k, v in args.items()
    )
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def _accepts(params, args, name="f"):
    legal, total = _legal(_grammar(params, name), _call(args, name))
    return legal == total


def _rejects(params, good, bad, name="f"):
    """``good`` is a legal prefix and ``good + bad`` dies inside ``bad``."""
    grammar = _grammar(params, name)
    legal, total = _legal(grammar, good)
    assert legal == total, good
    legal, total = _legal(grammar, good + bad)
    return total > legal >= len(_ids(good))


def test_byte_tokenizer_sanity():
    grammar = _grammar({"type": "object", "properties": {"s": {"type": "string"}}})
    legal, total = _legal(grammar, "plan</think>\n\nok" + _call({"s": "x"}) + "\nDone.")
    assert legal == total
    assert _accepts({"type": "object", "properties": {"s": {"type": "string"}}}, {"s": ""})
    assert _rejects({"type": "object"}, "<tool_call>\n<function=", "g>\n")


# --- open objects take any parameters ----------------------------------------


@pytest.mark.parametrize(
    "params",
    [
        pytest.param({"type": "object"}, id="type-object"),
        pytest.param({}, id="empty"),
        pytest.param({"type": "object", "properties": {}}, id="empty-properties"),
        pytest.param(
            {"type": "object", "additionalProperties": {"type": "string"}},
            id="additional-schema",
        ),
        pytest.param({"type": "object", "additionalProperties": True}, id="additional-true"),
    ],
)
def test_open_schema_takes_generic_parameters(params):
    assert _accepts(params, {})
    assert _accepts(params, {"k": "v", "n": 3, "mcp.tool-arg_1": {"a": [1, "z"]}})
    assert _accepts(params, {"multi": "line 1\nline 2 </parameter> x\n"})


def test_extra_parameters_follow_declared_ones():
    params = {
        "type": "object",
        "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}},
        "required": ["command"],
    }
    assert _accepts(params, {"command": "ls", "extra": "x"})
    assert _accepts(params, {"command": "ls", "timeout": 3, "extra": "x", "more": "y"})
    # A key that is a prefix of a declared key is an extra, not a typo trap.
    assert _accepts(params, {"command": "ls", "time": "soon"})
    # Required keys still come first.
    head = "<tool_call>\n<function=f>\n"
    assert _rejects(params, head, "</function>\n</tool_call>")
    assert _rejects(params, head + "<parameter=", "extra>\nx\n</parameter>\n")
    # A declared key keeps its type.
    good = head + "<parameter=command>\nls\n</parameter>\n<parameter=timeout>\n"
    assert _rejects(params, good, "thirty\n</parameter>\n")


@pytest.mark.parametrize("closed", [False, True])
def test_a_declared_parameter_keeps_its_type_wherever_it_comes(closed):
    params = {
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "timeout": {"type": "integer"},
            "description": {"type": "string"},
        },
        "required": ["command"],
    }
    if closed:
        params["additionalProperties"] = False
    assert _accepts(params, {"command": "ls", "description": "d", "timeout": 3})
    assert _accepts(params, {"timeout": 3, "command": "ls"})
    head = "<tool_call>\n<function=f>\n<parameter=command>\nls\n</parameter>\n"
    late = head + "<parameter=description>\nd\n</parameter>\n"
    assert _rejects(params, late + "<parameter=timeout>\n", "soon\n</parameter>\n")
    # A required parameter comes once: a second one is not an undeclared one.
    assert _rejects(params, late, "<parameter=command>\nrm\n</parameter>\n")


def test_additional_properties_false_stays_strict():
    params = {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "additionalProperties": False,
    }
    assert _accepts(params, {"command": "ls"})
    head = "<tool_call>\n<function=f>\n<parameter=command>\nls\n</parameter>\n"
    assert _rejects(params, head, "<parameter=extra>\nx\n</parameter>\n")
    closed = {"type": "object", "additionalProperties": False}
    assert _accepts(closed, {})
    assert _rejects(closed, "<tool_call>\n<function=f>\n", "<parameter=k>\nv\n")


def test_generic_key_matches_parser_key_class():
    # The server XML parser reads "<parameter=([^>\s]+)>", so the generic key
    # has no '>' or whitespace and cannot be empty.
    head = "<tool_call>\n<function=f>\n<parameter="
    assert _rejects({"type": "object"}, head, "a b>\nv\n")
    assert _rejects({"type": "object"}, head, ">\nv\n")


# --- raw string when the type could be a string ------------------------------

_DEFS = {"M": {"type": "string", "enum": ["a", "b"]}}


@pytest.mark.parametrize(
    "sub",
    [
        pytest.param({"description": "anything"}, id="description-only"),
        pytest.param({}, id="empty"),
        pytest.param(True, id="bool-true"),
        pytest.param({"enum": ["a", None]}, id="enum-with-null"),
        pytest.param({"enum": ["a", 3]}, id="enum-with-int"),
        pytest.param({"anyOf": [{"$ref": "#/$defs/S"}, {"type": "integer"}]}, id="ref-string"),
        pytest.param({"$ref": "#/$defs/Missing"}, id="ref-missing"),
        pytest.param({"$ref": "#/$defs/Loop"}, id="ref-cycle"),
        pytest.param({"allOf": [{"description": "x"}]}, id="allof-untyped"),
    ],
)
def test_untyped_or_string_capable_value_is_raw(sub):
    params = {
        "type": "object",
        "properties": {"u": sub},
        "$defs": {"S": {"type": "string"}, "Loop": {"$ref": "#/$defs/Loop"}},
        "additionalProperties": False,
    }
    grammar = _grammar(params)
    assert '"u>\\n" XML_STRVAL' in grammar
    assert _accepts(params, {"u": "hello world"})
    assert _accepts(params, {"u": 3})


def test_required_key_without_properties_entry_is_raw():
    params = {"type": "object", "required": ["a", "a"], "additionalProperties": False}
    assert _accepts(params, {"a": "text"})
    assert _accepts(params, {"a": 3})


def test_ref_to_string_enum_is_the_literal_set():
    params = {
        "type": "object",
        "properties": {"m": {"$ref": "#/$defs/M"}},
        "$defs": _DEFS,
        "additionalProperties": False,
    }
    assert _accepts(params, {"m": "a"})
    head = "<tool_call>\n<function=f>\n<parameter=m>\n"
    assert _rejects(params, head, "c\n</parameter>\n")


def test_pydantic_optional_enum_is_raw():
    params = {
        "type": "object",
        "properties": {
            "m": {"anyOf": [{"$ref": "#/$defs/M"}, {"type": "null"}], "default": None}
        },
        "$defs": _DEFS,
        "additionalProperties": False,
    }
    assert '"m>\\n" XML_STRVAL' in _grammar(params)
    assert _accepts(params, {"m": "a"})
    assert _accepts(params, {"m": None})


def test_non_string_types_stay_json():
    params = {
        "type": "object",
        "properties": {"n": {"type": ["integer", "null"]}, "o": {"$ref": "#/$defs/P"}},
        "$defs": {"P": {"type": "object", "properties": {"x": {"type": "integer"}}}},
        "additionalProperties": False,
    }
    assert _accepts(params, {"n": None, "o": {"x": 1}})
    head = "<tool_call>\n<function=f>\n<parameter=n>\n"
    assert _rejects(params, head, "many\n</parameter>\n")


# --- malformed schema is a clean 400 -----------------------------------------


@pytest.mark.parametrize(
    "sub",
    [
        pytest.param({"anyOf": 5}, id="anyOf-int"),
        pytest.param({"oneOf": {"type": "string"}}, id="oneOf-dict"),
        pytest.param({"allOf": "x"}, id="allOf-str"),
        pytest.param({"type": ["integer", 5]}, id="type-list-non-str"),
        pytest.param({"type": 5}, id="type-int"),
        pytest.param({"enum": "a"}, id="enum-str"),
        pytest.param({"$ref": 5}, id="ref-int"),
    ],
)
def test_malformed_keyword_raises_response_format_error(sub):
    functions = [("f", {"type": "object", "properties": {"v": sub}})]
    with pytest.raises(ResponseFormatError):
        _tool_call_xml_lark_grammar(functions, include_think=True)
    json_grammar = constrained._tool_call_lark_grammar(functions, include_think=True)
    assert llg.LLMatcher.validate_grammar(json_grammar) != ""


def test_root_x_guidance_must_be_an_object():
    functions = [
        ("f", {"type": "object", "properties": {"a": {"type": "integer"}}, "x-guidance": 5})
    ]
    with pytest.raises(ResponseFormatError):
        _tool_call_xml_lark_grammar(functions, include_think=True)
    with pytest.raises(ResponseFormatError):
        constrained._tool_call_lark_grammar(functions, include_think=True)


# --- %json subschemas keep the root context ----------------------------------


def test_ref_into_root_properties_resolves():
    params = {
        "type": "object",
        "properties": {
            "a": {"type": "object", "properties": {"x": {"type": "integer"}}},
            "b": {"$ref": "#/properties/a"},
        },
        "additionalProperties": False,
    }
    assert _accepts(params, {"b": {"x": 1}})
    head = "<tool_call>\n<function=f>\n<parameter=b>\n"
    assert _rejects(params, head, '{"x": "s"}\n</parameter>\n')


def test_recursive_root_ref_compiles():
    params = {
        "type": "object",
        "properties": {
            "node": {
                "type": "object",
                "properties": {"v": {"type": "integer"}, "child": {"$ref": "#/properties/node"}},
            }
        },
    }
    assert _accepts(params, {"node": {"v": 1, "child": {"v": 2}}})


def test_root_x_guidance_reaches_subschema():
    params = {
        "type": "object",
        "properties": {"o": {"type": "object", "properties": {"a": {"type": "integer"}}}},
        "x-guidance": {"whitespace_flexible": False, "item_separator": ", ", "key_separator": ": "},
        "additionalProperties": False,
    }
    grammar = _grammar(params)
    assert '"whitespace_flexible":false' in grammar
    assert _accepts(params, {"o": {"a": 1}})
    head = "<tool_call>\n<function=f>\n<parameter=o>\n"
    assert _rejects(params, head, '{\n  "a": 1\n}\n</parameter>\n')


def test_ref_to_root_defs_in_subschema():
    params = {
        "type": "object",
        "properties": {"p": {"type": "array", "items": {"$ref": "#/definitions/P"}}},
        "definitions": {"P": {"type": "object", "properties": {"x": {"type": "integer"}}}},
    }
    assert _accepts(params, {"p": [{"x": 1}, {"x": 2}]})


# --- names the parser cannot split are refused -------------------------------


@pytest.mark.parametrize("key", ["a>b", "a b", "a\nb", "a\tb", ""])
def test_unsplittable_parameter_key_is_refused(key):
    params = {"type": "object", "properties": {key: {"type": "string"}}}
    with pytest.raises(ResponseFormatError):
        _tool_call_xml_lark_grammar([("f", params)], include_think=True)


@pytest.mark.parametrize("name", ["a>b", "my tool", 'x" | /.*/ "', "a\nb"])
def test_unsplittable_tool_name_is_refused(name):
    with pytest.raises(ResponseFormatError):
        _tool_call_xml_lark_grammar([(name, {"type": "object"})], include_think=True)


@pytest.mark.parametrize("key", ['a"b\\c', "名字", "k😀", "mcp.server-tool_1"])
def test_unusual_but_splittable_keys_work(key):
    params = {"type": "object", "properties": {key: {"type": "string"}}}
    assert _accepts(params, {key: "v"})


# --- tool_choice="required", named tool_choice, format detection -------------


class _StubTokenizer:
    """Lightweight tokenizer stub for tool_call_constraint_spec (no GPU/HF load)."""

    def __init__(self, *, qwen_xml: bool, with_think: bool = True, tool_parser: object = None):
        self.chat_template = (
            "<tool_call>\n<function=x>" if qwen_xml else '<tool_call>\n{"name": "x"}'
        )
        if tool_parser is not None:
            self.tool_parser = tool_parser
        self._vocab = {
            "<tool_call>": 1,
            "</tool_call>": 2,
        }
        if with_think:
            self._vocab["<think>"] = 3
            self._vocab["</think>"] = 4

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._vocab:
            return [self._vocab[text]]
        return [10, 11]


_WEATHER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "parameters": {
                "type": "object",
                "properties": {"tz": {"type": "string"}},
                "required": ["tz"],
                "additionalProperties": False,
            },
        },
    },
]

_WEATHER_XML_CALL = (
    "<tool_call>\n"
    "<function=get_weather>\n"
    "<parameter=city>\n"
    "Boston\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>"
)

_TIME_XML_CALL = (
    "<tool_call>\n"
    "<function=get_time>\n"
    "<parameter=tz>\n"
    "UTC\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>"
)

_WEATHER_JSON_CALL = (
    "<tool_call>\n"
    + json.dumps({"name": "get_weather", "arguments": {"city": "Boston"}})
    + "\n</tool_call>"
)

_TIME_JSON_CALL = (
    "<tool_call>\n"
    + json.dumps({"name": "get_time", "arguments": {"tz": "UTC"}})
    + "\n</tool_call>"
)


def test_tool_call_format_detection():
    xml_tok = _StubTokenizer(qwen_xml=True)
    json_tok = _StubTokenizer(qwen_xml=False)

    assert tool_call_format(xml_tok) == TOOL_CALL_FORMAT_QWEN_XML
    assert tool_call_format(json_tok) == TOOL_CALL_FORMAT_JSON

    class _Qwen3CoderParser:
        __module__ = "mlx_lm.tool_parsers.qwen3_coder"

    parser_tok = _StubTokenizer(qwen_xml=False, tool_parser=_Qwen3CoderParser())
    assert tool_call_format(parser_tok) == TOOL_CALL_FORMAT_QWEN_XML


@pytest.mark.parametrize("include_think", [True, False])
def test_xml_required_grammar_enforces_at_least_one_tool_call(include_think):
    functions = [("get_weather", _WEATHER_TOOLS[0]["function"]["parameters"])]
    grammar = _tool_call_xml_lark_grammar(
        functions, include_think=include_think, require_call=True
    )
    assert llg.LLMatcher.validate_grammar(grammar) == "", grammar

    assert not _accepts_full(grammar, "It is sunny in Boston.")
    assert not _accepts_full(grammar, "")
    assert _accepts_full(grammar, _WEATHER_XML_CALL)
    assert _accepts_full(grammar, "Checking now.\n" + _WEATHER_XML_CALL + "\n")

    if include_think:
        assert not _accepts_full(grammar, "thinking...</think>\nNo call needed.")
        assert not _accepts_full(grammar, "<think>thinking...</think>")
        assert _accepts_full(grammar, "need weather</think>\n\n" + _WEATHER_XML_CALL)
        assert _accepts_full(grammar, "<think>need weather</think>\n\n" + _WEATHER_XML_CALL)


@pytest.mark.parametrize("include_think", [True, False])
def test_json_required_grammar_enforces_at_least_one_tool_call(include_think):
    functions = [("get_weather", _WEATHER_TOOLS[0]["function"]["parameters"])]
    grammar = _tool_call_lark_grammar(
        functions, include_think=include_think, require_call=True
    )
    assert llg.LLMatcher.validate_grammar(grammar) == "", grammar

    assert not _accepts_full(grammar, "It is sunny in Boston.")
    assert not _accepts_full(grammar, "")
    assert _accepts_full(grammar, _WEATHER_JSON_CALL)
    assert _accepts_full(grammar, "Checking now.\n" + _WEATHER_JSON_CALL + "\n")

    if include_think:
        assert not _accepts_full(grammar, "thinking...</think>\nNo call needed.")
        assert not _accepts_full(grammar, "<think>thinking...</think>")
        assert _accepts_full(grammar, "need weather</think>\n\n" + _WEATHER_JSON_CALL)
        assert _accepts_full(grammar, "<think>need weather</think>\n\n" + _WEATHER_JSON_CALL)


@pytest.mark.parametrize("qwen_xml", [True, False])
def test_tool_choice_named_function_restricts_and_requires_target(qwen_xml):
    tok = _StubTokenizer(qwen_xml=qwen_xml, with_think=True)
    spec = tool_call_constraint_spec(
        _WEATHER_TOOLS,
        {"type": "function", "function": {"name": "get_time"}},
        tok,
    )
    assert spec is not None
    expected_format = TOOL_CALL_FORMAT_QWEN_XML if qwen_xml else TOOL_CALL_FORMAT_JSON
    assert spec.tool_call_format == expected_format

    good_call = _TIME_XML_CALL if qwen_xml else _TIME_JSON_CALL
    other_call = _WEATHER_XML_CALL if qwen_xml else _WEATHER_JSON_CALL
    assert _accepts_full(spec.grammar, good_call)
    assert _accepts_full(spec.grammar, "checking</think>\n" + good_call)
    assert not _accepts_full(spec.grammar, "plain reply")
    assert not _accepts_full(spec.grammar, other_call)


@pytest.mark.parametrize("qwen_xml", [True, False])
def test_tool_choice_auto_required_and_named_have_distinct_cache_keys(qwen_xml):
    tok = _StubTokenizer(qwen_xml=qwen_xml, with_think=True)
    with constrained._CACHE_LOCK:
        constrained._GRAMMAR_CACHE.clear()

    auto_spec = tool_call_constraint_spec(_WEATHER_TOOLS, "auto", tok)
    req_spec = tool_call_constraint_spec(_WEATHER_TOOLS, "required", tok)
    named_spec = tool_call_constraint_spec(
        _WEATHER_TOOLS, {"type": "function", "function": {"name": "get_weather"}}, tok
    )
    auto_spec_again = tool_call_constraint_spec(_WEATHER_TOOLS, None, tok)
    req_spec_again = tool_call_constraint_spec(_WEATHER_TOOLS, "required", tok)

    expected_format = TOOL_CALL_FORMAT_QWEN_XML if qwen_xml else TOOL_CALL_FORMAT_JSON
    assert auto_spec is not None and req_spec is not None and named_spec is not None
    assert auto_spec.tool_call_format == expected_format
    assert req_spec.tool_call_format == expected_format
    assert named_spec.tool_call_format == expected_format
    assert len({auto_spec.grammar, req_spec.grammar, named_spec.grammar}) == 3
    assert auto_spec_again is not None and auto_spec_again.grammar == auto_spec.grammar
    assert req_spec_again is not None and req_spec_again.grammar == req_spec.grammar

    with constrained._CACHE_LOCK:
        assert len(constrained._GRAMMAR_CACHE) == 3

    assert _accepts_full(auto_spec.grammar, "plain reply")
    assert not _accepts_full(req_spec.grammar, "plain reply")
    sample_call = _WEATHER_XML_CALL if qwen_xml else _WEATHER_JSON_CALL
    assert _accepts_full(req_spec.grammar, sample_call)


def test_tool_choice_none_and_unsupported_values():
    tok = _StubTokenizer(qwen_xml=True)
    assert tool_call_constraint_spec(_WEATHER_TOOLS, "none", tok) is None
    with pytest.raises(ResponseFormatError):
        tool_call_constraint_spec(_WEATHER_TOOLS, "unsupported_mode", tok)
    with pytest.raises(ResponseFormatError):
        tool_call_constraint_spec(
            _WEATHER_TOOLS, {"type": "function", "function": {"name": "no_such_tool"}}, tok
        )
    with pytest.raises(ResponseFormatError):
        tool_call_constraint_spec(
            _WEATHER_TOOLS, {"type": "function", "function": {"name": ""}}, tok
        )
