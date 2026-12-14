"""Strict tool calls in the Qwen3-Coder XML format (Qwen4 chat templates).

Uses the real Qwen4 tokenizer (tokenizer files only, no weights). Calls are
rendered by the tokenizer's own chat template, so the grammar is checked
against the exact text and token split the model was trained on.

These tests are local-only: they skip unless the Qwen4 pack is in
~/.mtplx/models. ``test_constrained_qwen_xml_grammar.py`` covers the grammar
without the pack (byte-level stand-in tokenizer).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from mtplx import constrained
from mtplx.constrained import (
    TOOL_CALL_FORMAT_JSON,
    TOOL_CALL_FORMAT_QWEN_XML,
    tool_call_constraint_spec,
    tool_call_format,
)

if not constrained.LLGUIDANCE_AVAILABLE:
    pytest.skip("llguidance is not installed", allow_module_level=True)

QWEN4_DIR = Path.home() / ".mtplx/models/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16"
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")

if not all((QWEN4_DIR / name).is_file() for name in _TOKENIZER_FILES):
    pytest.skip(f"Qwen4 tokenizer not found in {QWEN4_DIR}", allow_module_level=True)


def _tool(name, properties=None, required=None):
    params = {"type": "object", "properties": properties or {}}
    if required is not None:
        params["required"] = required
    return {"type": "function", "function": {"name": name, "parameters": params}}


TOOLS = [
    _tool(
        "bash",
        {"command": {"type": "string"}, "timeout": {"type": "integer"}},
        ["command"],
    ),
    _tool(
        "edit",
        {
            "path": {"type": "string"},
            "mode": {"type": "string", "enum": ["append", "replace"]},
            "dry_run": {"type": "boolean"},
            "lines": {"type": "array", "items": {"type": "integer"}},
            "meta": {
                "type": "object",
                "properties": {"author": {"type": "string"}, "rev": {"type": "integer"}},
            },
        },
        ["path", "mode"],
    ),
    _tool("noop"),
]


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    from transformers import AutoTokenizer

    target = tmp_path_factory.mktemp("qwen4_tok")
    for name in _TOKENIZER_FILES:
        shutil.copy(QWEN4_DIR / name, target / name)
    return AutoTokenizer.from_pretrained(str(target))


@pytest.fixture(scope="module")
def spec(tok):
    built = tool_call_constraint_spec(TOOLS, "auto", tok)
    assert built is not None and built.source_type == "tool_call_strict"
    assert built.tool_call_format == TOOL_CALL_FORMAT_QWEN_XML
    return built


@pytest.fixture(autouse=True)
def _auto_format(monkeypatch):
    monkeypatch.delenv("MTPLX_TOOL_CALL_STRICT_FORMAT", raising=False)
    monkeypatch.delenv("MTPLX_THINK_PRELUDE_MAX_CHARS", raising=False)


def _constraint(spec, tok):
    con = spec.build(tok)
    con._bind(len(tok))  # pure CPU bind, no Metal bitmask op
    return con


def _ids(tok, text):
    return tok.encode(text, add_special_tokens=False)


def _legal_len(spec, tok, text):
    """(legal prefix length, total) for text from a fresh matcher."""
    ids = _ids(tok, text)
    return _constraint(spec, tok).validate_prefix(ids), len(ids)


def _accepts(spec, tok, text):
    legal, total = _legal_len(spec, tok, text)
    return legal == total


def _rendered_calls(tok, calls, tools=TOOLS):
    """The template's own text from the first <tool_call> to the last </tool_call>."""
    tool_calls = [
        {"type": "function", "function": {"name": name, "arguments": args}}
        for name, args in calls
    ]
    messages = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": tool_calls},
    ]
    text = tok.apply_chat_template(messages, tools=tools, tokenize=False)
    # The system prompt has a format example, so cut from the assistant turn.
    text = text[text.rindex("<|im_start|>assistant") :]
    start = text.index("<tool_call>")
    end = text.rindex("</tool_call>") + len("</tool_call>")
    return text[start:end]


# --- format detection ------------------------------------------------------


def test_qwen4_tokenizer_selects_qwen_xml(tok):
    assert tool_call_format(tok) == TOOL_CALL_FORMAT_QWEN_XML


def test_env_override_forces_json_grammar(tok, monkeypatch):
    monkeypatch.setenv("MTPLX_TOOL_CALL_STRICT_FORMAT", "json")
    assert tool_call_format(tok) == TOOL_CALL_FORMAT_JSON
    json_spec = tool_call_constraint_spec(TOOLS, "auto", tok)
    assert json_spec is not None
    assert json_spec.tool_call_format == TOOL_CALL_FORMAT_JSON
    assert '\\"arguments\\": ' in json_spec.grammar
    assert "<function=" not in json_spec.grammar
    assert "XML_STRVAL" not in json_spec.grammar
    con = _constraint(json_spec, tok)
    ok = _ids(tok, '<tool_call>\n{"name": "noop", "arguments": {}}\n</tool_call>')
    assert con.validate_prefix(ok) == len(ok)


def test_xml_grammar_shape(spec):
    grammar = spec.grammar
    assert '"\\n<function=bash>\\n"' in grammar
    assert '"<parameter=" "command>\\n" XML_STRVAL' in grammar
    assert 'c2: "\\n<function=noop>\\n" c2_x* "</function>\\n"' in grammar
    assert '("append" | "replace")' in grammar
    assert '\\"arguments\\"' not in grammar
    assert constrained._llg.LLMatcher.validate_grammar(grammar) == ""


# --- template-rendered calls are accepted ----------------------------------


@pytest.mark.parametrize(
    "calls",
    [
        pytest.param([("bash", {"command": "ls -la"})], id="string-required-only"),
        pytest.param([("bash", {"command": "sleep 1", "timeout": 30})], id="integer"),
        pytest.param(
            [("edit", {"path": "a.py", "mode": "append", "dry_run": True})],
            id="enum-boolean",
        ),
        pytest.param(
            [
                (
                    "edit",
                    {
                        "path": "a.py",
                        "mode": "replace",
                        "dry_run": False,
                        "lines": [1, 2, 3],
                        "meta": {"author": "x", "rev": 2},
                    },
                )
            ],
            id="array-object",
        ),
        pytest.param([("edit", {"path": "a.py", "mode": "replace"})], id="optional-omitted"),
        pytest.param([("noop", {})], id="no-props"),
        pytest.param(
            [("bash", {"command": "pwd"}), ("noop", {})], id="parallel-back-to-back"
        ),
        pytest.param(
            [
                (
                    "bash",
                    {
                        "command": (
                            "cat <<'EOF' > x.html\n<div class=\"a\">\n"
                            "  <p>if (a < b && c > d)</p>\n</div>\nEOF"
                        )
                    },
                )
            ],
            id="string-newlines-and-angle-brackets",
        ),
        pytest.param(
            [("bash", {"command": "echo '</parameter>' # inline, no newline before"})],
            id="string-inline-close-tag",
        ),
    ],
)
@pytest.mark.parametrize("prefix", ["", "Let me check.", "plan...\n</think>\n\n"])
def test_rendered_call_is_accepted(spec, tok, calls, prefix):
    rendered = _rendered_calls(tok, calls)
    if len(calls) > 1:
        assert "</tool_call><tool_call>" in rendered
    legal, total = _legal_len(spec, tok, prefix + rendered)
    assert legal == total, (legal, total, rendered)


def test_free_text_after_call_and_completion(spec, tok):
    con = _constraint(spec, tok)
    ids = _ids(tok, _rendered_calls(tok, [("noop", {})]) + "\nDone.")
    assert con.validate_prefix(ids) == len(ids)
    con.advance_many(ids)
    assert con.completed


def test_inside_value_is_incomplete(spec, tok):
    con = _constraint(spec, tok)
    ids = _ids(tok, "<tool_call>\n<function=bash>\n<parameter=command>\nls")
    assert con.validate_prefix(ids) == len(ids)
    con.advance_many(ids)
    assert not con.completed


def test_text_before_call_is_free_and_think_segment_then_call(spec, tok):
    assert _accepts(spec, tok, "Any text <function=x> {\"name\": 1} </parameter>")
    text = (
        "reasoning</think>\n\nSure.<think>\nmore thoughts\n</think>"
        + _rendered_calls(tok, [("bash", {"command": "ls"})])
    )
    assert _accepts(spec, tok, text)


def test_qwen4_required_tool_choice_rejects_prose_only_and_accepts_call(tok):
    req_spec = tool_call_constraint_spec(TOOLS, "required", tok)
    assert req_spec is not None
    assert req_spec.tool_call_format == TOOL_CALL_FORMAT_QWEN_XML

    # Prose-only text is not a complete generation under required tool_choice.
    prose_con = _constraint(req_spec, tok)
    prose_ids = _ids(tok, "plan...\n</think>\n\nNo tool needed.")
    assert prose_con.validate_prefix(prose_ids) == len(prose_ids)
    prose_con.advance_many(prose_ids)
    assert not prose_con.completed

    # A rendered XML call completes cleanly.
    call_con = _constraint(req_spec, tok)
    call_ids = _ids(tok, "plan...\n</think>\n\n" + _rendered_calls(tok, [("bash", {"command": "ls"})]))
    assert call_con.validate_prefix(call_ids) == len(call_ids)
    call_con.advance_many(call_ids)
    assert call_con.completed


# --- rejections ------------------------------------------------------------

_CALL = "<tool_call>\n"
_BASH_CMD = _CALL + "<function=bash>\n<parameter=command>\nls\n</parameter>\n"
_EDIT_PATH = _CALL + "<function=edit>\n<parameter=path>\na.py\n</parameter>\n"


def _assert_rejected(spec, tok, good, bad):
    """``good`` is a legal prefix and ``good + bad`` is not."""
    good_legal, good_total = _legal_len(spec, tok, good)
    assert good_legal == good_total, good
    legal, total = _legal_len(spec, tok, good + bad)
    assert legal < total, good + bad
    # The text dies inside ``bad``, not before it (allow one merged token).
    assert legal >= good_total - 1, (legal, good_total)


def test_wrong_function_name_is_rejected(spec, tok):
    _assert_rejected(spec, tok, _CALL + "<function=", "rm_rf>\n</function>\n</tool_call>")
    _assert_rejected(spec, tok, _CALL + "<function=", "bas>\n")


def test_wrong_parameter_key_is_rejected(spec, tok):
    _assert_rejected(spec, tok, _CALL + "<function=bash>\n", "<parameter=cmd>\nls\n")


def test_parameter_order_is_schema_order(spec, tok):
    _assert_rejected(
        spec,
        tok,
        _CALL + "<function=bash>\n",
        "<parameter=timeout>\n3\n</parameter>\n<parameter=command>\nls\n",
    )


def test_missing_required_parameter_is_rejected(spec, tok):
    _assert_rejected(spec, tok, _CALL + "<function=bash>\n", "</function>\n</tool_call>")
    # edit requires path and mode: closing after the first one is illegal.
    _assert_rejected(spec, tok, _EDIT_PATH, "</function>\n</tool_call>")


def test_string_value_cannot_run_past_close_tag(spec, tok):
    _assert_rejected(spec, tok, _BASH_CMD, "junk")
    _assert_rejected(spec, tok, _BASH_CMD, "</parameter>\n")
    _assert_rejected(
        spec, tok, _CALL + "<function=bash>\n<parameter=command>\nls\n</parameter>", "x"
    )


def test_enum_value_outside_set_is_rejected(spec, tok):
    _assert_rejected(spec, tok, _EDIT_PATH + "<parameter=mode>\n", "delete\n</parameter>\n")
    _assert_rejected(
        spec, tok, _EDIT_PATH + "<parameter=mode>\nappend", "ed\n</parameter>\n"
    )


def test_integer_parameter_rejects_non_json(spec, tok):
    head = _BASH_CMD + "<parameter=timeout>\n"
    _assert_rejected(spec, tok, head, "thirty\n</parameter>\n")
    _assert_rejected(spec, tok, head + "3", ".5\n</parameter>\n")
    _assert_rejected(spec, tok, head, '"30"\n</parameter>\n')


def test_boolean_parameter_rejects_python_literal(spec, tok):
    _assert_rejected(
        spec,
        tok,
        _EDIT_PATH + "<parameter=mode>\nappend\n</parameter>\n<parameter=dry_run>\n",
        "True\n",
    )


# --- open schemas and raw-string values (review B1, S1) ---------------------


def _fn(name, parameters):
    function = {"name": name}
    if parameters is not None:
        function["parameters"] = parameters
    return {"type": "function", "function": function}


_OPEN_TOOLS = [
    _fn("anything", None),
    _fn("obj", {"type": "object"}),
    _fn(
        "mixed",
        {
            "type": "object",
            "properties": {
                "note": {"description": "free text, no type"},
                "mode": {"$ref": "#/$defs/Mode"},
                "level": {"anyOf": [{"$ref": "#/$defs/Mode"}, {"type": "null"}]},
                "tag": {"enum": ["a", None]},
            },
            "required": ["note", "title"],
            "$defs": {"Mode": {"type": "string", "enum": ["fast", "safe"]}},
        },
    ),
]


@pytest.fixture(scope="module")
def open_spec(tok):
    return tool_call_constraint_spec(_OPEN_TOOLS, "auto", tok)


@pytest.mark.parametrize(
    "calls",
    [
        pytest.param([("anything", {"k": "v", "n": 3, "o": {"a": [1, "z"]}})], id="no-parameters"),
        pytest.param([("obj", {"path": "a b/c.txt", "lines": [1, 2]})], id="type-object"),
        pytest.param([("obj", {})], id="type-object-empty"),
        pytest.param(
            [("mixed", {"note": "hello world", "title": "Plan", "mode": "safe"})],
            id="untyped-and-ref-enum",
        ),
        pytest.param(
            [("mixed", {"note": 3, "title": 4, "level": "fast", "tag": "a", "extra": "x"})],
            id="optional-enum-null-and-extra",
        ),
        pytest.param([("mixed", {"note": "n", "title": "t", "level": None})], id="optional-null"),
    ],
)
def test_open_and_untyped_calls_are_accepted(open_spec, tok, calls):
    rendered = _rendered_calls(tok, calls, tools=_OPEN_TOOLS)
    legal, total = _legal_len(open_spec, tok, "plan...\n</think>\n\n" + rendered)
    assert legal == total, (legal, total, rendered)


def test_ref_enum_value_outside_set_is_rejected(open_spec, tok):
    # Declared keys come in schema order (note, mode, ...). After the last
    # declared key, a generic extra key could also spell "mode" (documented
    # overlap), so the check is at mode's own schema position.
    head = _CALL + "<function=mixed>\n<parameter=note>\nx\n</parameter>\n<parameter=mode>\n"
    _assert_rejected(open_spec, tok, head, "slow\n</parameter>\n")
