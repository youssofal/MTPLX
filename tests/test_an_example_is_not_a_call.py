"""An example of a tool call is shown and never carried out.

An answer that explained how a call looks and wrote a whole one in a code block
or in backticks had it carried out, streamed or not, in every spelling: 90 of 90
tries with "rm -r build". Streamed, the words behind it were lost too. A call in
code counts now only if nothing but the end of its block comes behind it, and in
backticks never.
"""

from __future__ import annotations

import importlib
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")

from mtplx.server import openai
from tests.test_answer_mentions_tool_tag import _cuts
from tests.test_calls_without_arguments import NAMES, TOOLS, _over_a_route

_GEMMA = importlib.import_module("mlx_lm.tool_parsers.gemma4")
GEMMA = SimpleNamespace(
    has_tool_calling=True,
    tool_call_start=_GEMMA.tool_call_start,
    tool_call_end=_GEMMA.tool_call_end,
    tool_parser=_GEMMA.parse_tool_call,
)
NANO = SimpleNamespace(tool_call_start="[TOOL_CALLS]", decode=lambda tokens: "")


def _call(spelling: str, path: str) -> str:
    return {
        "qwen": f"<tool_call>\n<function=read>\n<parameter=path>\n{path}\n</parameter>\n</function>\n</tool_call>",
        "json": '<tool_call>\n{"name": "read", "arguments": {"path": "%s"}}\n</tool_call>' % path,
        "inkling": '<tool_call>{"name": "read", "arguments": {"path": "%s"}}</tool_call>' % path,
        "nano": '[TOOL_CALLS]read[ARGS]{"path": "%s"}' % path,
        "nano, id": '[TOOL_CALLS]read[CALL_ID]abcdef123[ARGS]{"path": "%s"}' % path,
        "gemma": '<|tool_call>call:read{path:<|"|>%s<|"|>}<tool_call|>' % path,
        "glm": f"<tool_call>read\n<arg_key>path</arg_key>\n<arg_value>{path}</arg_value>\n</tool_call>",
        "namespace": f'<x:tool_call>\n<invoke name="read">\n<parameter name="path">{path}</parameter>\n</invoke>\n</x:tool_call>',
        "bracket": '[Calling tool: read({"path": "%s"})]' % path,
        "python": '<|tool_call_start|>[read(path="%s")]<|tool_call_end|>' % path,
    }[spelling]


SPELLINGS = ("qwen", "json", "inkling", "nano", "nano, id", "gemma", "glm", "namespace", "bracket", "python")
ONE_LINE = ("inkling", "nano", "nano, id", "gemma", "bracket", "python")
# These are read at their closing tag, the others when the answer ends; then the
# end of the block is not said.
READ_AT_ONCE = ("qwen", "json", "inkling", "glm", "python")


def _reader(spelling: str) -> dict:
    if spelling == "gemma":
        return {"tokenizer": GEMMA}
    return {"tokenizer": NANO, "mistral_tool_codec": True} if spelling.startswith("nano") else {}


def _streamed(pieces: list[str], spelling: str):
    """What a stream makes of an answer: words, calls, and the words that had
    left before its end."""
    reader = openai._ToolAwareContentStreamTranslator(tools=TOOLS, argument_chunk_chars=64, **_reader(spelling))
    deltas = [delta for piece in pieces for delta in reader.feed("content", piece)]
    early = "".join(delta.get("content") or "" for delta in deltas)
    deltas += reader.finish()
    calls = reader.tool_calls or _finished("".join(pieces), spelling)[1]
    return "".join(delta.get("content") or "" for delta in deltas), calls, early


def _finished(text: str, spelling: str):
    tokenizer = _reader(spelling).get("tokenizer")
    found = openai._extract_tool_calls_with_thinking("", text, tokenizer, TOOLS)
    return found.cleaned_text, found.tool_calls or []


def _paths(calls) -> list[str]:
    assert all(call["function"]["name"] == "read" for call in calls)
    return [json.loads(call["function"]["arguments"])["path"] for call in calls]


EXAMPLES = {
    "words behind the block": "A call looks like this:\n\n```xml\n{0}\n```\n\nThe name comes first.",
    "words right behind the block": "So:\n```\n{0}\n```\nThe name comes first.",
    "another block behind it": "So:\n```\n{0}\n```\n\n```python\nx = 1\n```",
    "in a file": "The test:\n\n```python\nCALL = '''{0}'''\n\n\ndef test_it():\n    assert read(CALL)\n```",
    "two in a block": "So:\n~~~\n{0}\n{1}\n~~~\nTwo at once.",
    "in a list": "1. Write:\n   ```\n   {0}\n   ```\n2. Wait for the result.",
}


@pytest.mark.parametrize("name", EXAMPLES)
@pytest.mark.parametrize("spelling", SPELLINGS)
def test_an_example_in_a_code_block_is_shown_whole(spelling, name):
    text = EXAMPLES[name].format(_call(spelling, "a.py"), _call(spelling, "b.py"))
    assert _finished(text, spelling) == (text, [])
    for pieces in _cuts(text):
        said, calls, early = _streamed(pieces, spelling)
        assert (said, calls) == (text, [])
        assert early == text or pieces == [text]


@pytest.mark.parametrize("behind", [" is one.", "", "\nMore words."])
@pytest.mark.parametrize("spelling", ONE_LINE)
def test_in_backticks_nothing_is_a_call(spelling, behind):
    text = f"In one line `{_call(spelling, 'a.py')}`{behind}"
    assert _finished(text, spelling) == (text, [])
    for pieces in _cuts(text):
        assert _streamed(pieces, spelling)[:2] == (text, [])


@pytest.mark.parametrize("end", ["", "\n", "\n```", "\n```\n"])
@pytest.mark.parametrize("spelling", SPELLINGS)
def test_a_call_in_a_block_that_ends_the_answer_is_one(spelling, end):
    """Some models put their real calls there."""
    ahead = "I will read it:\n\n```xml\n"
    for text, paths in (
        (ahead + _call(spelling, "a.py") + end, ["a.py"]),
        (ahead + _call(spelling, "a.py") + "\n" + _call(spelling, "b.py") + end, ["a.py", "b.py"]),
    ):
        assert _paths(_finished(text, spelling)[1]) == paths
        for pieces in _cuts(text):
            said, calls, _early = _streamed(pieces, spelling)
            assert _paths(calls) == paths
            assert said == ahead + (end if end.strip() and spelling in READ_AT_ONCE else "")


@pytest.mark.parametrize("spelling", ["qwen", "json", "glm", "gemma"])
def test_an_example_with_a_remark_beside_its_tag_does_not_run(spelling):
    call = _call(spelling, "a.py")
    tag = call[: call.index(">") + 1]
    call = call.replace(tag, tag + "  # opens the call\n", 1)
    for text in (
        f"So:\n```xml\n{call}\n```\nThe name comes first.",
        f"The tag:\n```\n{tag}\n```\nThe whole:\n```\n{call}\n```\nThe name comes first.",
        f"So `{call}` it is.",
    ):
        assert _finished(text, spelling) == (text, [])
        for pieces in _cuts(text):
            assert _streamed(pieces, spelling)[:2] == (text, [])


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_a_real_call_beside_an_example_is_the_only_one_carried_out(spelling):
    example = f"So:\n```\n{_call(spelling, 'a.py')}\n```\n"
    for text in (example + "Now I do it.\n" + _call(spelling, "b.py"), example + _call(spelling, "b.py")):
        cleaned, calls = _finished(text, spelling)
        assert _paths(calls) == ["b.py"]
        assert _call(spelling, "a.py") in cleaned
        for pieces in _cuts(text):
            said, calls, _early = _streamed(pieces, spelling)
            assert _paths(calls) == ["b.py"]
            assert said.startswith(example.rstrip())
    behind = _call(spelling, "b.py") + "\nIt looks like this:\n```\n" + _call(spelling, "a.py") + "\n```\nDone."
    assert _paths(_finished(behind, spelling)[1]) == ["b.py"]


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_a_call_behind_a_backtick_that_nobody_closed_stays_a_call(spelling):
    for ahead in ("The user`s file: ", "The user`s file\n"):
        for behind in ("", "\nI look at it now."):
            text = ahead + _call(spelling, "a.py") + behind
            assert _paths(_finished(text, spelling)[1]) == ["a.py"]
            for pieces in _cuts(text):
                assert _paths(_streamed(pieces, spelling)[1]) == ["a.py"]


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_a_call_that_the_limit_cuts_off_in_a_block_is_shown_and_does_not_run(spelling):
    ahead, call = "I will read them:\n\n```xml\n", _call(spelling, "src/a.py")
    for whole in ("", call + "\n"):
        for cut in range(len(call) // 2, len(call) - 1, 3):
            text = ahead + whole + call[:cut]
            for pieces in ([text], list(text)):
                said, calls, _early = _streamed(pieces, spelling)
                assert (said, calls) == (text, [])


def test_a_call_in_a_block_may_hold_its_own_closing_tag():
    path = "x = text.split('</tool_call>')[0]\n```\ny = 1"
    text = f"I will write it:\n```xml\n{_call('qwen', path)}\n```"
    for pieces in _cuts(text):
        said, calls, _early = _streamed(pieces, "qwen")
        assert (_paths(calls), said) == ([path], "I will write it:\n```xml\n\n```")


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_a_cut_off_call_below_a_backtick_that_nobody_closed_stays_hidden(spelling):
    ahead, call = "The user`s file:\n", _call(spelling, "src/a.py")
    text = ahead + call[: len(call) * 2 // 3]
    for pieces in ([text], list(text)):
        said, calls, _early = _streamed(pieces, spelling)
        assert (said.strip(), calls) == (ahead.strip(), [])


def test_an_example_in_the_value_of_an_example_does_not_run_either():
    inner = f"text.split('</tool_call>')[0]\n\n```xml\n{_call('qwen', 'a.py')}\n```\n"
    for text in (f"So:\n\n```xml\n{_call('gemma', inner)}\n```\n\nThe name comes first.",):
        assert _finished(text, "gemma") == (text, [])
        for pieces in _cuts(text):
            assert _streamed(pieces, "gemma")[:2] == (text, [])


def test_nothing_but_the_example_is_set_aside():
    """Not streamed, an example is one private sign while the parsers read."""
    example = f"So `{_call('inkling', 'a.py')}`, \U000f0000 and `{_call('inkling', 'b.py')}`."
    assert _finished(example, "inkling") == (example, [])
    # What a call writes stays in the call, whoever can read it.
    text = f"about `{_call('inkling', 'b.py')}` and `<tool_call>`"
    for call in (_call("qwen", text), _call("qwen", text).replace("<function", "I write it.\n<function", 1)):
        ahead = "Use `x`.\n"
        assert _paths(_streamed([ahead + call], "qwen")[1]) == [text]
        cleaned, calls = _finished(ahead + call, "qwen")
        assert "\U000f0000" not in cleaned
        assert _paths(calls) in ([], [text])


def test_a_long_example_keeps_the_line_it_begins_on():
    text = "So:\n```xml\n" + _call("qwen", "a" * 9_000) + "\n```\nThat is all."
    calls, words, _end = _long(text)
    assert (calls, words) == ([], text)


def _long(text):
    with pytest.MonkeyPatch.context() as patch:
        return _over_a_route(patch, "/v1/chat/completions", True, text)


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages", "/v1/responses"])
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("spelling", ["qwen", "json", "inkling", "gemma"])
def test_every_route_shows_the_example_and_runs_nothing(monkeypatch, path, stream, spelling):
    call = _call(spelling, "a.py")
    for text in (EXAMPLES["words behind the block"].format(call), f"In one line `{call.replace(chr(10), '')}` it is."):
        calls, words, _end = _over_a_route(monkeypatch, path, stream, text)
        assert (calls, words.strip()) == ([], text)
    calls, _words, _end = _over_a_route(monkeypatch, path, stream, f"I look:\n```xml\n{call}\n```")
    assert calls == [("read", {"path": "a.py"})]
    assert "read" in NAMES
