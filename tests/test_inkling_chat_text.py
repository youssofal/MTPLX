"""Inkling's chat as token ids: only what is new is tokenized, and nobody searches the chat for a name.

Every turn wrote the whole chat with the template and tokenized all of it. At 163,000 tokens
and 440 messages that took 400 ms of processor time before the first word, half of it for
tokens the turn before had made already, and a third for the template's search through the
chat, once for every tool result, for the name of the call it answers. The ids must stay
exactly those of one call over the whole text.
"""

from __future__ import annotations

import json
import random
import weakref
from pathlib import Path

import pytest

from mtplx.chat_encode_cache import ChatSegmentEncodeMemo
from mtplx.models.inkling import protocol
from mtplx.server import openai as oa

END = "<|end_message|>"
CONTROL = (
    "<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>", END,
    "<|content_text|>", "<|content_thinking|>", "<|content_invoke_tool_json|>", "<|content_xml|>",
    "<|content_image|>", "<|unused_200054|>", "<|content_model_end_sampling|>",
)
# The parts of the publisher's template this file is about.
TEMPLATE = """
{%- set roles = {"user": "user", "assistant": "model", "system": "system", "tool": "tool"} -%}
{%- for message in messages -%}
  {%- set header = namespace(text="<|message_" ~ roles[message.role] ~ "|>") -%}
  {%- if message.role == "tool" -%}
    {%- if message.name is defined and message.name -%}
      {%- set header.text = header.text ~ message.name -%}
    {%- elif message.tool_call_id is defined and message.tool_call_id -%}
      {%- for prev in messages -%}
        {%- if prev.role == "assistant" and prev.tool_calls -%}
          {%- for tc in prev.tool_calls -%}
            {%- if tc.id is defined and tc.id == message.tool_call_id and tc.function.name is defined -%}
              {%- set header.text = header.text ~ tc.function.name -%}
            {%- endif -%}
          {%- endfor -%}
        {%- endif -%}
      {%- endfor -%}
    {%- endif -%}
  {%- endif -%}
  {%- if message.reasoning_content -%}{{- header.text ~ "<|content_thinking|>" ~ message.reasoning_content ~ "<|end_message|>" -}}{%- endif -%}
  {%- if message.content is string -%}{{- header.text ~ "<|content_text|>" ~ message.content ~ "<|end_message|>" -}}{%- endif -%}
  {%- for tc in message.tool_calls or [] -%}{{- "<|message_model|>" ~ tc.function.name ~ "<|content_invoke_tool_json|>" ~ (tc.function.arguments | tojson) ~ "<|end_message|>" -}}{%- endfor -%}
  {%- if message.role == "assistant" -%}{{- "<|content_model_end_sampling|>" -}}{%- endif -%}
{%- endfor -%}
"""
PACK = next(
    (found.parent for found in Path.home().glob(".mtplx/models/*Inkling-2-Mini-MTPLX-*/tokenizer.json")),
    Path("not-installed"),
)
needs_pack = pytest.mark.skipif(not (PACK / "tokenizer.json").exists(), reason="no Inkling 2 Mini pack here")


def small_tokenizer(*more: tuple[str, dict]):
    """A byte-level fast tokenizer with a few merges, Inkling's markers and ``more`` added tokens."""
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    letters = sorted(tokenizers.pre_tokenizers.ByteLevel.alphabet())
    vocab = {letter: index for index, letter in enumerate(letters)}
    merges = [("t", "h"), ("th", "e"), ("a", "r"), ("ar", "t"), ("Ġ", "t"), ("Ċ", "Ċ"), ("|", ">")]
    for left, right in merges:
        vocab[left + right] = len(vocab)
    backend = tokenizers.Tokenizer(tokenizers.models.BPE(vocab=vocab, merges=merges))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = tokenizers.decoders.ByteLevel()
    backend.add_special_tokens([tokenizers.AddedToken(text, special=True, normalized=False) for text in CONTROL])
    for text, flags in more:
        backend.add_special_tokens([tokenizers.AddedToken(text, special=True, **{"normalized": False, **flags})])
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, chat_template=TEMPLATE)
    tok.inkling_protocol = True
    return tok


def real_tokenizer():
    from mtplx.runtime import _load_tokenizer_resilient

    tok = _load_tokenizer_resilient(PACK, json.loads((PACK / "config.json").read_text()))
    tok.inkling_protocol = True
    return tok


@pytest.fixture(params=["small", pytest.param("real", marks=needs_pack)])
def tok(request):
    return small_tokenizer() if request.param == "small" else real_tokenizer()


@pytest.fixture(autouse=True)
def memo(monkeypatch):
    fresh = ChatSegmentEncodeMemo(max_tokens=2_000_000)
    monkeypatch.setattr(oa, "GLOBAL_CHAT_SEGMENT_MEMO", fresh)
    monkeypatch.setattr(oa, "_CHAT_TURN_SEGMENT_PROOFS", weakref.WeakKeyDictionary())
    monkeypatch.setenv("MTPLX_CHAT_ENCODE_CACHE", "off")
    monkeypatch.delenv("MTPLX_CHAT_SEGMENT_MEMO", raising=False)
    monkeypatch.delenv("MTPLX_CHAT_TURN_SEGMENTS", raising=False)
    return fresh


TOOLS = [
    {"type": "function", "function": {"name": name, "description": f"The {name} tool.", "parameters": {"type": "object"}}}
    for name in ("read", "bash")
]
PIECES = (
    "The canal lock opened at dawn.", "part the art", "Café crème, naïve façade", "日本語のテキスト", "😀👍🏽👨\u200d👩\u200d👧 🇳🇱",
    "zero\u200bwidth\ufeffbom", "e\u0301 a\u0308", "tabs\tand  spaces   ", "line ends\r\n", "\n\n\n", "partial <|end_mess and |end_message|> pieces",
    "< |end_message|>", "", " ", "0123456789" * 4, "=" * 60,
)


def text(rng):
    return rng.choice([" ", "\n", "\n\n", ""]).join(rng.choice(PIECES) for _ in range(rng.randint(1, 5)))


def random_chat(seed):
    """A chat as clients send it: calls answered in order, out of order, twice, under a name of their own or not at all."""
    rng = random.Random(seed)
    chat = [{"role": rng.choice(["system", "developer"]), "content": text(rng)}] if seed % 3 else []
    known = []
    for _ in range(rng.randint(2, 8)):
        chat.append({"role": "user", "content": text(rng)})
        for _ in range(rng.randint(0, 3)):
            calls = []
            for _ in range(rng.randint(0, 3)):
                # Some clients number their calls anew in every answer, so an id can come again.
                called = f"call_{rng.randint(0, 12)}"
                known.append(called)
                arguments = {"path": text(rng), "n": rng.randint(0, 9)}
                calls.append({"id": called, "type": "function", "function": {
                    "name": rng.choice(["read", "bash"]), "arguments": rng.choice([arguments, json.dumps(arguments)])}})
            answer = {"role": "assistant", "content": text(rng)}
            if calls:
                answer["tool_calls"] = calls
            if rng.random() < 0.6:
                answer["reasoning_content"] = text(rng) or "x"
            chat.append(answer)
            for call in rng.sample(calls, len(calls)):
                result = {"role": "tool", "content": text(rng), "tool_call_id": call["id"]}
                if rng.random() < 0.2:
                    result["tool_call_id"] = rng.choice(["nobody", *known])
                if rng.random() < 0.2:
                    result["name"] = rng.choice(["own", ""])
                chat.append(result)
    return chat


def encode(tok, chat, *, thinking=True, tools=TOOLS, seen=None):
    messages = [oa.ChatMessage(**message) for message in chat]
    return list(oa._encode_messages(
        tok, messages, enable_thinking=thinking, reasoning_effort="high", tools=tools,
        tool_prompt_mode="hybrid", template_observability=seen if seen is not None else {},
    ))


def in_one_call(tok, chat, monkeypatch, *, thinking=True, tools=TOOLS):
    """The old way: the template finds the names, the tokenizer reads the whole text."""
    with monkeypatch.context() as patch:
        patch.setattr(protocol, "name_results", lambda messages, template: None)
        return list(protocol.encode(
            tok, [oa.ChatMessage(**message) for message in chat], tools=tools, effort="high", thinking=thinking,
            strip_reasoning=False, add_generation_prompt=True,
        ))


def test_random_chats_have_the_ids_of_one_call(tok, monkeypatch):
    for seed in range(60):
        chat = random_chat(seed)
        for end in sorted({len(chat) // 2, len(chat) - 1, len(chat)} - {0}):
            # Without thinking and tools the prompt ends with the opening of the answer.
            asked = {"thinking": bool(seed % 4), "tools": TOOLS if seed % 3 else None}
            assert encode(tok, chat[:end], **asked) == in_one_call(
                tok, chat[:end], monkeypatch, **asked
            ), f"seed {seed}, {end} messages"


def test_a_next_turn_tokenizes_only_what_is_new(tok):
    chat = [message for seed in range(1, 9) for message in random_chat(seed) if message["role"] != "developer"]
    encode(tok, chat)
    grown = [*chat, {"role": "assistant", "content": "Noted."}, {"role": "user", "content": "And now?"}]
    seen: dict = {}
    ids = encode(tok, grown, seen=seen)
    counts = seen["chat_segment_memo"]
    # The end of the old text, the answer, the question.
    assert counts["misses"] <= 3 and counts["hits"] >= len(chat) - 3, counts
    assert counts["reused_tokens"] > 0.95 * len(ids)


def test_the_cut_is_proven_on_the_tokenizer_itself(tok):
    enabled, reason = oa._chat_turn_segments_proven(tok)
    assert enabled, reason
    probes = oa._chat_turn_segment_probes(tok)
    assert all("<|im_start|>" not in probe and END in probe for probe in probes)


@pytest.mark.parametrize("more", [("abc" + END, {}), (END + "x", {"lstrip": True})])
def test_a_token_that_runs_into_the_marker_forbids_the_cut(more, monkeypatch):
    tok = small_tokenizer(more)
    enabled, reason = oa._chat_turn_segments_proven(tok)
    assert not enabled and END in reason
    chat = random_chat(4)
    seen: dict = {}
    assert encode(tok, chat, seen=seen) == in_one_call(tok, chat, monkeypatch)
    assert "chat_segment_memo" not in seen


def test_the_other_models_keep_their_marker():
    tok = small_tokenizer()
    tok.inkling_protocol = False
    assert oa._chat_turn_marker(tok) == "<|im_start|>" and not oa._chat_turn_segments_proven(tok)[0]


def test_a_result_carries_the_name_of_its_call():
    def call(called, name):
        return {"id": called, "type": "function", "function": {"name": name, "arguments": {}}}

    def chat():
        return [
            {"role": "assistant", "tool_calls": [call("a", "read"), call("b", "bash")]},
            {"role": "tool", "tool_call_id": "b", "content": ""},
            {"role": "tool", "tool_call_id": "a", "content": "", "name": "own"},
            {"role": "tool", "tool_call_id": "c", "content": ""},
            {"role": "tool", "content": ""},
            {"role": "user", "tool_call_id": "a", "content": ""},
            {"role": "assistant", "tool_calls": [call("b", "read")]},
        ]

    named = chat()
    protocol.name_results(named, TEMPLATE)
    # An id that comes twice: the template writes both names, one after the other.
    assert [message.get("name") for message in named] == [None, "bashread", "own", None, None, None, None]
    for template in (None, {"default": TEMPLATE}, "{{ messages }}", TEMPLATE.replace("message.name is defined and ", "")):
        left = chat()
        protocol.name_results(left, template)
        assert left == chat()


@needs_pack
def test_the_real_template_is_one_we_know():
    """Otherwise the names would silently be searched again."""
    named = [
        {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "read", "arguments": {}}}]},
        {"role": "tool", "tool_call_id": "a", "content": "ok"},
    ]
    protocol.name_results(named, real_tokenizer().chat_template)
    assert named[1]["name"] == "read"
