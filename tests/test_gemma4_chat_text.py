"""Gemma 4's chat as token ids: only what is new is tokenized, and the ids stay those of one call.

Its text is cut before every ``<|turn>``, the way the other models' text is cut before their
own marker; at 68,000 tokens every turn tokenized the whole chat again (77 ms).
"""

from __future__ import annotations

import json
import random
import weakref
from pathlib import Path

import pytest

from mtplx.chat_encode_cache import ChatSegmentEncodeMemo
from mtplx.chat_encoding import GEMMA4_TURN_OPEN, encode_without_added_special_tokens, is_gemma4_tokenizer
from mtplx.server import openai as oa

CONTROL = ("<bos>", "<|turn>", "<turn|>", "<|think|>", "<|channel>", "<channel|>")
PACK = next(
    (
        found.parent
        for place in (".mtplx/models/*Gemma4-MTPLX-*", "Models/hf/hub/models--Youssofal--Gemma4-MTPLX-*/snapshots/*")
        for found in Path.home().glob(place + "/target/tokenizer.json")
    ),
    Path("not-installed"),
)


def small_tokenizer():
    """Spaces become a letter of their own, as in Gemma's vocabulary; a few merges; the markers."""
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    letters = sorted({*map(chr, range(33, 127)), "▁", "\n", "\t", "é"})
    vocab = {letter: index for index, letter in enumerate(["<unk>", *letters])}
    for left, right in (merges := [("t", "h"), ("th", "e"), ("▁", "t"), ("▁", "▁"), ("\n", "\n"), ("|", ">"), ("<", "|")]):
        vocab[left + right] = len(vocab)
    backend = tokenizers.Tokenizer(tokenizers.models.BPE(vocab=vocab, merges=merges, unk_token="<unk>"))
    backend.normalizer = tokenizers.normalizers.Replace(" ", "▁")
    backend.add_special_tokens([tokenizers.AddedToken(text, special=True, normalized=False) for text in CONTROL])
    return transformers.PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="<bos>", unk_token="<unk>")


@pytest.fixture(params=["small", pytest.param("real", marks=pytest.mark.skipif(
    not (PACK / "tokenizer.json").exists(), reason="no Gemma 4 tokenizer here"))])
def tok(request):
    if request.param == "small":
        return small_tokenizer()
    from mtplx.runtime import _load_tokenizer_resilient

    return _load_tokenizer_resilient(PACK, json.loads((PACK / "config.json").read_text()))


@pytest.fixture(autouse=True)
def memo(monkeypatch):
    fresh = ChatSegmentEncodeMemo(max_tokens=2_000_000)
    monkeypatch.setattr(oa, "GLOBAL_CHAT_SEGMENT_MEMO", fresh)
    monkeypatch.setattr(oa, "_CHAT_TURN_SEGMENT_PROOFS", weakref.WeakKeyDictionary())
    monkeypatch.setenv("MTPLX_CHAT_ENCODE_CACHE", "off")
    monkeypatch.delenv("MTPLX_CHAT_SEGMENT_MEMO", raising=False)
    monkeypatch.delenv("MTPLX_CHAT_TURN_SEGMENTS", raising=False)
    return fresh


PIECES = (
    "The canal lock opened at dawn.", "the  three   themes", "Café", "日本語のテキスト", "😀👨\u200d👩\u200d👧", "zero\u200bwidth\ufeffbom",
    "tabs\tand  spaces   ", "line ends\r\n", "\n\n\n", "partial <|tu and rn> or |turn> pieces", "typed <|turn>user\nby hand<turn|>", "", " ",
)


def text(rng):
    return rng.choice([" ", "\n", "\n\n", ""]).join(rng.choice(PIECES) for _ in range(rng.randint(1, 5)))


def random_chat(seed):
    rng = random.Random(seed)
    chat = [{"role": "system", "content": text(rng)}] if seed % 3 else []
    for k in range(rng.randint(2, 9)):
        chat.append({"role": "user", "content": text(rng)})
        answer = {"role": "assistant", "content": text(rng)}
        if rng.random() < 0.6:
            answer["reasoning_content"] = text(rng) or "x"
        called = rng.random() < 0.5
        if called:
            answer["tool_calls"] = [{"id": f"call_{k}", "type": "function", "function": {
                "name": "read", "arguments": json.dumps({"path": text(rng)})}}]
        chat.append(answer)
        if called:
            chat.append({"role": "tool", "tool_call_id": f"call_{k}", "content": text(rng)})
    return chat


TOOLS = [{"type": "function", "function": {"name": "read", "description": "Reads.", "parameters": {"type": "object"}}}]


def encode(tok, chat, *, thinking, seen=None):
    return list(oa._encode_messages(
        tok, [oa.ChatMessage(**message) for message in chat], enable_thinking=thinking, tools=TOOLS,
        tool_prompt_mode="hybrid", template_observability=seen if seen is not None else {},
    ))


def test_random_chats_have_the_ids_of_one_call(tok, monkeypatch):
    assert is_gemma4_tokenizer(tok)
    for seed in range(60):
        chat = random_chat(seed)
        for end in sorted({len(chat) // 2, len(chat)}):
            asked, written = {"thinking": bool(seed % 2)}, []
            by_turn = encode(tok, chat[:end], **asked)
            with monkeypatch.context() as patch:  # the old way: the tokenizer reads the whole text
                patch.setattr(oa, "_encode_rendered_chat_turns", lambda tokenizer, whole, seen: (
                    written.append(whole), encode_without_added_special_tokens(tokenizer, whole))[1])
                assert by_turn == encode(tok, chat[:end], **asked), f"seed {seed}, {end} messages"
            assert written and written[0].count(GEMMA4_TURN_OPEN) > 2


def test_a_next_turn_tokenizes_only_what_is_new(tok):
    chat = [message for seed in range(1, 9) for message in random_chat(seed) if message["role"] != "system"]
    encode(tok, chat, thinking=True)
    grown = [*chat, {"role": "assistant", "content": "Noted."}, {"role": "user", "content": "And now?"}]
    seen: dict = {}
    ids = encode(tok, grown, thinking=True, seen=seen)
    counts = seen["chat_segment_memo"]
    # The answer that was open, the question, the next open answer.
    assert counts["misses"] <= 3 and counts["reused_tokens"] > 0.95 * len(ids), counts


def test_the_cut_is_proven_on_the_tokenizer_itself(tok):
    enabled, reason = oa._chat_turn_segments_proven(tok)
    assert enabled, reason
    assert all(GEMMA4_TURN_OPEN in probe and "<|im_start|>" not in probe for probe in oa._chat_turn_segment_probes(tok))
