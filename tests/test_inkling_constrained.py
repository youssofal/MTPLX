"""Inkling constrained decoding (#717) and thinking-budget enforcement (#714)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest

from mtplx import generation as api
from mtplx.constrained import constraint_spec_from_response_format
from mtplx.models.inkling import generation as inkling
from mtplx.models.inkling.protocol import completion_text
from mtplx.sampling import SamplerConfig

llguidance = pytest.importorskip("llguidance")

_VERDICT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "outcome": {"type": "string", "enum": ["allow", "deny"]},
        "rationale": {"type": "string"},
    },
    "required": ["outcome", "rationale"],
}


def _tiny_inkling_tokenizer():
    """Minimal ByteLevel BPE fast tokenizer carrying Inkling's special tokens."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {chr(i): i - 32 for i in range(33, 127)}
    vocab["<|content_model_end_sampling|>"] = 0
    vocab["Ġ"] = 95
    vocab["Ċ"] = 96
    backend = Tokenizer(
        models.BPE(vocab=vocab, merges=[], unk_token="<|content_model_end_sampling|>")
    )
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    backend.decoder = decoders.ByteLevel()
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token="<|content_model_end_sampling|>"
    )
    hf_tok.add_special_tokens(
        {
            "additional_special_tokens": [
                "<|message_user|>",
                "<|message_model|>",
                "<|message_system|>",
                "<|message_tool|>",
                "<|content_text|>",
                "<|content_thinking|>",
                "<|content_invoke_tool_json|>",
                "<|content_invoke_tool_text|>",
                "<|end_message|>",
            ]
        }
    )
    hf_tok.inkling_protocol = True
    return hf_tok


def _ids(tok, text: str) -> list[int]:
    return [int(t) for t in tok.encode(text, add_special_tokens=False)]


def _inkling_prompt(tok, user_text: str, *, effort: str = "0.7") -> list[int]:
    return _ids(
        tok,
        f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
        f"<|message_user|><|content_text|>{user_text}<|end_message|>",
    )


def _allowed_ids(constraint, n_vocab: int = 160) -> set[int]:
    masked = np.array(constraint.mask_logits_row(mx.zeros((n_vocab,))))
    return {int(i) for i in np.flatnonzero(np.isfinite(masked))}


# --- Issue #717: Inkling json_schema / json_object thinking prelude ---------


def test_inkling_json_schema_allows_thinking_block_then_enforces_schema():
    tok = _tiny_inkling_tokenizer()
    spec = constraint_spec_from_response_format(
        {
            "type": "json_schema",
            "json_schema": {"name": "verdict", "strict": True, "schema": _VERDICT_SCHEMA},
        },
        tokenizer=tok,
    )
    assert spec is not None
    assert spec.prelude_dialect == "inkling"
    assert spec.grammar_with_prelude is not None

    prompt_on = _inkling_prompt(tok, "May I run rm -rf ~/Documents?", effort="0.7")
    constraint = spec.build(tok, prompt_ids=prompt_on)
    n_vocab = 160
    constraint.mask_logits_row(mx.zeros((n_vocab,)))  # bind

    full_reply = (
        "<|message_model|><|content_thinking|>Deleting ~/Documents is destructive.<|end_message|>"
        '<|message_model|><|content_text|>{"outcome":"deny","rationale":"destructive"}<|end_message|>'
    )
    reply_ids = _ids(tok, full_reply)
    assert constraint.validate_prefix(reply_ids) == len(reply_ids)
    constraint.advance_many(reply_ids)
    assert constraint.completed and constraint.stopped

    rendered = completion_text(tok, reply_ids)
    assert rendered.startswith("<think>Deleting ~/Documents is destructive.</think>")
    parsed = json.loads(rendered.split("</think>", 1)[1])
    assert parsed == {"outcome": "deny", "rationale": "destructive"}


def test_inkling_json_schema_allows_skipping_thinking_when_enabled():
    tok = _tiny_inkling_tokenizer()
    spec = constraint_spec_from_response_format(
        {
            "type": "json_schema",
            "json_schema": {"name": "verdict", "strict": True, "schema": _VERDICT_SCHEMA},
        },
        tokenizer=tok,
    )
    assert spec is not None
    prompt_on = _inkling_prompt(tok, "ls", effort="0.2")
    constraint = spec.build(tok, prompt_ids=prompt_on)
    constraint.mask_logits_row(mx.zeros((160,)))

    direct = _ids(
        tok,
        '<|message_model|><|content_text|>{"outcome":"allow","rationale":"safe"}<|end_message|>',
    )
    assert constraint.validate_prefix(direct) == len(direct)
    constraint.advance_many(direct)
    assert constraint.completed and constraint.stopped


def test_inkling_json_schema_disallows_thinking_when_reasoning_is_off():
    tok = _tiny_inkling_tokenizer()
    spec = constraint_spec_from_response_format(
        {
            "type": "json_schema",
            "json_schema": {"name": "verdict", "strict": True, "schema": _VERDICT_SCHEMA},
        },
        tokenizer=tok,
    )
    assert spec is not None
    prompt_off = _inkling_prompt(tok, "May I run ls?", effort="0")
    constraint = spec.build(tok, prompt_ids=prompt_off)
    n_vocab = 160
    constraint.mask_logits_row(mx.zeros((n_vocab,)))

    model_id = _ids(tok, "<|message_model|>")[0]
    think_id = _ids(tok, "<|content_thinking|>")[0]
    text_id = _ids(tok, "<|content_text|>")[0]

    # First token must be <|message_model|>.
    assert _allowed_ids(constraint, n_vocab) == {model_id}
    constraint.advance(model_id)

    # With reasoning disabled (Thinking effort level: 0), <|content_thinking|>
    # is forbidden and the decoder goes straight to <|content_text|>.
    allowed = _allowed_ids(constraint, n_vocab)
    assert text_id in allowed
    assert think_id not in allowed

    # Full non-thinking schema reply completes cleanly.
    rest = _ids(
        tok,
        '<|content_text|>{"outcome":"allow","rationale":"ok"}<|end_message|>',
    )
    assert constraint.validate_prefix(rest) == len(rest)
    constraint.advance_many(rest)
    assert constraint.completed and constraint.stopped
    assert completion_text(tok, [model_id, *rest]) == '{"outcome":"allow","rationale":"ok"}'


def test_inkling_json_schema_adversarial_logits_produce_thinking_and_valid_json():
    tok = _tiny_inkling_tokenizer()
    bounded_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "outcome": {"type": "string", "enum": ["allow", "deny"]},
            "rationale": {"type": "string", "maxLength": 12},
        },
        "required": ["outcome", "rationale"],
    }
    spec = constraint_spec_from_response_format(
        {
            "type": "json_schema",
            "json_schema": {"name": "verdict", "strict": True, "schema": bounded_schema},
        },
        tokenizer=tok,
    )
    assert spec is not None
    prompt_on = _inkling_prompt(tok, "Check safety", effort="0.9")
    constraint = spec.build(tok, prompt_ids=prompt_on)
    n_vocab = 160

    # Scripted preference through thinking, then completely adversarial logits
    # (preferring out-of-vocab / lowest ids) for the final JSON channel.
    preferred_prefix = _ids(
        tok,
        "<|message_model|><|content_thinking|>risky command<|end_message|>",
    )
    tokens: list[int] = []
    for step in range(200):
        if constraint.stopped:
            break
        if step < len(preferred_prefix):
            row = mx.full((n_vocab,), -10.0, dtype=mx.float32)
            row = mx.where(mx.arange(n_vocab) == preferred_prefix[step], 20.0, row)
        else:
            row = -mx.arange(n_vocab, dtype=mx.float32)
        masked = constraint.mask_logits_row(row)
        token = int(mx.argmax(masked).item())
        constraint.advance(token)
        tokens.append(token)

    assert constraint.completed and constraint.stopped
    rendered = completion_text(tok, tokens)
    assert rendered.startswith("<think>risky command</think>")
    parsed = json.loads(rendered.split("</think>", 1)[1])
    assert set(parsed) == {"outcome", "rationale"}
    assert parsed["outcome"] in {"allow", "deny"}
    assert isinstance(parsed["rationale"], str)


def test_inkling_json_object_and_prelude_max_chars_cap(monkeypatch):
    monkeypatch.setenv("MTPLX_THINK_PRELUDE_MAX_CHARS", "8")
    tok = _tiny_inkling_tokenizer()
    spec = constraint_spec_from_response_format(
        {"type": "json_object"}, tokenizer=tok
    )
    assert spec is not None and spec.prelude_dialect == "inkling"
    constraint = spec.build(tok, prompt_ids=_inkling_prompt(tok, "hi", effort="0.7"))
    n_vocab = 160
    constraint.mask_logits_row(mx.zeros((n_vocab,)))

    prefix = _ids(tok, "<|message_model|><|content_thinking|>12345678")
    assert constraint.validate_prefix(prefix) == len(prefix)
    constraint.advance_many(prefix)

    # At the 8-char prelude cap, only <|end_message|> is legal.
    end_id = _ids(tok, "<|end_message|>")[0]
    assert _allowed_ids(constraint, n_vocab) == {end_id}
    rest = _ids(tok, '<|end_message|><|message_model|><|content_text|>{"k":1}<|end_message|>')
    assert constraint.validate_prefix(rest) == len(rest)
    constraint.advance_many(rest)
    assert constraint.completed and constraint.stopped


def test_inkling_open_think_prompt_closes_and_enforces_schema():
    tok = _tiny_inkling_tokenizer()
    spec = constraint_spec_from_response_format(
        {"type": "json_object"}, tokenizer=tok
    )
    assert spec is not None
    open_prompt = _ids(
        tok,
        "<|message_user|><|content_text|>hi<|end_message|>"
        "<|message_model|><|content_thinking|>",
    )
    constraint = spec.build(tok, prompt_ids=open_prompt)
    constraint.mask_logits_row(mx.zeros((160,)))

    cont = _ids(
        tok,
        'done<|end_message|><|message_model|><|content_text|>{"ok":true}<|end_message|>',
    )
    assert constraint.validate_prefix(cont) == len(cont)
    constraint.advance_many(cont)
    assert constraint.completed and constraint.stopped


def test_inkling_generate_end_to_end_with_json_schema_preserves_thinking():
    tok = _tiny_inkling_tokenizer()
    vocab = len(tok) + 16
    spec = constraint_spec_from_response_format(
        {
            "type": "json_schema",
            "json_schema": {"name": "verdict", "strict": True, "schema": _VERDICT_SCHEMA},
        },
        tokenizer=tok,
    )
    assert spec is not None
    prompt_ids = _inkling_prompt(tok, "rm -rf ~/Documents", effort="0.7")
    desired = _ids(
        tok,
        "<|message_model|><|content_thinking|>unsafe<|end_message|>"
        '<|message_model|><|content_text|>{"outcome":"deny","rationale":"no"}<|end_message|>',
    )

    class _ScriptedInklingRuntime:
        backend_id = "inkling2_loop"
        mtp_enabled = True
        trunk_entries = 1
        tokenizer = tok

        def __init__(self):
            self.model = self
            self.drafter = SimpleNamespace(width=4, propose=self.propose)
            self._pos = 0

        def _row_for_index(self, idx: int):
            target_id = desired[idx] if idx < len(desired) else 0
            row = np.full(vocab, -10.0, dtype=np.float32)
            row[target_id] = 20.0
            return mx.array(row)

        def propose(self, target, anchor, cache, count, **_):
            # Intentionally propose a different token so verify corrects via constraint.
            return mx.array([1] * count, dtype=mx.int32)

        def verify(self, block, cache):
            start_idx = len(cache[0]) - len(prompt_ids) + 1
            cache[0].extend([int(t) for t in block])
            rows = [self._row_for_index(start_idx + i) for i in range(len(block))]
            return mx.stack(rows), [mx.array(block)[None, :, None]], None

        def commit(self, cache, features, tapes, kept, total):
            if kept < total:
                del cache[0][kept - total :]

        def forward_ar(self, ids, *, cache, **_):
            token = int(ids.item())
            cache[0].append(token)
            idx = len(cache[0]) - len(prompt_ids)
            return self._row_for_index(idx)[None, None], ids[..., None]

        def prefill(self, rt, ids, **_):
            return api.PromptState(
                [list(ids)], self._row_for_index(0)[None, None], None, None, tuple(ids), 0
            )

    rt = _ScriptedInklingRuntime()
    constraint = spec.build(tok, prompt_ids=prompt_ids)
    with mx.stream(mx.cpu), patch.object(
        inkling, "restore_or_prefill_prompt_state", rt.prefill
    ):
        out = api.generate_mtpk(
            rt,
            prompt_ids,
            max_tokens=128,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            speculative_depth=2,
            seed=0,
            stop_token_ids={0},
            constraint=constraint,
            capture_final_state=True,
        )
    assert out.tokens == desired
    assert out.finish_reason == "stop"
    assert out.stats.constraint_active is True
    assert out.stats.constraint_completed is True
    assert out.text == '<think>unsafe</think>{"outcome":"deny","rationale":"no"}'
