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


# --- Issue #714: Inkling thinking_budget config & enforcement ---------------


def _inkling_guard_state(tok, argv=()):
    from mtplx.server import openai

    return SimpleNamespace(
        args=openai.parse_args(["--warmup-tokens", "0", *argv]),
        runtime=SimpleNamespace(tokenizer=tok, backend_id="inkling2_loop"),
    )


def test_thinking_guard_config_resolves_inkling_channel_markers_plain_and_tools(
    monkeypatch,
):
    from mtplx.server import openai

    monkeypatch.delenv("MTPLX_THINKING_BUDGET", raising=False)
    monkeypatch.delenv("MTPLX_THINKING_GUARD_SCOPE", raising=False)
    monkeypatch.setenv("MTPLX_THINKING_BRIDGE", "Done.")
    tok = _tiny_inkling_tokenizer()
    model_id = _ids(tok, "<|message_model|>")[0]
    think_id = _ids(tok, "<|content_thinking|>")[0]
    text_id = _ids(tok, "<|content_text|>")[0]
    end_id = _ids(tok, "<|end_message|>")[0]
    tool_json_id = _ids(tok, "<|content_invoke_tool_json|>")[0]
    bridge_ids = tuple(_ids(tok, "Done."))

    prompt = _inkling_prompt(tok, "Plan Minesweeper", effort="0.9")

    # Plain chat with client thinking_budget -> forces bridge + <|end_message|> +
    # <|message_model|> + <|content_text|>.
    plain = openai._thinking_guard_config_for_request(
        _inkling_guard_state(tok),
        prompt_ids=prompt,
        request_observability={
            "request_enable_thinking": True,
            "request_tool_count": 0,
            "request_thinking_budget": 300,
        },
    )
    assert plain is not None and plain.enabled is True
    assert plain.budget_tokens == 300
    assert plain.think_open_token == think_id
    assert plain.think_close_token == end_id
    assert plain.forced_close_ids == (*bridge_ids, end_id, model_id, text_id)
    assert plain.starts_in_think is False
    assert plain.mask_open_token == tool_json_id
    assert plain.mask_close_token == end_id

    # Request with tools declared -> forces bridge + <|end_message|> +
    # <|message_model|> (leaving channel opener free for text or tool call).
    agent = openai._thinking_guard_config_for_request(
        _inkling_guard_state(tok),
        prompt_ids=prompt,
        request_observability={
            "request_enable_thinking": True,
            "request_tool_count": 3,
            "request_thinking_budget": 300,
        },
    )
    assert agent is not None and agent.enabled is True
    assert agent.forced_close_ids == (*bridge_ids, end_id, model_id)

    # Disabled when request_enable_thinking is False.
    no_think = openai._thinking_guard_config_for_request(
        _inkling_guard_state(tok),
        prompt_ids=prompt,
        request_observability={
            "request_enable_thinking": False,
            "request_tool_count": 0,
            "request_thinking_budget": 300,
        },
    )
    assert no_think is None


def test_thinking_guard_config_inkling_env_and_operator_precedence(monkeypatch):
    from mtplx.server import openai

    tok = _tiny_inkling_tokenizer()
    prompt = _inkling_prompt(tok, "hi", effort="0.9")

    # Default off without client budget or operator opt-in.
    monkeypatch.delenv("MTPLX_THINKING_BUDGET", raising=False)
    monkeypatch.delenv("MTPLX_THINKING_GUARD_SCOPE", raising=False)
    assert (
        openai._thinking_guard_config_for_request(
            _inkling_guard_state(tok),
            prompt_ids=prompt,
            request_observability={
                "request_enable_thinking": True,
                "request_tool_count": 2,
                "request_reasoning_effort": "high",
            },
        )
        is None
    )

    # Operator --agent-thinking-budget auto works on Inkling agent requests.
    auto = openai._thinking_guard_config_for_request(
        _inkling_guard_state(tok, ["--agent-thinking-budget", "auto"]),
        prompt_ids=prompt,
        request_observability={
            "request_enable_thinking": True,
            "request_tool_count": 2,
            "request_reasoning_effort": "high",
        },
    )
    assert auto is not None and auto.budget_tokens == 6144

    # Operator env lowers a client cap, never raises it, and "off" disables it.
    monkeypatch.setenv("MTPLX_THINKING_BUDGET", "500")
    capped = openai._thinking_guard_config_for_request(
        _inkling_guard_state(tok),
        prompt_ids=prompt,
        request_observability={
            "request_enable_thinking": True,
            "request_tool_count": 0,
            "request_thinking_budget": 300,
        },
    )
    assert capped is not None and capped.budget_tokens == 300

    monkeypatch.setenv("MTPLX_THINKING_BUDGET", "200")
    lowered = openai._thinking_guard_config_for_request(
        _inkling_guard_state(tok),
        prompt_ids=prompt,
        request_observability={
            "request_enable_thinking": True,
            "request_tool_count": 0,
            "request_thinking_budget": 300,
        },
    )
    assert lowered is not None and lowered.budget_tokens == 200

    monkeypatch.setenv("MTPLX_THINKING_BUDGET", "off")
    disabled = openai._thinking_guard_config_for_request(
        _inkling_guard_state(tok),
        prompt_ids=prompt,
        request_observability={
            "request_enable_thinking": True,
            "request_tool_count": 0,
            "request_thinking_budget": 300,
        },
    )
    assert disabled is None

    # Scope=all + env opt-in covers plain chat on Inkling too.
    monkeypatch.setenv("MTPLX_THINKING_BUDGET", "256")
    monkeypatch.setenv("MTPLX_THINKING_GUARD_SCOPE", "all")
    scoped = openai._thinking_guard_config_for_request(
        _inkling_guard_state(tok),
        prompt_ids=prompt,
        request_observability={
            "request_enable_thinking": True,
            "request_tool_count": 0,
        },
    )
    assert scoped is not None and scoped.budget_tokens == 256

    # starts_in_think checks open vs closed thinking block accurately.
    closed_recent = _ids(
        tok,
        "<|message_model|><|content_thinking|>x<|end_message|>"
        "<|message_user|><|content_text|>q<|end_message|>",
    )
    open_tail = _ids(tok, "<|message_model|><|content_thinking|>wip")
    cfg_closed = openai._thinking_guard_config_for_request(
        _inkling_guard_state(tok),
        prompt_ids=closed_recent,
        request_observability={
            "request_enable_thinking": True,
            "request_tool_count": 0,
            "request_thinking_budget": 100,
        },
    )
    cfg_open = openai._thinking_guard_config_for_request(
        _inkling_guard_state(tok),
        prompt_ids=open_tail,
        request_observability={
            "request_enable_thinking": True,
            "request_tool_count": 0,
            "request_thinking_budget": 100,
        },
    )
    assert cfg_closed is not None and cfg_closed.starts_in_think is False
    assert cfg_open is not None and cfg_open.starts_in_think is True


class _ChannelAwareInklingRuntime:
    """Deterministic Inkling runtime stub whose next-token logits depend on
    which channel segment the history is currently in."""

    backend_id = "inkling2_loop"
    mtp_enabled = True
    trunk_entries = 1

    def __init__(self, tok, *, answer_text: str, prompt_len: int, tool_call: tuple[str, str] | None = None, natural_think_tokens: int | None = None):
        self.tokenizer = tok
        self.vocab = len(tok) + 16
        self.model = self
        self.drafter = SimpleNamespace(width=4, propose=self.propose)
        self.prompt_len = prompt_len
        self.model_id = _ids(tok, "<|message_model|>")[0]
        self.think_id = _ids(tok, "<|content_thinking|>")[0]
        self.text_id = _ids(tok, "<|content_text|>")[0]
        self.end_id = _ids(tok, "<|end_message|>")[0]
        self.tool_json_id = _ids(tok, "<|content_invoke_tool_json|>")[0]
        self.eos_id = 0
        self.think_char = _ids(tok, "t")[0]
        self.answer_ids = [*_ids(tok, answer_text), self.end_id, self.eos_id]
        self.tool_seq = (
            [
                *_ids(tok, tool_call[0]),
                self.tool_json_id,
                *_ids(tok, tool_call[1]),
                self.end_id,
                self.eos_id,
            ]
            if tool_call is not None
            else None
        )
        self.natural_think_tokens = natural_think_tokens

    def _scores_for_history(self, generated: list[int]) -> mx.array:
        row = np.full(self.vocab, -10.0, dtype=np.float32)
        if not generated:
            row[self.model_id] = 20.0
            return mx.array(row)
        if len(generated) == 1 and generated[0] == self.model_id:
            row[self.think_id] = 20.0
            return mx.array(row)

        # Find current open channel segment in generated tokens.
        last_model = max((i for i, t in enumerate(generated) if t == self.model_id), default=-1)
        seg = generated[last_model + 1 :] if last_model >= 0 else generated

        # Right after <|message_model|> (second or later segment):
        if not seg:
            # Model still strongly wants to re-open thinking (to test reentry ban),
            # with tool call or <|content_text|> as runner-up.
            row[self.think_id] = 20.0
            if self.tool_seq is not None:
                row[self.tool_seq[0]] = 12.0
            else:
                row[self.text_id] = 12.0
            return mx.array(row)

        if seg[0] == self.think_id and self.end_id not in seg:
            think_count = len(seg) - 1
            if self.natural_think_tokens is not None and think_count >= self.natural_think_tokens:
                row[self.end_id] = 20.0
            else:
                row[self.think_char] = 20.0
            return mx.array(row)

        if seg[0] == self.text_id and self.end_id not in seg:
            pos = len(seg) - 1
            target = self.answer_ids[pos] if pos < len(self.answer_ids) else self.eos_id
            row[target] = 20.0
            return mx.array(row)

        if self.tool_seq is not None and seg[0] == self.tool_seq[0] and self.end_id not in seg:
            pos = len(seg)
            target = self.tool_seq[pos] if pos < len(self.tool_seq) else self.eos_id
            row[target] = 20.0
            return mx.array(row)

        # After a closed thinking segment: open next model segment or finish after answer/tool.
        if seg and seg[-1] == self.end_id:
            if seg[0] == self.think_id:
                row[self.model_id] = 20.0
            else:
                row[self.eos_id] = 20.0
            return mx.array(row)

        row[self.eos_id] = 20.0
        return mx.array(row)

    def propose(self, target, anchor, cache, count, **_):
        # Propose the current thinking char repeatedly so the draft matches
        # during thinking and mismatches once the guard forces close/answer.
        return mx.array([self.think_char] * count, dtype=mx.int32)

    def verify(self, block, cache):
        block_ids = [int(t) for t in block]
        base_gen = list(cache[0][self.prompt_len :])
        rows = []
        for idx, tok_id in enumerate(block_ids):
            rows.append(self._scores_for_history(base_gen + block_ids[: idx + 1]))
        cache[0].extend(block_ids)
        return mx.stack(rows), [mx.array(block_ids)[None, :, None]], None

    def commit(self, cache, features, tapes, kept, total):
        if kept < total:
            del cache[0][kept - total :]

    def forward_ar(self, ids, *, cache, **_):
        token = int(ids.item())
        cache[0].append(token)
        gen = list(cache[0][self.prompt_len :])
        return self._scores_for_history(gen)[None, None], ids[..., None]

    def prefill(self, rt, ids, **_):
        return api.PromptState(
            [list(ids)], self._scores_for_history([])[None, None], None, None, tuple(ids), 0
        )


@pytest.mark.parametrize("temperature", [0.0, 0.7])
def test_inkling_thinking_budget_closes_cleanly_and_outputs_answer(
    monkeypatch, temperature
):
    from mtplx.server import openai

    monkeypatch.delenv("MTPLX_THINKING_BUDGET", raising=False)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    monkeypatch.setenv("MTPLX_THINKING_BRIDGE", "Stop.")

    tok = _tiny_inkling_tokenizer()
    prompt_ids = _inkling_prompt(tok, "Plan Minesweeper", effort="0.9")
    config = openai._thinking_guard_config_for_request(
        _inkling_guard_state(tok),
        prompt_ids=prompt_ids,
        request_observability={
            "request_enable_thinking": True,
            "request_tool_count": 0,
            "request_thinking_budget": 5,
        },
    )
    assert config is not None

    rt = _ChannelAwareInklingRuntime(
        tok, answer_text="Minesweeper files: App.swift", prompt_len=len(prompt_ids)
    )
    streamed: list[int] = []
    sampler = SamplerConfig(temperature=temperature, top_p=1.0, top_k=0)
    with mx.stream(mx.cpu), patch.object(
        inkling, "restore_or_prefill_prompt_state", rt.prefill
    ):
        out = api.generate_mtpk(
            rt,
            prompt_ids,
            max_tokens=96,
            sampler=sampler,
            speculative_depth=3,
            seed=7,
            stop_token_ids={0},
            token_callback=streamed.extend,
            capture_final_state=True,
            thinking_guard=config,
        )

    assert out.finish_reason == "stop"
    assert out.text == "<think>tttttStop.</think>Minesweeper files: App.swift"
    tg = out.stats.thinking_guard
    assert tg["enabled"] is True
    assert tg["budget_tokens"] == 5
    assert tg["engaged"] == "budget"
    assert tg["forced_emitted"] == len(config.forced_close_ids)
    assert tg["closed_at"] is not None
    # KV cache stays exact across forced-close rejections and final state capture.
    assert out.final_state is not None
    assert out.final_state.final_trunk_cache == [[*prompt_ids, *out.tokens]]
    assert streamed == [t for t in out.tokens if t != 0]


def test_inkling_thinking_budget_with_tools_allows_tool_call_and_bans_reentry(
    monkeypatch,
):
    from mtplx.server import openai

    monkeypatch.delenv("MTPLX_THINKING_BUDGET", raising=False)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    monkeypatch.setenv("MTPLX_THINKING_BRIDGE", "Act.")

    tok = _tiny_inkling_tokenizer()
    prompt_ids = _inkling_prompt(tok, "Inspect workspace", effort="0.9")
    config = openai._thinking_guard_config_for_request(
        _inkling_guard_state(tok),
        prompt_ids=prompt_ids,
        request_observability={
            "request_enable_thinking": True,
            "request_tool_count": 2,
            "request_thinking_budget": 4,
        },
    )
    assert config is not None

    rt = _ChannelAwareInklingRuntime(
        tok,
        answer_text="unused",
        prompt_len=len(prompt_ids),
        tool_call=("ls", '{"name":"ls","args":{"path":"."}}'),
    )
    with mx.stream(mx.cpu), patch.object(
        inkling, "restore_or_prefill_prompt_state", rt.prefill
    ):
        out = api.generate_mtpk(
            rt,
            prompt_ids,
            max_tokens=96,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            speculative_depth=2,
            seed=0,
            stop_token_ids={0},
            thinking_guard=config,
        )

    assert out.finish_reason == "stop"
    assert (
        out.text
        == '<think>ttttAct.</think><tool_call>{"name":"ls","arguments":{"path":"."}}</tool_call>'
    )
    assert out.stats.thinking_guard["engaged"] == "budget"
    assert out.stats.thinking_guard["reentry_banned_positions"] >= 1


def test_inkling_thinking_budget_natural_close_below_budget_is_bit_exact(monkeypatch):
    from mtplx.server import openai

    monkeypatch.delenv("MTPLX_THINKING_BUDGET", raising=False)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")

    tok = _tiny_inkling_tokenizer()
    prompt_ids = _inkling_prompt(tok, "Quick question", effort="0.7")
    config = openai._thinking_guard_config_for_request(
        _inkling_guard_state(tok),
        prompt_ids=prompt_ids,
        request_observability={
            "request_enable_thinking": True,
            "request_tool_count": 0,
            "request_thinking_budget": 20,
        },
    )
    assert config is not None

    def run(guard_cfg):
        rt = _ChannelAwareInklingRuntime(
            tok,
            answer_text="42",
            prompt_len=len(prompt_ids),
            natural_think_tokens=3,
        )
        # Allow natural transition from <|message_model|> -> <|content_text|> after closing thinking.
        orig = rt._scores_for_history

        def natural_scores(gen):
            if gen and gen[-1] == rt.model_id and rt.end_id in gen:
                row = np.full(rt.vocab, -10.0, dtype=np.float32)
                row[rt.text_id] = 20.0
                return mx.array(row)
            return orig(gen)

        rt._scores_for_history = natural_scores
        with mx.stream(mx.cpu), patch.object(
            inkling, "restore_or_prefill_prompt_state", rt.prefill
        ):
            return api.generate_mtpk(
                rt,
                prompt_ids,
                max_tokens=64,
                sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
                speculative_depth=3,
                seed=0,
                stop_token_ids={0},
                thinking_guard=guard_cfg,
            )

    baseline = run(None)
    guarded = run(config)
    assert guarded.tokens == baseline.tokens
    assert guarded.text == "<think>ttt</think>42"
    assert guarded.stats.thinking_guard["engaged"] is None
    assert guarded.stats.thinking_guard["natural_closes"] == 1
    assert guarded.stats.thinking_guard["think_tokens"] == 3


def test_inkling_thinking_budget_cuts_gpu_device_packet_at_exact_budget(monkeypatch):
    """When the fast GPU decision route accepts a multi-token packet that crosses
    the thinking budget mid-packet, Inkling stops accepting unsteered GPU tokens
    at the budget token, switches to host steering for the forced close + ban
    window, and returns to the GPU device route once the guard goes dormant."""
    from mtplx.models.inkling.fast.round import Decision
    from mtplx.server import openai

    monkeypatch.delenv("MTPLX_THINKING_BUDGET", raising=False)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    monkeypatch.setenv("MTPLX_THINKING_BRIDGE", "B")
    monkeypatch.setenv("MTPLX_THINKING_REENTRY_BAN", "2")
    monkeypatch.setenv("MTPLX_INKLING_ROUND_PROGRAM", "0")

    tok = _tiny_inkling_tokenizer()
    prompt_ids = _inkling_prompt(tok, "Think", effort="0.9")
    config = openai._thinking_guard_config_for_request(
        _inkling_guard_state(tok),
        prompt_ids=prompt_ids,
        request_observability={
            "request_enable_thinking": True,
            "request_tool_count": 0,
            "request_thinking_budget": 3,
        },
    )
    assert config is not None

    rt = _ChannelAwareInklingRuntime(
        tok, answer_text="abcdef", prompt_len=len(prompt_ids)
    )
    device_decisions: list[list[int]] = []

    def fake_propose(drafter, model, anchor, draft_cache, count, **_):
        return mx.array([rt.think_char] * count, dtype=mx.int32), None

    def fake_decide(rows, proposed, **_):
        # Greedy target choices across the panel (simulating GPU packet).
        winners = [int(mx.argmax(rows[i]).item()) for i in range(int(rows.shape[0]))]
        props = [int(t) for t in proposed.tolist()]
        accepted = 0
        for p, w in zip(props, winners):
            if p == w:
                accepted += 1
            else:
                break
        dec = Decision(accepted=accepted, status=0, tokens=winners[: accepted + 1], accept_probability=[])
        device_decisions.append(dec.tokens)
        return dec

    with (
        mx.stream(mx.cpu),
        patch.object(inkling, "restore_or_prefill_prompt_state", rt.prefill),
        patch.object(inkling, "decision_route", lambda *a, **k: (True, None)),
        patch.object(
            inkling,
            "checked_device_draw",
            lambda row, **k: (int(mx.argmax(row).item()), True),
        ),
        patch.object(inkling.fast_draft, "propose", fake_propose),
        patch.object(inkling.fast_round, "decide", fake_decide),
        patch.object(inkling.fast_round, "read_packet", lambda pkt, w, settle=None: pkt),
        patch.object(inkling.nucleus, "request_words", lambda *a, **k: None),
    ):
        out = api.generate_mtpk(
            rt,
            prompt_ids,
            max_tokens=64,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            speculative_depth=3,
            seed=0,
            stop_token_ids={0},
            capture_final_state=True,
            thinking_guard=config,
        )

    assert out.finish_reason == "stop"
    # Budget was 3: even though the GPU packet accepted 4 thinking tokens,
    # only 3 't' tokens were kept before the forced bridge 'B'.
    assert out.text == "<think>tttB</think>abcdef"
    assert out.stats.thinking_guard["engaged"] == "budget"
    assert out.stats.thinking_guard["dormant"] is True
    assert out.final_state.final_trunk_cache == [[*prompt_ids, *out.tokens]]
    # Device rounds ran both before engagement and again after dormancy.
    assert out.stats.inkling_draft_sampling["device_round"]["rounds"] >= 2
    assert out.stats.inkling_draft_sampling["device_round"]["host_rounds"] >= 1


def test_inkling_thinking_budget_and_json_schema_compose_cleanly(monkeypatch):
    from mtplx.server import openai

    monkeypatch.delenv("MTPLX_THINKING_BUDGET", raising=False)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    monkeypatch.setenv("MTPLX_THINKING_BRIDGE", "Done.")
    monkeypatch.setenv("MTPLX_THINK_PRELUDE_MAX_CHARS", "100")

    tok = _tiny_inkling_tokenizer()
    prompt_ids = _inkling_prompt(tok, "Check safety", effort="0.9")
    spec = constraint_spec_from_response_format(
        {
            "type": "json_schema",
            "json_schema": {"name": "verdict", "strict": True, "schema": _VERDICT_SCHEMA},
        },
        tokenizer=tok,
    )
    assert spec is not None
    config = openai._thinking_guard_config_for_request(
        _inkling_guard_state(tok),
        prompt_ids=prompt_ids,
        request_observability={
            "request_enable_thinking": True,
            "request_tool_count": 0,
            "request_thinking_budget": 4,
        },
    )
    assert config is not None

    rt = _ChannelAwareInklingRuntime(
        tok,
        answer_text='{"outcome":"deny","rationale":"risky"}',
        prompt_len=len(prompt_ids),
    )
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
            thinking_guard=config,
        )

    assert out.finish_reason == "stop"
    assert out.stats.constraint_completed is True
    assert out.stats.thinking_guard["engaged"] == "budget"
    assert out.text == '<think>ttttDone.</think>{"outcome":"deny","rationale":"risky"}'

    # Early grammar prelude cap firing mid-bridge must never inject bridge
    # characters into the constrained JSON answer.
    monkeypatch.setenv("MTPLX_THINK_PRELUDE_MAX_CHARS", "6")
    spec_tight = constraint_spec_from_response_format(
        {
            "type": "json_schema",
            "json_schema": {"name": "verdict", "strict": True, "schema": _VERDICT_SCHEMA},
        },
        tokenizer=tok,
    )
    assert spec_tight is not None
    rt2 = _ChannelAwareInklingRuntime(
        tok,
        answer_text='{"outcome":"allow","rationale":"ok"}',
        prompt_len=len(prompt_ids),
    )
    with mx.stream(mx.cpu), patch.object(
        inkling, "restore_or_prefill_prompt_state", rt2.prefill
    ):
        out2 = api.generate_mtpk(
            rt2,
            prompt_ids,
            max_tokens=128,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            speculative_depth=2,
            seed=0,
            stop_token_ids={0},
            constraint=spec_tight.build(tok, prompt_ids=prompt_ids),
            thinking_guard=config,
        )

    assert out2.finish_reason == "stop"
    assert out2.stats.constraint_completed is True
    think_part, json_part = out2.text.split("</think>", 1)
    assert think_part == "<think>ttttDo"
    assert json.loads(json_part) == {"outcome": "allow", "rationale": "ok"}

