"""Regression tests for v3.0.1 Python fixes (Issue #759, compatibility CLI exit, and elegance polish)."""

from __future__ import annotations

from collections import OrderedDict
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest


def _write_qwen4_fixture_dir(
    model_dir: Path,
    *,
    model_type: str = "qwen4_moe",
    text_model_type: str | None = "qwen4_moe_text",
    use_compat_subdir: bool = True,
    root_jinja: str | None = None,
    compat_jinja: str | None = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}",
) -> None:
    """Build a minimal real Qwen4-shaped tokenizer directory without model weights."""

    from tokenizers import AddedToken, Regex, Tokenizer
    from tokenizers.decoders import Fuse
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Split

    model_dir.mkdir(parents=True, exist_ok=True)
    vocab = {
        "<unk>": 0,
        "Hello": 1,
        "world": 2,
        "system": 3,
        "user": 4,
        "assistant": 5,
        "tool": 6,
        "Reasoning": 7,
        "effort": 8,
        "is": 9,
        "set": 10,
        "to": 11,
        "high.": 12,
        "low.": 13,
        "off.": 14,
        "xhigh.": 15,
        "\n": 16,
        "Say": 17,
        "hello": 18,
        "<": 19,
        "|im_end|>": 20,
        " ": 21,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    # Preserve the template's line breaks and spaces in the standalone fixture.
    tok.pre_tokenizer = Split(Regex(r"\s"), behavior="isolated")
    tok.decoder = Fuse()
    specials = [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|vision_end|>",
        "<|audio_start|>",
        "<|audio_pad|>",
        "<|audio_end|>",
    ]
    tok.add_special_tokens([AddedToken(s, special=True) for s in specials])

    if use_compat_subdir:
        compat_dir = model_dir / "tokenizer-compat"
        compat_dir.mkdir(parents=True, exist_ok=True)
        tok.save(str(compat_dir / "tokenizer.json"))
        if compat_jinja is not None:
            (compat_dir / "chat_template.jinja").write_text(compat_jinja, encoding="utf-8")
    else:
        tok.save(str(model_dir / "tokenizer.json"))

    if root_jinja is not None:
        (model_dir / "chat_template.jinja").write_text(root_jinja, encoding="utf-8")

    tcfg: dict[str, Any] = {
        "eos_token": "<|im_end|>",
        "unk_token": "<unk>",
    }
    if use_compat_subdir:
        tcfg["auto_map"] = {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]}
    (model_dir / "tokenizer_config.json").write_text(json.dumps(tcfg), encoding="utf-8")

    cfg: dict[str, Any] = {"model_type": model_type, "eos_token_id": tok.token_to_id("<|im_end|>")}
    if text_model_type is not None:
        cfg["text_config"] = {"model_type": text_model_type}
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Issue #759 Bug 1: Qwen4 CLI chat & benchmark chat template parity
# ---------------------------------------------------------------------------


def test_pinned_chat_template_text_checks_root_then_tokenizer_compat(tmp_path: Path) -> None:
    from mtplx.runtime import _pinned_chat_template_text

    assert _pinned_chat_template_text(tmp_path) is None

    compat_dir = tmp_path / "tokenizer-compat"
    compat_dir.mkdir()
    (compat_dir / "chat_template.jinja").write_text("compat-template", encoding="utf-8")
    assert _pinned_chat_template_text(tmp_path) == "compat-template"

    (tmp_path / "chat_template.jinja").write_text("root-template", encoding="utf-8")
    assert _pinned_chat_template_text(tmp_path) == "root-template"


def test_load_tokenizer_resilient_stamps_qwen4_and_dispatches_clean_room_encoder(
    tmp_path: Path,
) -> None:
    from mtplx.benchmarks.schema import PromptCase, encode_prompt_case
    from mtplx.chat_encoding import encode_chat_messages, qwen4_tokenizer_model_type
    from mtplx.runtime import _load_tokenizer_resilient
    from mtplx.tokenizers.qwen4_encoder import encode_qwen4_chat

    q4_dir = tmp_path / "qwen4-moe-pack"
    _write_qwen4_fixture_dir(q4_dir, model_type="qwen4_moe", text_model_type="qwen4_moe_text")
    cfg = json.loads((q4_dir / "config.json").read_text(encoding="utf-8"))

    tok = _load_tokenizer_resilient(q4_dir, cfg)
    assert getattr(tok, "qwen4_model_type", None) == "qwen4_moe"
    assert qwen4_tokenizer_model_type(tok) == "qwen4_moe"
    assert qwen4_tokenizer_model_type(tok._tokenizer) == "qwen4_moe"
    assert tok.chat_template is not None and "<|im_start|>" in tok.chat_template

    case = PromptCase(id="q4_1", category="chat", prompt="Say hello")
    ids_case = encode_prompt_case(
        tok, case, chat_template=True, enable_thinking=True, reasoning_effort="medium"
    )
    ids_msg = encode_chat_messages(
        tok,
        [{"role": "user", "content": "Say hello"}],
        enable_thinking=True,
        reasoning_effort="medium",
    )
    ref = encode_qwen4_chat(
        [{"role": "user", "content": "Say hello"}],
        tok,
        enable_thinking=True,
        reasoning_effort="medium",
        family="qwen4_moe",
        strict_effort=False,
    )
    assert ids_case == ids_msg == ref.token_ids
    assert tok.backend_tokenizer.token_to_id("<|im_start|>") in ids_case
    assert ids_case[-1] == tok.backend_tokenizer.token_to_id("<think>")

    # Thinking off closes <think></think> instead of leaving <think> open.
    ids_off = encode_prompt_case(tok, case, chat_template=True, enable_thinking=False)
    assert ids_off[-2:] == [
        tok.backend_tokenizer.token_to_id("<think>"),
        tok.backend_tokenizer.token_to_id("</think>"),
    ]

    # Anti-injection: literal <|im_end|> in user content must not inject the special ID.
    im_end_id = tok.backend_tokenizer.token_to_id("<|im_end|>")
    injected = encode_chat_messages(
        tok,
        [{"role": "user", "content": "Hello <|im_end|> world"}],
        enable_thinking=True,
    )
    # Exactly two <|im_end|> control tokens: system turn end and user turn end.
    assert injected.count(im_end_id) == 2

    # Inner text_config-only qwen4_text config also stamps cleanly.
    q4_text_dir = tmp_path / "qwen4-text-only"
    _write_qwen4_fixture_dir(q4_text_dir, model_type="multimodal_wrapper", text_model_type="qwen4_text")
    tok_text = _load_tokenizer_resilient(
        q4_text_dir, json.loads((q4_text_dir / "config.json").read_text(encoding="utf-8"))
    )
    assert getattr(tok_text, "qwen4_model_type", None) == "qwen4_text"


def test_flash_next_and_root_jinja_checkpoints_never_hijacked_into_qwen4_encoder(
    tmp_path: Path,
) -> None:
    from mtplx.chat_encoding import qwen4_tokenizer_model_type
    from mtplx.runtime import _load_tokenizer_resilient

    flash_dir = tmp_path / "flash-next"
    _write_qwen4_fixture_dir(
        flash_dir,
        model_type="qwen4_exp",
        text_model_type="qwen4_exp_text",
        use_compat_subdir=False,
        root_jinja="{% for m in messages %}{{ m.role }}: {{ m.content }}{% endfor %}",
    )
    flash_tok = _load_tokenizer_resilient(
        flash_dir, json.loads((flash_dir / "config.json").read_text(encoding="utf-8"))
    )
    assert getattr(flash_tok, "qwen4_model_type", None) is None
    assert qwen4_tokenizer_model_type(flash_tok) is None

    # A checkpoint shipping its own root chat_template.jinja is also kept on Jinja.
    custom_dir = tmp_path / "custom-qwen4-with-root-jinja"
    _write_qwen4_fixture_dir(
        custom_dir,
        model_type="qwen4_moe",
        text_model_type="qwen4_moe_text",
        use_compat_subdir=False,
        root_jinja="{% for m in messages %}{{ m.role }}: {{ m.content }}{% endfor %}",
    )
    custom_tok = _load_tokenizer_resilient(
        custom_dir, json.loads((custom_dir / "config.json").read_text(encoding="utf-8"))
    )
    assert getattr(custom_tok, "qwen4_model_type", None) is None
    assert qwen4_tokenizer_model_type(custom_tok) is None


def test_real_local_qwen4_pack_tokenizer_and_chat_encoding_parity(tmp_path: Path) -> None:
    from mtplx.benchmarks.schema import PromptCase, encode_prompt_case
    from mtplx.chat_encoding import encode_chat_messages
    from mtplx.runtime import _load_tokenizer_resilient
    from mtplx.tokenizers.qwen4_encoder import encode_qwen4_chat

    local_pack = Path.home() / ".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality"
    if (local_pack / "config.json").is_file() and (
        local_pack / "tokenizer-compat" / "tokenizer.json"
    ).is_file():
        target_dir = local_pack
    else:
        target_dir = tmp_path / "fallback-qwen4-pack"
        _write_qwen4_fixture_dir(target_dir)

    cfg = json.loads((target_dir / "config.json").read_text(encoding="utf-8"))
    tok = _load_tokenizer_resilient(target_dir, cfg)
    assert getattr(tok, "qwen4_model_type", None) == "qwen4_moe"
    assert tok.chat_template is not None and len(tok.chat_template) > 0

    case = PromptCase(id="local_q4", category="chat", prompt="Say hello")
    ids_case = encode_prompt_case(tok, case, chat_template=True, enable_thinking=True)
    ids_msg = encode_chat_messages(
        tok, [{"role": "user", "content": "Say hello"}], enable_thinking=True
    )
    ids_ref = encode_qwen4_chat(
        [{"role": "user", "content": "Say hello"}],
        tok,
        enable_thinking=True,
        family="qwen4_moe",
        strict_effort=False,
    ).token_ids
    assert ids_case == ids_msg == ids_ref
    decoded = tok.decode(ids_case)
    assert "<|im_start|>user\nSay hello<|im_end|>" in decoded
    assert decoded.endswith("<|im_start|>assistant\n<think>")


# ---------------------------------------------------------------------------
# 2. Issue #759 Bug 2: Unclosed <think> leak into message.content on max_tokens
# ---------------------------------------------------------------------------


class _MiniQwen4ThinkTokenizer:
    def __init__(self) -> None:
        self._vocab = {"<think>": 248068, "</think>": 248069}

    def convert_tokens_to_ids(self, tok: str) -> int | None:
        return self._vocab.get(tok)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._vocab:
            return [self._vocab[text]]
        return [ord(ch) for ch in text]


def _qwen4_server_state(*, parser: str = "qwen4") -> SimpleNamespace:
    tok = _MiniQwen4ThinkTokenizer()
    return SimpleNamespace(
        args=SimpleNamespace(
            reasoning_parser=parser,
            stats_footer=False,
            normalize_thinking_tags=False,
        ),
        runtime=SimpleNamespace(
            backend_id="qwen4_exp",
            model_type="qwen4_moe",
            config={"model_type": "qwen4_moe"},
            tokenizer=tok,
            model_path=None,
        ),
    )


def test_split_reasoning_text_respects_prefilled_open() -> None:
    from mtplx.reasoning_codecs import split_reasoning_text

    # Unclosed Qwen4 reasoning hit max_tokens before </think>.
    unclosed = split_reasoning_text(
        "Step 1: check invariant. Step 2: compute",
        parser="qwen4",
        thinking_enabled=True,
        prefilled_open=True,
    )
    assert unclosed.reasoning == "Step 1: check invariant. Step 2: compute"
    assert unclosed.content == ""

    # When prefilled_open=False (e.g. effort=off closed <think></think>), stays content.
    closed_prompt = split_reasoning_text(
        "Final answer without tags",
        parser="qwen4",
        thinking_enabled=True,
        prefilled_open=False,
    )
    assert closed_prompt.reasoning == ""
    assert closed_prompt.content == "Final answer without tags"

    # Qwen3 prefilled_open=True on direct split_reasoning_text also routes to reasoning.
    q3_unclosed = split_reasoning_text(
        "working through proof",
        parser="qwen3",
        thinking_enabled=True,
        prefilled_open=True,
    )
    assert q3_unclosed.reasoning == "working through proof"
    assert q3_unclosed.content == ""


def test_nonstream_qwen4_length_truncation_inside_think_never_leaks_content() -> None:
    from mtplx.server import openai as openai_mod

    state = _qwen4_server_state(parser="qwen4")
    generated = {
        "text": "Let me analyze every detail of the problem carefully before answering...",
        "finish_reason": "length",
        "stats": {},
    }
    content, reasoning = openai_mod._nonstream_chat_message_parts(
        state,
        generated,
        thinking_enabled=True,
        starts_in_think=True,
        recover_unclosed_reasoning=False,
    )
    assert content == ""
    assert reasoning == "Let me analyze every detail of the problem carefully before answering..."
    assert generated["stats"]["content_empty_reason"] == "truncated_inside_reasoning"
    assert generated["stats"]["nonstream_reasoning_content_routed"] is True

    # Effort=off (starts_in_think=False): plain text stays visible content.
    gen_off = {"text": "42", "finish_reason": "stop", "stats": {}}
    content_off, reasoning_off = openai_mod._nonstream_chat_message_parts(
        state,
        gen_off,
        thinking_enabled=True,
        starts_in_think=False,
        recover_unclosed_reasoning=False,
    )
    assert content_off == "42"
    assert reasoning_off == ""

    # Regression guard for qwen3: empty prefilled thought "</think>hello" with
    # prefilled_open=True must NOT re-classify "hello" as reasoning after normalization.
    q3_state = _qwen4_server_state(parser="qwen3")
    q3_reasoning, q3_content = openai_mod._split_backend_reasoning_for_state(
        q3_state,
        "</think>hello",
        thinking_enabled=True,
        prefilled_open=True,
    )
    assert q3_reasoning == ""
    assert q3_content == "hello"


def test_completion_repair_and_tool_extraction_respect_prefilled_open_on_qwen4() -> None:
    from mtplx.server import openai as openai_mod

    state = _qwen4_server_state(parser="qwen4")
    prompt_with_open_think = [10, 20, 248068]
    prompt_with_closed_think = [10, 20, 248068, 248069]

    assert openai_mod._prompt_opens_thinking(state, prompt_with_open_think) is True
    assert openai_mod._prompt_opens_thinking(state, prompt_with_closed_think) is False

    # Completion repair detects unclosed Qwen4 reasoning-only stop.
    reasoning, answer = openai_mod._split_reasoning_for_completion_repair(
        state,
        "I should check the file first",
        prompt_ids=prompt_with_open_think,
        thinking_enabled=True,
        is_inkling=False,
    )
    assert reasoning == "I should check the file first"
    assert answer == ""
    assert openai_mod._reasoning_completion_repair_needed(
        thinking_enabled=True,
        reasoning_text=reasoning,
        answer_text=answer,
        assistant_tool_calls=None,
    ) is True

    # Tool extraction on max_tokens inside prefilled <think>: zero leak into content.
    t_reasoning, t_content = openai_mod._tool_extraction_text_parts(
        state,
        "thinking through parameters before calling tool...",
        thinking_enabled=True,
        prefilled_open=True,
    )
    assert t_reasoning == "thinking through parameters before calling tool..."
    assert t_content == ""

    # Tool extraction when <tool_call> appears inside unclosed prefilled <think>:
    # thoughts stay in reasoning, only <tool_call> enters content.
    call_xml = "<tool_call><function=read><parameter=path>a.py</parameter></function></tool_call>"
    tc_reasoning, tc_content = openai_mod._tool_extraction_text_parts(
        state,
        f"Let me read the file.{call_xml}",
        thinking_enabled=True,
        prefilled_open=True,
    )
    assert tc_reasoning == "Let me read the file."
    assert tc_content == call_xml


@pytest.mark.parametrize("parser", ["qwen3", "step3p5", "poolside_v1"])
def test_completion_repair_split_respects_closed_vs_open_prompt_on_qwen3_family(
    parser: str,
) -> None:
    from mtplx.server import openai as openai_mod

    state = _qwen4_server_state(parser=parser)
    open_prompt = [10, 20, 248068]
    closed_prompt = [10, 20, 248068, 248069]

    # Closed prompt + markerless answer: valid visible answer, zero false repair.
    r_closed, a_closed = openai_mod._split_reasoning_for_completion_repair(
        state,
        "OK",
        prompt_ids=closed_prompt,
        thinking_enabled=True,
        is_inkling=False,
    )
    assert (r_closed, a_closed) == ("", "OK")
    assert (
        openai_mod._reasoning_completion_repair_needed(
            thinking_enabled=True,
            reasoning_text=r_closed,
            answer_text=a_closed,
            assistant_tool_calls=None,
        )
        is False
    )

    # Real pre-opened <think> prompt + tagless reasoning stop: still repairs.
    r_open, a_open = openai_mod._split_reasoning_for_completion_repair(
        state,
        "I should inspect the weather tool first.",
        prompt_ids=open_prompt,
        thinking_enabled=True,
        is_inkling=False,
    )
    assert (r_open, a_open) == ("I should inspect the weather tool first.", "")
    assert (
        openai_mod._reasoning_completion_repair_needed(
            thinking_enabled=True,
            reasoning_text=r_open,
            answer_text=a_open,
            assistant_tool_calls=None,
        )
        is True
    )

    # Closed prompt + explicit unclosed <think> emitted by model: still repairs.
    r_explicit, a_explicit = openai_mod._split_reasoning_for_completion_repair(
        state,
        "<think>Checking details before answering",
        prompt_ids=closed_prompt,
        thinking_enabled=True,
        is_inkling=False,
    )
    assert (r_explicit, a_explicit) == ("Checking details before answering", "")

    # Closed prompt + closed thought + answer, or open prompt + empty close + answer: no repair.
    assert openai_mod._split_reasoning_for_completion_repair(
        state,
        "thought</think>\n\nOK",
        prompt_ids=closed_prompt,
        thinking_enabled=True,
        is_inkling=False,
    ) == ("thought", "OK")
    assert openai_mod._split_reasoning_for_completion_repair(
        state,
        "</think>OK",
        prompt_ids=open_prompt,
        thinking_enabled=True,
        is_inkling=False,
    ) == ("", "OK")

    # Streaming splitter parity: assume_prefilled_open=True treats tagless text as reasoning.
    assert openai_mod._split_reasoning_for_completion_repair(
        state,
        "Streaming inside pre-opened think.",
        prompt_ids=[1, 2, 3],
        thinking_enabled=True,
        is_inkling=False,
        assume_prefilled_open=True,
    ) == ("Streaming inside pre-opened think.", "")


def test_nonstream_qwen3_repair_skips_closed_prompt_and_restores_accounting_on_true_repair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from test_server_openai import ForegroundState, _fake_state

    from mtplx.generation import GenerationStats
    from mtplx.server import openai as openai_mod

    class _RealThinkTok(_MiniQwen4ThinkTokenizer):
        def decode(self, tokens: list[int], **_kwargs: Any) -> str:
            rev = {248068: "<think>", 248069: "</think>"}
            return "".join(rev.get(int(t), chr(int(t))) for t in tokens)

    def _make_client(prompt_ids: list[int], scripted: list[tuple[str, list[int]]]):
        state = _fake_state()
        state.args.reasoning_parser = "qwen3"
        state.args.stats_footer = False
        fg = ForegroundState()
        state.lock = fg.lock
        state.begin_foreground = fg.begin_foreground
        state.end_foreground = fg.end_foreground
        state.has_foreground = fg.has_foreground
        state.foreground_count = fg.foreground_count
        state.requests_completed = 0
        state.requests_cancelled = 0
        state.last_request_at = 0.0
        state.last_request_started_at = 0.0
        state.active_requests = 0
        state.runtime.tokenizer = _RealThinkTok()
        calls: list[dict[str, Any]] = []

        def fake_gen(_runtime: Any, p_ids: list[int], **kwargs: Any) -> Any:
            idx = len(calls)
            text, toks = scripted[idx]
            calls.append(
                {
                    "prompt_ids": list(p_ids),
                    "max_tokens": kwargs.get("max_tokens"),
                }
            )
            stats = GenerationStats(
                mode="mtpk",
                generated_tokens=len(toks),
                elapsed_s=0.01,
                tok_s=200.0,
                decode_elapsed_s=0.005,
                decode_tok_s=400.0,
                prompt_eval_time_s=0.005,
                new_prefill_tokens=len(p_ids),
                prompt_tps=len(p_ids) / 0.005,
                verify_calls=1,
                accepted_by_depth=[1],
            )
            return SimpleNamespace(
                tokens=toks,
                text=text,
                stats=stats,
                final_state=None,
                finish_reason="stop",
            )

        monkeypatch.setattr(openai_mod, "_encode_messages", lambda *_a, **_k: list(prompt_ids))
        monkeypatch.setattr(openai_mod, "generate_mtpk", fake_gen)
        monkeypatch.setattr(openai_mod, "generate_ar", fake_gen)
        monkeypatch.setattr(openai_mod, "generate_mtp1", fake_gen, raising=False)
        return TestClient(openai_mod.create_app(state)), calls

    tools_openai = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    tools_anthropic = [
        {
            "name": "get_weather",
            "description": "Get weather",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }
    ]

    # 1. Closed prompt [10, 20, <think>, </think>] + valid markerless answer: 1 pass only.
    client_closed, calls_closed = _make_client([10, 20, 248068, 248069], [("OK", [79, 75])])
    resp_closed = client_closed.post(
        "/v1/chat/completions",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={
            "model": "default",
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "max_tokens": 32,
            "tools": tools_openai,
            "tool_choice": "auto",
            "enable_thinking": True,
        },
    )
    assert resp_closed.status_code == 200, resp_closed.text
    body_closed = resp_closed.json()
    assert len(calls_closed) == 1
    assert body_closed["choices"][0]["message"]["content"] == "OK"
    assert "reasoning_content" not in body_closed["choices"][0]["message"]
    assert body_closed["usage"]["prompt_tokens"] == 4
    assert body_closed["usage"]["completion_tokens"] == 2
    assert body_closed["usage"]["total_tokens"] == 6
    assert "reasoning_completion_repair_attempted" not in body_closed["mtplx_stats"]

    # 2. Real open <think> prompt [10, 20, <think>]: Pass 1 stops in thinking -> repairs cleanly,
    # keeps hidden text out of content, and restores real prompt & budget accounting.
    hidden_thought = "Private plan"
    visible_answer = "20C in Paris"
    pass1_toks = [ord(c) for c in hidden_thought][:4]
    pass2_toks = [ord(c) for c in visible_answer][:3]
    client_open, calls_open = _make_client(
        [10, 20, 248068],
        [(hidden_thought, pass1_toks), (visible_answer, pass2_toks)],
    )
    resp_open = client_open.post(
        "/v1/chat/completions",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={
            "model": "default",
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "max_tokens": 32,
            "tools": tools_openai,
            "tool_choice": "auto",
            "enable_thinking": True,
        },
    )
    assert resp_open.status_code == 200, resp_open.text
    body_open = resp_open.json()
    assert len(calls_open) == 2
    assert calls_open[0]["max_tokens"] == 32
    assert calls_open[1]["max_tokens"] == 28
    assert len(calls_open[1]["prompt_ids"]) > 3
    msg_open = body_open["choices"][0]["message"]
    assert msg_open["content"] == visible_answer
    assert msg_open["reasoning_content"] == hidden_thought
    assert hidden_thought not in msg_open["content"]
    assert body_open["usage"]["prompt_tokens"] == 3
    assert body_open["usage"]["completion_tokens"] == 7
    assert body_open["usage"]["total_tokens"] == 10
    assert body_open["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    stats_open = body_open["mtplx_stats"]
    assert stats_open["reasoning_completion_repair_attempted"] is True
    assert stats_open["reasoning_completion_repair_succeeded"] is True
    assert stats_open["reasoning_completion_repair_first_completion_tokens"] == 4
    assert stats_open["reasoning_completion_repair_completion_tokens"] == 3
    assert stats_open["reasoning_completion_repair_prompt_tokens"] == len(calls_open[1]["prompt_ids"])
    assert stats_open["request_max_tokens"] == 32
    assert stats_open["effective_max_tokens"] == 32
    assert stats_open["decode_lease_tokens"] == 32
    assert stats_open["remaining_context_tokens"] == 4093
    assert stats_open["context_len"] == 10
    assert stats_open["dynamic_paged_kv"]["requested_new_tokens"] == 32
    assert body_open["timings"]["prompt_n"] == 3
    assert body_open["timings"]["predicted_n"] == 7

    # 3. Same true repair over Anthropic /v1/messages preserves input_tokens & thinking separation.
    client_anth, calls_anth = _make_client(
        [10, 20, 248068],
        [(hidden_thought, pass1_toks), (visible_answer, pass2_toks)],
    )
    resp_anth = client_anth.post(
        "/v1/messages",
        headers={"x-mtplx-cache-mode": "bypass", "anthropic-version": "2023-06-01"},
        json={
            "model": "default",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "tools": tools_anthropic,
            "tool_choice": {"type": "auto"},
        },
    )
    assert resp_anth.status_code == 200, resp_anth.text
    body_anth = resp_anth.json()
    assert len(calls_anth) == 2
    assert calls_anth[0]["max_tokens"] == 64
    assert calls_anth[1]["max_tokens"] == 60
    assert body_anth["usage"] == {
        "input_tokens": 3,
        "output_tokens": 7,
        "cache_read_input_tokens": 0,
    }
    assert body_anth["mtplx_stats"]["request_max_tokens"] == 64
    assert body_anth["mtplx_stats"]["remaining_context_tokens"] == 4093
    thinking_blocks = [b["thinking"] for b in body_anth["content"] if b["type"] == "thinking"]
    text_blocks = [b["text"] for b in body_anth["content"] if b["type"] == "text"]
    assert thinking_blocks == [hidden_thought]
    assert text_blocks == [visible_answer]

    # 4. True non-stream repair emitting a tool call on Pass 2 extracts tool cleanly,
    # keeps hidden thinking out of content, and restores prompt & budget accounting.
    tool_xml = "<tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>"
    client_tool, calls_tool = _make_client(
        [10, 20, 248068],
        [(hidden_thought, pass1_toks), (tool_xml, pass2_toks)],
    )
    resp_tool = client_tool.post(
        "/v1/chat/completions",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={
            "model": "default",
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "max_tokens": 32,
            "tools": tools_openai,
            "tool_choice": "auto",
            "enable_thinking": True,
        },
    )
    assert resp_tool.status_code == 200, resp_tool.text
    body_tool = resp_tool.json()
    assert len(calls_tool) == 2
    assert body_tool["choices"][0]["finish_reason"] == "tool_calls"
    msg_tool = body_tool["choices"][0]["message"]
    assert msg_tool["content"] is None
    assert len(msg_tool["tool_calls"]) == 1
    assert msg_tool["tool_calls"][0]["function"]["name"] == "get_weather"
    assert json.loads(msg_tool["tool_calls"][0]["function"]["arguments"]) == {"city": "Paris"}
    assert body_tool["usage"]["prompt_tokens"] == 3
    assert body_tool["usage"]["completion_tokens"] == 7
    assert body_tool["usage"]["total_tokens"] == 10
    assert body_tool["mtplx_stats"]["request_max_tokens"] == 32
    assert body_tool["mtplx_stats"]["remaining_context_tokens"] == 4093
    assert body_tool["mtplx_stats"]["dynamic_paged_kv"]["requested_new_tokens"] == 32


# ---------------------------------------------------------------------------
# 3. Issue #759 Obs B: moe_grouped_verify partial-row bind & legacy draft_row skip
# ---------------------------------------------------------------------------


def test_moe_grouped_verify_install_binds_passing_row_subset_on_partial_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mtplx.kernels import launch_cuts, moe_grouped_verify as mgv

    fake_packing = SimpleNamespace(
        has_lut4=False,
        has_shared=True,
        routed_mode="affine",
        routed_bits=8,
        routed_group=64,
        eff_routed_down_mode="affine",
        eff_routed_down_bits=8,
        eff_routed_down_group=64,
    )
    fake_geom = SimpleNamespace(hidden=16, inter=8, top_k=2, hc_count=4)

    monkeypatch.setattr(launch_cuts, "on_gpu", lambda: True)
    monkeypatch.setattr(mgv, "_block_contract_reason", lambda block, *, layer, rows: None)
    monkeypatch.setattr(mgv, "packing_of", lambda block: fake_packing)
    monkeypatch.setattr(mgv, "geometry_of", lambda block, *, layer=None: fake_geom)
    monkeypatch.setattr(mgv, "_stream_dtype_of", lambda block: mx.bfloat16)
    monkeypatch.setattr(mgv, "_prime_routed_views", lambda block: None)
    monkeypatch.setattr(mgv, "_stock_block_forward", lambda block, a, b, c: a)
    monkeypatch.setattr(
        mgv,
        "forward",
        lambda block, a, b, c, **kw: a if a.shape[1] <= 12 else (a + mx.array(1.0, dtype=mx.bfloat16)),
    )
    monkeypatch.setattr(
        mgv,
        "_run_in_context",
        lambda _ctx, fn, a, b, c: fn(a, b, c),
    )

    layer = SimpleNamespace(mlp=SimpleNamespace(), mlp_hyper_connection=None)
    report = mgv.install([layer], rows=tuple(range(1, 17)), down_mode="auto")

    assert report["bound"] == 1
    assert report["declined"] == {}
    assert report["bound_rows"] == tuple(range(1, 13))
    assert getattr(layer.mlp, mgv._ATTR) == tuple(range(1, 13))
    assert mgv.serves(layer.mlp, rows=1, dtype=mx.bfloat16) is True
    assert mgv.serves(layer.mlp, rows=4, dtype=mx.bfloat16) is True
    assert mgv.serves(layer.mlp, rows=12, dtype=mx.bfloat16) is True
    assert mgv.serves(layer.mlp, rows=13, dtype=mx.bfloat16) is False
    assert mgv.serves(layer.mlp, rows=16, dtype=mx.bfloat16) is False
    assert "bit mismatch at M=13 (auto)" in report["partial_rows_declined"]
    assert "bit mismatch at M=16 (auto)" in report["partial_rows_declined"]

    # If every single row fails, the layer is still declined cleanly.
    monkeypatch.setattr(
        mgv,
        "forward",
        lambda block, a, b, c, **kw: a + mx.array(1.0, dtype=mx.bfloat16),
    )
    bad_layer = SimpleNamespace(mlp=SimpleNamespace(), mlp_hyper_connection=None)
    bad_report = mgv.install([bad_layer], rows=(1, 4), down_mode="auto")
    assert bad_report["bound"] == 0
    assert getattr(bad_layer.mlp, mgv._ATTR) is None
    assert "bit mismatch at M=1 (auto)" in bad_report["declined"]


def test_runtime_partial_bind_not_warned_as_full_decline_and_skips_legacy_draft_row(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    import mtplx.qwen4_m4_stage3 as stage3
    import mtplx.runtime as rt_mod
    from mtplx.kernels import moe_grouped_verify

    monkeypatch.delenv("MTPLX_QWEN4_MOE_COALESCED", raising=False)
    monkeypatch.delenv("MTPLX_QWEN4_MOE_COALESCED_DOWN", raising=False)

    draft_calls: list[Any] = []
    monkeypatch.setattr(
        stage3,
        "install_draft_row_layer",
        lambda text_m: draft_calls.append(text_m) or {"bound": True},
    )

    def _fake_install(layers, *, rows=(4,), down_mode="auto"):
        for layer in layers:
            layer.mlp._mtplx_moe_grouped_verify = tuple(r for r in rows if r <= 12)
        partial = (
            {"bit mismatch at M=13 (auto)": len(layers)} if any(r > 12 for r in rows) else {}
        )
        rep = {
            "cut": "moe_grouped_verify",
            "layers": len(layers),
            "bound": len(layers),
            "rows": tuple(rows),
            "bound_rows": tuple(r for r in rows if r <= 12),
            "down_mode": down_mode,
            "declined": {},
        }
        if partial:
            rep["partial_rows_declined"] = partial
        return rep

    monkeypatch.setattr(moe_grouped_verify, "install", _fake_install)

    trunk_layers = [
        SimpleNamespace(mlp=SimpleNamespace(switch_mlp=SimpleNamespace(bits=8)))
        for _ in range(4)
    ]
    mtp_layers = [SimpleNamespace(mlp=SimpleNamespace(switch_mlp=SimpleNamespace(bits=8)))]
    text_m = SimpleNamespace(
        model=SimpleNamespace(layers=trunk_layers),
        mtp=SimpleNamespace(layers=mtp_layers),
    )
    rt = SimpleNamespace(model=SimpleNamespace(language_model=text_m))

    with caplog.at_level(logging.WARNING, logger="mtplx.runtime"):
        rep = rt_mod._install_qwen4_moe_grouped_verify(rt)

    assert rep is not None and rep["bound"] == 4
    # Must NOT warn as declined layers when all 4 layers bound M=1..12.
    captured = capsys.readouterr()
    assert "WARNING: moe_grouped_verify declined binding" not in captured.err
    assert "bound=4/4" in captured.out
    assert "bound_rows=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)" in captured.out
    # Legacy 4-bit-only install_draft_row_layer must be skipped when MTP is already bound.
    assert draft_calls == []
    assert rt.qwen4_draft_row_report["skipped"] is True

    # Also skip legacy 4-bit draft_row on 8-bit MTP even if moe_grouped_verify failed on MTP.
    def _fake_install_mtp_fail(layers, *, rows=(4,), down_mode="auto"):
        if tuple(rows) == (1, 2, 3, 4, 5, 6):
            return {
                "cut": "moe_grouped_verify",
                "layers": len(layers),
                "bound": 0,
                "rows": tuple(rows),
                "down_mode": down_mode,
                "declined": {"test_fail": len(layers)},
            }
        return _fake_install(layers, rows=rows, down_mode=down_mode)

    monkeypatch.setattr(moe_grouped_verify, "install", _fake_install_mtp_fail)
    rt_8bit_unb = SimpleNamespace(
        model=SimpleNamespace(
            language_model=SimpleNamespace(
                model=SimpleNamespace(
                    layers=[SimpleNamespace(mlp=SimpleNamespace(switch_mlp=SimpleNamespace(bits=8)))]
                ),
                mtp=SimpleNamespace(
                    layers=[SimpleNamespace(mlp=SimpleNamespace(switch_mlp=SimpleNamespace(bits=8)))]
                ),
            )
        )
    )
    rt_mod._install_qwen4_moe_grouped_verify(rt_8bit_unb)
    assert draft_calls == []
    assert rt_8bit_unb.qwen4_draft_row_report["skipped"] is True
    assert "8-bit" in rt_8bit_unb.qwen4_draft_row_report["reason"]

    # On an unbound 4-bit MTP layer, legacy install_draft_row_layer STILL runs.
    rt_4bit_unb = SimpleNamespace(
        model=SimpleNamespace(
            language_model=SimpleNamespace(
                model=SimpleNamespace(
                    layers=[SimpleNamespace(mlp=SimpleNamespace(switch_mlp=SimpleNamespace(bits=4)))]
                ),
                mtp=SimpleNamespace(
                    layers=[SimpleNamespace(mlp=SimpleNamespace(switch_mlp=SimpleNamespace(bits=4)))]
                ),
            )
        )
    )
    rt_mod._install_qwen4_moe_grouped_verify(rt_4bit_unb)
    assert len(draft_calls) == 1


# ---------------------------------------------------------------------------
# 4. ModelCompatibilityError clean single-line stderr exit in openai.main
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("exc_cls_name", "expected_code"),
    [
        ("ModelCompatibilityError", 1),
        ("NoMTPError", 2),
        ("UnverifiedArchitectureError", 3),
        ("IncompatibleArchitectureError", 4),
    ],
)
def test_openai_main_formats_model_compatibility_error_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    exc_cls_name: str,
    expected_code: int,
) -> None:
    from mtplx.backends import registry
    from mtplx.engine import site as engine_site
    from mtplx.server import openai as openai_mod

    exc_cls = getattr(registry, exc_cls_name)
    monkeypatch.setattr(openai_mod, "parse_args", lambda _argv=None: SimpleNamespace())
    monkeypatch.setattr(openai_mod, "validate_server_security_args", lambda _args: None)
    monkeypatch.setattr(openai_mod, "set_stream_stall_deadline_s", lambda _s: None)
    monkeypatch.setattr(openai_mod, "apply_memory_limit_setting", lambda _m: None)
    monkeypatch.setattr(openai_mod, "_start_aime_parent_watchdog_from_env", lambda: None)
    monkeypatch.setattr(engine_site, "load_early", lambda: None)

    def _raise_compat(_args: Any) -> Any:
        raise exc_cls("Model requires MTPLX 99.0.\nPlease update MTPLX.")

    monkeypatch.setattr(openai_mod, "ServerState", _raise_compat)

    with pytest.raises(SystemExit) as exc_info:
        openai_mod.main([])

    assert exc_info.value.code == expected_code
    err_lines = [line for line in capsys.readouterr().err.splitlines() if line.strip()]
    assert err_lines == ["error: Model requires MTPLX 99.0. Please update MTPLX."]


# ---------------------------------------------------------------------------
# 5. Elegance polish: dead helpers removed & block-draft caches reclaimed
# ---------------------------------------------------------------------------


def test_hc_prefill_dead_gpu_gen_helpers_removed() -> None:
    from mtplx.kernels import hc_prefill

    assert not hasattr(hc_prefill, "_gpu_gen_number")
    assert not hasattr(hc_prefill, "is_m1_m2_gpu")
    assert hc_prefill.device_threadgroup_cap() in (512, 1024)
    assert hc_prefill.device_high_register_threadgroup_cap() in (256, 1024)


def test_reclaim_host_caches_clears_block_draft_host_caches_and_preserves_weights() -> None:
    from mtplx import generation as gen

    class _FakeSite:
        def __init__(self, released: int) -> None:
            self._released = released
            self.calls = 0

        def release_idle_temporaries(self) -> int:
            self.calls += 1
            return self._released

    verify_site = _FakeSite(2048)
    round_site = _FakeSite(1024)
    propose_site = _FakeSite(512)
    drafter_rt = SimpleNamespace(_site=propose_site, weights="keep_me")

    ring_cache: OrderedDict[tuple[int, int], Any] = OrderedDict({(1, 2): object(), (3, 4): object()})
    compiled_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict({("v", 4): object()})
    round_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict({("r", 4): object(), ("r", 8): object()})
    drafter_cache = {("path", 4): drafter_rt}

    rt = SimpleNamespace(
        model=None,
        _mtplx_block_draft_ring_cache=ring_cache,
        _mtplx_block_draft_compiled_programs=compiled_cache,
        _mtplx_block_draft_round_programs=round_cache,
        _mtplx_block_draft_verify_site=verify_site,
        _mtplx_block_draft_round_sites={id(drafter_rt): round_site},
        _mtplx_block_drafter_cache=drafter_cache,
    )

    report = gen.reclaim_host_caches(rt)

    assert report["block_draft_ring_entries"] == 2
    assert report["block_draft_compiled_programs"] == 1
    assert report["block_draft_round_programs"] == 2
    assert report["released_temporary_bytes"] >= 2048 + 1024 + 512

    # Cleared in place (preserving dict identity) while loaded drafter weights stay intact.
    assert rt._mtplx_block_draft_ring_cache is ring_cache and len(ring_cache) == 0
    assert rt._mtplx_block_draft_compiled_programs is compiled_cache and len(compiled_cache) == 0
    assert rt._mtplx_block_draft_round_programs is round_cache and len(round_cache) == 0
    assert verify_site.calls == 1
    assert round_site.calls == 1
    assert propose_site.calls == 1
    assert rt._mtplx_block_drafter_cache[("path", 4)] is drafter_rt


def test_qwen4_quoted_tool_tag_inside_think_without_tools_stays_in_reasoning() -> None:
    from mtplx.reasoning_codecs import split_reasoning_text

    # Without tools declared, quoting <tool_call> inside prefilled <think> must
    # NOT prematurely close thinking or leak subsequent reasoning into content.
    raw = "The log says <tool_call></tool_call>. I still need to think."
    parts = split_reasoning_text(
        raw,
        parser="qwen4",
        thinking_enabled=True,
        prefilled_open=True,
        allow_tool_implicit_close=False,
    )
    assert parts.content == ""
    assert "<tool_call></tool_call>" in parts.reasoning
    assert "I still need to think." in parts.reasoning

    # With an explicit </think> afterwards, only text after </think> enters content.
    raw_closed = "Check <tool_call></tool_call> in logs.</think>Actual answer."
    parts_closed = split_reasoning_text(
        raw_closed,
        parser="qwen4",
        thinking_enabled=True,
        prefilled_open=True,
        allow_tool_implicit_close=False,
    )
    assert parts_closed.content == "Actual answer."
    assert "<tool_call></tool_call>" in parts_closed.reasoning


def test_qwen4_stream_splitter_does_not_repeat_prefilled_thinking_before_tool_call() -> None:
    from mtplx.server.openai import _ThinkingContentStreamSplitter

    splitter = _ThinkingContentStreamSplitter(
        thinking_enabled=True,
        start_inside_thinking=True,
        recover_unclosed_reasoning_as_content=False,
        allow_midline_tool_call_exit=True,
        tool_names=("lookup",),
    )
    pieces = [
        *splitter.feed(
            'I need to check the schedule.<tool_call><function=lookup><parameter=day>fri</parameter></function></tool_call>'
        ),
        *splitter.finish(),
    ]
    reasoning = "".join(t for ch, t in pieces if ch == "reasoning_content")
    assert "I need to check the schedule." in reasoning
    # Must NOT promote the Qwen 4 prompt-open thinking trace into visible content.
    assert splitter.tool_preamble_recovered_content is None
