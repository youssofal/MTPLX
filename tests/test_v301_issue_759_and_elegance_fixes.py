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

    from tokenizers import AddedToken, Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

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
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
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
