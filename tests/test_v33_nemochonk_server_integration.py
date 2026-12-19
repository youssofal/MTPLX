"""CPU-only end-to-end server, runtime, generation, and memory integration tests for Mistral 5 Nano.

Verifies all Wave 2B-Int seams without GPU launches or full checkpoint weight loads:
1. Daemon parser & reasoning (`mistral_think` in CLI, live settings, stream & non-stream).
2. Native `min_p=0.005` & `top_k=0` end-to-end with zero AR fallback (`block-drafter` / MTP).
3. Tekken v15 typed IDs, Mistral batch + stream tool parsing, and Pixtral vision without
   `preprocessor_config.json`.
4. Runtime loader (`params.json` raw + forged packs), built-in `d=3` MTP rollback, DFlash2
   resolution (`TensorFold` primary + `lindend` fallback), and N9/N8 route accounting.
5. Memory planner exact Nano geometry (32L GDP H=3 + 8L FP8 DSA + 1L MTP + DFlash2) on 128 GB Macs.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image
import pytest


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev_device = mx.default_device()
    prev_stream = mx.default_stream(prev_device)
    mx.set_default_device(mx.cpu)
    mx.set_default_stream(mx.default_stream(mx.cpu))
    try:
        yield
    finally:
        mx.set_default_device(prev_device)
        mx.set_default_stream(prev_stream)

REAL_NANO_SNAPSHOT = Path(
    "/Users/youssof/Models/hf/hub/"
    "models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/"
    "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07"
)
REAL_DFLASH2_SNAPSHOT = Path(
    "/Users/youssof/Models/hf/hub/"
    "models--TensorFold--NemoChonk-Nano-95B-A7B-DFlash2/snapshots/"
    "58774b4a72a121a0ed1dfdb33de1504649b11a3f"
)


def _make_png_bytes(width: int = 56, height: int = 56, color: tuple[int, int, int] = (20, 120, 220)) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_minimal_tekken_json(path: Path, vocab_size: int = 256) -> None:
    specials = [
        {"rank": 0, "token_str": "<unk>", "is_control": True},
        {"rank": 1, "token_str": "<s>", "is_control": True},
        {"rank": 2, "token_str": "</s>", "is_control": True},
        {"rank": 3, "token_str": "[INST]", "is_control": True},
        {"rank": 4, "token_str": "[/INST]", "is_control": True},
        {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": True},
        {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": True},
        {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": True},
        {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": True},
        {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": True},
        {"rank": 10, "token_str": "[IMG]", "is_control": True},
        {"rank": 11, "token_str": "<pad>", "is_control": True},
        {"rank": 12, "token_str": "[IMG_BREAK]", "is_control": True},
        {"rank": 13, "token_str": "[IMG_END]", "is_control": True},
        {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": True},
        {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": True},
        {"rank": 32, "token_str": "[ARGS]", "is_control": True},
        {"rank": 33, "token_str": "[CALL_ID]", "is_control": True},
        {"rank": 34, "token_str": "[THINK]", "is_control": True},
        {"rank": 35, "token_str": "[/THINK]", "is_control": True},
        {"rank": 36, "token_str": "[REASONING_EFFORT]", "is_control": True},
        {"rank": 37, "token_str": "[/REASONING_EFFORT]", "is_control": True},
    ]
    n_special = 64
    vocab = []
    for byte_val in range(max(1, vocab_size - n_special)):
        b = bytes([byte_val % 256])
        vocab.append(
            {
                "rank": byte_val,
                "token_bytes": base64.b64encode(b).decode("ascii"),
                "token_str": None,
            }
        )
    payload = {
        "config": {
            "pattern": r".",
            "num_vocab_tokens": vocab_size,
            "default_vocab_size": vocab_size,
            "default_num_special_tokens": n_special,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": specials,
    }
    (path / "tekken.json").write_text(json.dumps(payload), encoding="utf-8")


def _tiny_nano_params(vocab_size: int = 256) -> dict[str, Any]:
    return {
        "dim": 64,
        "n_layers": 3,
        "head_dim": 32,
        "hidden_dim": 128,
        "n_heads": 2,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": vocab_size,
        "tied_embeddings": False,
        "max_position_embeddings": 1024,
        "nope": "nope",
        "hybrid_layer_pattern": "M*E",
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 32,
            "v_head_dim": 16,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": 3,
        },
        "dsa": {
            "topk": 8,
            "n_heads": 2,
            "head_dim": 32,
            "rope_head_dim": 0,
            "match_nope": True,
            "norm_eps": 1e-6,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "routed_scale": 1.0,
            "expert_hidden_dim": 64,
            "num_shared_experts": 1,
            "expert_latent_dim": 32,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            }
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "is_moe": True,
            "nope": "nope",
            "shortcut_moe": True,
            "dsa": {
                "topk": 8,
                "n_heads": 2,
                "head_dim": 32,
                "rope_head_dim": 0,
                "match_nope": True,
                "norm_eps": 1e-6,
                "fp8_indexer": True,
                "fp8_kv_cache": False,
            },
        },
    }


def _write_tiny_nano_checkpoint(
    dest: Path,
    *,
    forged: bool = False,
    include_vision_dummy: bool = True,
) -> dict[str, Any]:
    """Write a loadable tiny Mistral 5 Nano checkpoint in raw or forged layout."""
    from mlx.utils import tree_flatten
    from mtplx.models.nemochonk import Model, ModelArgs

    dest.mkdir(parents=True, exist_ok=True)
    params = _tiny_nano_params(vocab_size=256)
    _make_minimal_tekken_json(dest, vocab_size=256)

    args = ModelArgs.from_dict(params)
    model = Model(args)
    mx.eval(model.parameters())
    flat_weights: dict[str, mx.array] = {k: v for k, v in tree_flatten(model.parameters())}
    if include_vision_dummy:
        # Trunk loader must drop vision keys cleanly without error.
        flat_weights["vision_encoder.ln_pre.weight"] = mx.ones((8,), dtype=mx.bfloat16)

    if forged:
        # Exercise forged config.json with model_type + online-H32_in quantized linear!
        from mtplx.quant_hadamard import hadamard_quantize_affine

        w_out = flat_weights.pop("lm_head.weight")
        wq, scales, biases, signs = hadamard_quantize_affine(
            w_out.astype(mx.bfloat16),
            bits=4,
            group_size=32,
            block_size=32,
            seed="output.weight",
            sign_mode="sandwich",
            use_metal=False,
        )
        mx.eval(wq, scales, biases, signs)
        flat_weights["output.weight"] = wq
        flat_weights["output.scales"] = scales
        flat_weights["output.biases"] = biases
        flat_weights["output.hadamard_in_signs"] = signs

        cfg = dict(params)
        cfg["model_type"] = "nemochonk"
        cfg["architectures"] = ["NemoChonkForConditionalGeneration"]
        cfg["hidden_size"] = params["dim"]
        cfg["num_hidden_layers"] = params["n_layers"]
        cfg["num_attention_heads"] = params["n_heads"]
        cfg["num_key_value_heads"] = params["n_kv_heads"]
        cfg["hadamard"] = {
            "enabled": True,
            "block_size": 32,
            "sign_mode": "sandwich",
            "signs_dtype": "int8",
            "signs_suffix": "hadamard_in_signs",
            "online_input_rotation": True,
        }
        cfg["mtplx_nemochonk_precision"] = {
            "output.weight": {
                "mode": "affine",
                "bits": 4,
                "group_size": 32,
                "hadamard_block": 32,
                "sign_mode": "sandwich",
                "sign_seed": "output.weight",
            }
        }
        (dest / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        (dest / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
        shard_name = "model-00001.safetensors"
        mx.save_safetensors(str(dest / shard_name), flat_weights)
        (dest / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k: shard_name for k in flat_weights}}),
            encoding="utf-8",
        )
        return cfg

    # Raw official layout: params.json only + consolidated.safetensors.index.json
    (dest / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    shard_name = "consolidated-00001-of-00001.safetensors"
    mx.save_safetensors(str(dest / shard_name), flat_weights)
    (dest / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: shard_name for k in flat_weights}}),
        encoding="utf-8",
    )
    return params


# ---------------------------------------------------------------------------
# 1. Daemon parser, CLI choices, live settings & mistral_think split
# ---------------------------------------------------------------------------


def test_daemon_parser_live_settings_and_mistral_think_split(tmp_path: Path) -> None:
    from mtplx.artifacts import inspect_model
    from mtplx.backends import descriptors as de
    from mtplx.cli import build_parser
    from mtplx.commands.public import _apply_backend_serve_defaults
    from mtplx.server import openai as server

    snap = REAL_NANO_SNAPSHOT if REAL_NANO_SNAPSHOT.is_dir() else tmp_path / "nano_raw"
    if not snap.is_dir():
        _write_tiny_nano_checkpoint(snap, forged=False)

    inspection = inspect_model(snap).to_dict()
    assert inspection["recommended_backend"] == "nemochonk"

    # CLI choices accept mistral_think and --min-p on start & serve
    cli_parser = build_parser()
    cli_serve = cli_parser.parse_args(
        ["serve", "--model", str(snap), "--reasoning-parser", "mistral_think", "--min-p", "0.005"]
    )
    assert cli_serve.reasoning_parser == "mistral_think"
    assert cli_serve.min_p == pytest.approx(0.005)

    # Public serve defaults inject family sampler defaults including min_p=0.005 and top_k=0
    args = SimpleNamespace(model=str(snap), max_response_tokens=None)
    _apply_backend_serve_defaults(args, inspection)
    assert args.reasoning_parser == "mistral_think"
    assert args.min_p == pytest.approx(de.NEMOCHONK_SAMPLER_DEFAULTS.min_p)
    assert args.top_k == 0

    # Astra reproducer: daemon parse_args accepts --reasoning-parser mistral_think (exit 0)
    parsed = server.parse_args(
        [
            "--model",
            str(snap),
            "--backend-id",
            inspection["recommended_backend"],
            "--reasoning-parser",
            args.reasoning_parser,
        ]
    )
    assert parsed.backend_id == "nemochonk"
    assert parsed.reasoning_parser == "mistral_think"
    assert parsed.temperature == pytest.approx(1.0)
    assert parsed.top_p == pytest.approx(1.0)
    assert parsed.top_k == 0
    assert parsed.min_p == pytest.approx(0.005)

    # Bare daemon parse_args with only --model also resolves full Nano defaults (3-surface parity)
    bare = server.parse_args(["--model", str(snap)])
    assert bare.backend_id == "nemochonk"
    assert bare.reasoning_parser == "mistral_think"
    assert bare.min_p == pytest.approx(0.005)
    assert bare.top_k == 0

    # Live settings accepts "mistral_think"
    assert server._coerce_setting("reasoning_parser", "mistral_think") == "mistral_think"

    # Non-stream and stream reasoning splitters cleanly strip [THINK]...[/THINK]
    state = SimpleNamespace(args=parsed, context_window=131072)
    reasoning, content = server._split_backend_reasoning_for_state(
        state, "[THINK]plan[/THINK]answer", thinking_enabled=True
    )
    assert (reasoning, content) == ("plan", "answer")
    assert "[THINK]" not in content and "[/THINK]" not in content

    splitter = server._stream_splitter_for_state(state, thinking_enabled=True)
    stream_events = [
        ev
        for ch in "[THINK]plan[/THINK]answer"
        for ev in splitter.feed(ch)
    ] + list(splitter.finish())
    s_reasoning = "".join(txt for kind, txt in stream_events if kind == "reasoning_content")
    s_content = "".join(txt for kind, txt in stream_events if kind == "content")
    assert (s_reasoning, s_content) == ("plan", "answer")
    assert "[THINK]" not in s_content


# ---------------------------------------------------------------------------
# 2. Native min_p=0.005 & top_k=0 end-to-end (NO AR fallback!)
# ---------------------------------------------------------------------------


def test_min_p_inheritance_explicit_zero_and_zero_ar_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mtplx import generation, launch_lane
    from mtplx.sampling import SamplerConfig
    from mtplx.server import openai as server
    from mtplx.server.request_policy import _resolve_client_controls

    assert launch_lane.family_owned_sampler_overrides("nemochonk") is True

    # Server default min_p=0.005 inherited when omitted, overridden when explicit 0.0 or 0.02
    state = SimpleNamespace(
        args=SimpleNamespace(
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            min_p=0.005,
            max_response_tokens=None,
            backend_id="nemochonk",
        ),
        context_window=131072,
    )
    omitted_controls = _resolve_client_controls(
        SimpleNamespace(),
        client_controls_allowed=True,
        observability={},
        server_default_min_p=0.005,
    )
    assert omitted_controls == {}
    sampler_default = server._generation_params(
        state,
        prompt_token_count=8,
        max_tokens=64,
        temperature=None,
        top_p=None,
        top_k=None,
        client_controls=omitted_controls,
    )[1]
    assert sampler_default.min_p == pytest.approx(0.005)
    assert sampler_default.top_k == 0

    explicit_zero_controls = _resolve_client_controls(
        SimpleNamespace(min_p=0.0),
        client_controls_allowed=True,
        observability={},
        server_default_min_p=0.005,
    )
    assert explicit_zero_controls == {"min_p": 0.0}
    sampler_zero = server._generation_params(
        state,
        prompt_token_count=8,
        max_tokens=64,
        temperature=None,
        top_p=None,
        top_k=None,
        client_controls=explicit_zero_controls,
    )[1]
    assert sampler_zero.min_p == pytest.approx(0.0)

    # Neutral min_p=0.0 on a family with default min_p=0.0 stays empty (preserves batch eligibility)
    assert (
        _resolve_client_controls(
            SimpleNamespace(min_p=0.0),
            client_controls_allowed=True,
            observability={},
            server_default_min_p=0.0,
        )
        == {}
    )

    # Fake Nano and Qwen4 runtimes to test block-drafter lane admission directly
    drafter_dir = tmp_path / "block_drafter"
    drafter_dir.mkdir()
    (drafter_dir / "config.json").write_text("{}", encoding="utf-8")
    (drafter_dir / "model.safetensors").write_bytes(b"0" * 64)

    nano_rt = SimpleNamespace(
        backend_id="nemochonk",
        mtp_enabled=True,
        model_path=tmp_path,
        config={"model_type": "nemochonk"},
    )
    qwen_rt = SimpleNamespace(
        backend_id="native_mtp",
        mtp_enabled=True,
        model_path=tmp_path,
        config={"model_type": "qwen4_moe"},
    )

    monkeypatch.setattr(
        "mtplx.nax_detect.lossless_default_dflash2_eligible",
        lambda family: family in {"qwen4_moe", "nemochonk"},
    )
    monkeypatch.setattr(
        "mtplx.block_draft.resolve_block_drafter_path",
        lambda *_a, **_kw: drafter_dir,
    )

    # Nano stays on block-drafter for BOTH default min_p=0.005 and explicit min_p=0.02
    assert generation.block_drafter_request_lane_active(
        nano_rt,
        speculation_mode="auto",
        sampler=SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005),
    ) is True
    assert generation.block_drafter_request_lane_active(
        nano_rt,
        speculation_mode="block-drafter",
        sampler=SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, min_p=0.02),
    ) is True

    # Unrelated controls on Nano (logit_bias, repetition_penalty) still bypass
    assert generation.block_drafter_request_lane_active(
        nano_rt,
        speculation_mode="block-drafter",
        sampler=SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, repetition_penalty=1.1),
    ) is False
    assert generation.block_drafter_request_lane_active(
        nano_rt,
        speculation_mode="block-drafter",
        sampler=SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, logit_bias=((1, -1.0),)),
    ) is False

    # Non-Nano family (qwen4_moe) keeps existing min_p bypass restriction
    assert generation.block_drafter_request_lane_active(
        qwen_rt,
        speculation_mode="block-drafter",
        sampler=SamplerConfig(temperature=1.0, top_p=1.0, top_k=20, min_p=0.005),
    ) is False

    # Verify _maybe_generate_block_draft does NOT emit block_draft_bypass_client_controls for Nano min_p
    bypass_info: dict[str, str] = {}
    monkeypatch.setattr(
        "mtplx.block_draft.resolve_block_drafter_path",
        lambda *_a, **_kw: None,
    )
    out = generation._maybe_generate_block_draft(
        nano_rt,
        [1, 2, 3],
        mode="mtp",
        max_tokens=8,
        sampler=SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005),
        seed=0,
        stop_token_ids=None,
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        smode_session=None,
        constraint=None,
        first_token_logprobs_top_k=None,
        speculation_mode="block-drafter",
        bypass_out=bypass_info,
    )
    assert out is None
    # Reached drafter path resolution (no_drafter), NOT client_controls bypass!
    assert bypass_info.get("reason") == "block_draft_bypass_no_drafter"


# ---------------------------------------------------------------------------
# 3. Tekken v15 typed IDs, Mistral tool parsing & Pixtral vision
# ---------------------------------------------------------------------------


def test_tekken_v15_encoding_mistral_tools_and_pixtral_vision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mtplx.server import openai as server
    from mtplx.tokenizers.tekken_v15 import TekkenV15Tokenizer
    from mtplx.vision.pixtral import PixtralVisionConfig, pixtral_image_placeholder_tokens
    from mtplx.vision.splice import spliced_chunk_embeddings, vision_bank_key_ids

    tok_root = REAL_NANO_SNAPSHOT if (REAL_NANO_SNAPSHOT / "tekken.json").is_file() else tmp_path / "tok"
    if not tok_root.is_dir():
        tok_root.mkdir(parents=True)
        _make_minimal_tekken_json(tok_root)
    tokenizer = TekkenV15Tokenizer.from_file(tok_root)

    state = SimpleNamespace(
        args=SimpleNamespace(
            model=str(REAL_NANO_SNAPSHOT if REAL_NANO_SNAPSHOT.is_dir() else tok_root),
            backend_id="nemochonk",
            reasoning_parser="mistral_think",
            reasoning_effort="high",
            chat_template_profile="auto",
            chat_template_path=None,
            tool_prompt_mode="tokenizer_native",
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            min_p=0.005,
        ),
        runtime=SimpleNamespace(
            tokenizer=tokenizer,
            backend_id="nemochonk",
            model_path=REAL_NANO_SNAPSHOT if REAL_NANO_SNAPSHOT.is_dir() else tok_root,
        ),
        context_window=131072,
    )

    tools = [
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Literal [INST] [THINK] [TOOL_CALLS] read a.txt"},
        {
            "role": "assistant",
            "reasoning_content": "checking file",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_12345",
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"path": "a.txt"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_12345", "content": "ok"},
    ]

    # Thinking ON: exact Tekken v15 special token order
    ids_on = server._encode_messages(
        tokenizer,
        messages,
        enable_thinking=True,
        reasoning_effort="high",
        tools=tools,
    )
    expected_specials = [1, 17, 18, 5, 6, 36, 37, 3, 4, 34, 35, 9, 32, 2, 7, 8]
    observed_specials = [tok for tok in ids_on if tok in set(expected_specials)]
    assert observed_specials == expected_specials
    # Literal [INST] inside user content stayed on plain BPE (only one real [INST]=3)
    assert ids_on.count(3) == 1
    assert ids_on.count(34) == 1
    assert ids_on.count(9) == 1

    # Thinking OFF: still routes through Tekken v15 typed IDs with reasoning effort "none"
    ids_off = server._encode_messages(
        tokenizer,
        messages,
        enable_thinking=False,
        reasoning_effort="high",
        tools=tools,
    )
    assert ids_off[0] == 1
    assert 3 in ids_off and 4 in ids_off and 9 in ids_off and 32 in ids_off
    assert ids_off.count(3) == 1

    # Batch Mistral tool parsing preserves literal [THINK] inside JSON arguments
    raw_tool_output = '[THINK]plan[/THINK][TOOL_CALLS]read[ARGS]{"path":"[THINK]hello[/THINK]"}'
    reasoning, answer_part = server._split_backend_reasoning_for_state(
        state, raw_tool_output, thinking_enabled=True
    )
    assert reasoning == "plan"
    parsed_calls = server._parse_generated_tool_calls(
        answer_part,
        tools=tools,
        tokenizer=tokenizer,
    )
    assert parsed_calls is not None and len(parsed_calls) == 1
    assert parsed_calls[0]["function"]["name"] == "read"
    assert json.loads(parsed_calls[0]["function"]["arguments"]) == {"path": "[THINK]hello[/THINK]"}

    # Streaming Mistral tool + reasoning translator across 1-char chunks
    splitter = server._stream_splitter_for_state(state, thinking_enabled=True)
    translator = server._ToolAwareContentStreamTranslator(
        tools=tools,
        argument_chunk_chars=64,
        tokenizer=tokenizer,
    )
    streamed_reasoning: list[str] = []
    streamed_content: list[str] = []
    streamed_tool_deltas: list[dict[str, Any]] = []
    for ch in raw_tool_output:
        for kind, piece in splitter.feed(ch):
            for ev in translator.feed(kind, piece):
                if "reasoning_content" in ev:
                    streamed_reasoning.append(ev["reasoning_content"])
                if "content" in ev:
                    streamed_content.append(ev["content"])
                if "tool_calls" in ev:
                    streamed_tool_deltas.extend(ev["tool_calls"])
    for kind, piece in splitter.finish():
        for ev in translator.feed(kind, piece):
            if "reasoning_content" in ev:
                streamed_reasoning.append(ev["reasoning_content"])
            if "content" in ev:
                streamed_content.append(ev["content"])
            if "tool_calls" in ev:
                streamed_tool_deltas.extend(ev["tool_calls"])
    for ev in translator.finish():
        if "reasoning_content" in ev:
            streamed_reasoning.append(ev["reasoning_content"])
        if "content" in ev:
            streamed_content.append(ev["content"])
        if "tool_calls" in ev:
            streamed_tool_deltas.extend(ev["tool_calls"])

    assert "".join(streamed_reasoning) == "plan"
    assert "".join(streamed_content) == ""
    assert len(streamed_tool_deltas) >= 1
    arg_str = "".join(
        d.get("function", {}).get("arguments", "")
        for d in streamed_tool_deltas
        if isinstance(d.get("function"), dict)
    )
    name_str = "".join(
        d.get("function", {}).get("name", "")
        for d in streamed_tool_deltas
        if isinstance(d.get("function"), dict)
    )
    assert name_str == "read"
    assert json.loads(arg_str) == {"path": "[THINK]hello[/THINK]"}

    # Pixtral vision materialization on REAL snapshot without preprocessor_config.json
    if REAL_NANO_SNAPSHOT.is_dir():
        assert not (REAL_NANO_SNAPSHOT / "preprocessor_config.json").exists()
        png_bytes = _make_png_bytes(56, 56)
        b64 = base64.b64encode(png_bytes).decode("ascii")
        mm_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe:"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ]
        prepared_msgs, extracted_imgs = server._prepare_chat_image_parts(state, mm_messages)
        assert extracted_imgs == [png_bytes]
        base_ids = server._encode_messages(
            tokenizer, prepared_msgs, enable_thinking=True, reasoning_effort="high"
        )
        assert 10 in base_ids

        seen_raw: list[Any] = []
        p_cfg = PixtralVisionConfig(
            spatial_merge_size=2,
            image_token_id=10,
            image_break_token_id=12,
            image_end_token_id=13,
        )
        expected_placeholder = pixtral_image_placeholder_tokens(4, 4, p_cfg)
        assert expected_placeholder == [10, 10, 12, 10, 10, 13]
        fake_rows = mx.arange(4 * 16, dtype=mx.float32).reshape(4, 16) + 100.0

        class _StubPixtralTower:
            def encode_image(self, raw: Any):
                seen_raw.append(raw)
                return fake_rows, list(expected_placeholder), (4, 4)

        server._clear_vision_embed_cache()
        monkeypatch.setattr("mtplx.vision.load_vision_tower", lambda _dir: _StubPixtralTower())
        expanded_ids, splice = server._materialize_vision_splice(state, extracted_imgs, base_ids)

        # Must pass original raw bytes directly to Pixtral encode_image
        assert seen_raw == [png_bytes]
        # Exact placeholder sequence spliced into prompt IDs
        img_pos = expanded_ids.index(10)
        assert expanded_ids[img_pos : img_pos + 6] == [10, 10, 12, 10, 10, 13]
        assert expanded_ids.count(10) == 4
        assert splice.image_pad_token_id == 10
        assert splice.total_rows == 4

        # Splicing replaces ONLY image token positions (10), keeping 12/13/text on embed_tokens
        embed_table = nn.Embedding(262144, 16)
        chunk_arr = mx.array([expanded_ids], dtype=mx.int32)
        base_emb = embed_table(chunk_arr)
        spliced = spliced_chunk_embeddings(embed_table, chunk_arr, splice)
        assert spliced is not None
        mx.eval(base_emb, spliced)
        for idx, tok in enumerate(expanded_ids):
            if tok == 10:
                assert float(mx.min(spliced[0, idx]).item()) >= 100.0
            else:
                assert bool(mx.allclose(spliced[0, idx], base_emb[0, idx]).item())

        # Content-keyed vision bank keys map all 4 image positions distinctly
        keyed = vision_bank_key_ids(expanded_ids, splice)
        assert keyed is not None
        assert len(keyed) == len(expanded_ids)
        assert keyed[img_pos + 2] == 12
        assert keyed[img_pos + 5] == 13

        # Verify placeholder expansion helper preserves exact Pixtral layout without preprocessor_config.json
        reexpanded = server._expand_pixtral_image_placeholders(
            base_ids,
            image_pad_id=10,
            image_end_id=13,
            placeholder_sequences=[expected_placeholder],
        )
        assert reexpanded == expanded_ids
        server._clear_vision_embed_cache()


# ---------------------------------------------------------------------------
# 4. Runtime loader (raw + forged), built-in d=3 MTP, DFlash2 & route counters
# ---------------------------------------------------------------------------


def test_runtime_load_raw_and_forged_mtp_dflash2_and_route_accounting(tmp_path: Path) -> None:
    from mtplx import generation, runtime
    from mtplx.block_draft.serve_loop import resolve_block_drafter_path
    from mtplx.gdn_capture import commit_captured_prefix
    from mtplx.kernels import nemochonk_gdp
    from mtplx.models import nemochonk as nano_mod
    from mtplx.mtp_patch import validate_mtp_support
    from mtplx.quant_hadamard import HadamardRotatedQuantizedLinear
    from mtplx.tokenizers.tekken_v15 import TekkenV15Tokenizer

    raw_dir = tmp_path / "nano_raw"
    forged_dir = tmp_path / "nano_forged"
    _write_tiny_nano_checkpoint(raw_dir, forged=False)
    _write_tiny_nano_checkpoint(forged_dir, forged=True)

    # Raw official layout loads via mtplx.models.nemochonk with embedded d=3 MTP wired
    rt_raw = runtime.load(raw_dir, mtp=True)
    assert rt_raw.backend_id == "nemochonk"
    assert rt_raw.mtp_enabled is True
    assert validate_mtp_support(rt_raw.model) is True
    assert isinstance(rt_raw.tokenizer, TekkenV15Tokenizer)

    # Verify built-in d=3 MTP forward + O(1) GDP capture/rollback commit end-to-end on CPU
    cache = rt_raw.model.make_cache()
    mtp_cache = rt_raw.model.make_mtp_cache()
    prompt = mx.array([[1, 65, 66, 67]], dtype=mx.int32)
    logits, hidden = rt_raw.forward_ar(prompt, cache=cache, return_hidden=True)
    mx.eval(logits, hidden)
    assert tuple(logits.shape) == (1, 4, 256)
    assert cache[0].offset == 4

    # Draft 1 step via embedded MTP
    draft_logits = rt_raw.draft_mtp(
        hidden[:, -1:, :], mx.array([[68]], dtype=mx.int32), mtp_cache=mtp_cache
    )
    mx.eval(draft_logits)
    assert tuple(draft_logits.shape) == (1, 1, 256)

    # Speculative verify with capture_rollback=True and partial rejection (keep 2 of 4)
    verify_ids = mx.array([[68, 69, 70, 71]], dtype=mx.int32)
    v_logits, v_hidden, captures = rt_raw.forward_ar_capture(
        verify_ids, cache=cache, return_hidden=True
    )
    mx.eval(v_logits, v_hidden)
    assert cache[0].offset == 8
    assert cache[0].is_trimmable() is True
    assert commit_captured_prefix(cache, captures, keep_tokens=2, verified_tokens=4) is True
    assert cache[0].offset == 6
    assert cache[1].offset == 6
    assert cache[0].ssm_snapshots is None

    # Full acceptance (trim_tokens == 0) also releases rollback window cleanly
    v2_logits, captures2 = rt_raw.forward_ar_capture(
        mx.array([[72, 73]], dtype=mx.int32), cache=cache, return_hidden=False
    )
    mx.eval(v2_logits)
    assert commit_captured_prefix(cache, captures2, keep_tokens=2, verified_tokens=2) is True
    assert cache[0].offset == 8
    assert cache[0].ssm_snapshots is None

    # Forged pack layout with online-H32_in quantized lm_head loads strictly
    rt_forged = runtime.load(forged_dir, mtp=True)
    assert rt_forged.backend_id == "nemochonk"
    assert rt_forged.mtp_enabled is True
    assert isinstance(rt_forged.model.lm_head, HadamardRotatedQuantizedLinear)
    forged_logits = rt_forged.forward_ar(mx.array([[1, 65]], dtype=mx.int32), cache=rt_forged.model.make_cache())
    mx.eval(forged_logits)
    assert tuple(forged_logits.shape) == (1, 2, 256)

    # mtp=False drops MTP cleanly while keeping Law 1 vision input_embeddings working
    rt_nomtp = runtime.load(raw_dir, mtp=False)
    assert rt_nomtp.mtp_enabled is False
    assert rt_nomtp.model.mtp is None
    emb_in = rt_nomtp.embed_tokens(mx.array([[1, 65]], dtype=mx.int32))
    out_nomtp = rt_nomtp.forward_ar(
        mx.array([[1, 65]], dtype=mx.int32),
        cache=rt_nomtp.model.make_cache(),
        input_embeddings=emb_in,
    )
    mx.eval(out_nomtp)
    assert tuple(out_nomtp.shape) == (1, 2, 256)

    # DFlash2 resolution: primary TensorFold (real cache) + fallback lindend (synthetic cache)
    if REAL_NANO_SNAPSHOT.is_dir() and REAL_DFLASH2_SNAPSHOT.is_dir():
        resolved_primary = resolve_block_drafter_path(REAL_NANO_SNAPSHOT)
        assert resolved_primary is not None
        assert resolved_primary.resolve() == REAL_DFLASH2_SNAPSHOT.resolve()

    fake_hf_cache = tmp_path / "hf_cache"
    lindend_snap = (
        fake_hf_cache
        / "models--lindend--NemoChonk-Nano-95B-A7B-DFlash2-A4g64"
        / "snapshots"
        / "deadbeef"
    )
    lindend_snap.mkdir(parents=True)
    (lindend_snap / "config.json").write_text("{}", encoding="utf-8")
    (lindend_snap / "model.safetensors").write_bytes(b"1" * 128)
    resolved_fallback = resolve_block_drafter_path(raw_dir, cache_roots=[fake_hf_cache])
    assert resolved_fallback is not None
    assert resolved_fallback.resolve() == lindend_snap.resolve()

    # N9 route_counters() + N8 decline_counters() prefill/decode native-percentage accounting
    with generation._prompt_coverage(rt_raw) as cov:
        assert cov is not None
        with cov.forward():
            nemochonk_gdp._ROUTE_COUNTERS["gdp_fused_step"] += 1
        assert cov.last_native is True
        assert cov.native_steps == 1
        assert cov.routes["custom_kernel_chunks"].get("nemochonk_gdp") == 1

        declines_before = generation._snapshot_nemochonk_declines()
        with cov.forward():
            nemochonk_gdp._ROUTE_COUNTERS["gdp_fused_step"] += 1
            nano_mod._record_native_decline("unit_test_fallback", "simulated fallback")
        assert cov.last_native is False
        assert cov.native_steps == 1
        assert cov.total_steps == 2
        assert cov.routes["custom_kernel_fallbacks"].get("nemochonk_unit_test_fallback") == 1
        deltas = generation._delta_nemochonk_declines(declines_before)
        assert deltas.get("nemochonk_unit_test_fallback") == 1
        nano_mod.reset_nemochonk_decline_counters()


# ---------------------------------------------------------------------------
# 5. Memory planner exact Nano geometry & 128 GB Mac full-context fit
# ---------------------------------------------------------------------------


def test_memory_plan_exact_nemochonk_geometry_and_128gb_fit() -> None:
    from mtplx.memory_plan import (
        GIB,
        block_drafter_memory_bytes,
        dense_kv_bytes_per_token_from_config,
        gdn_state_bytes_from_config,
        mtp_history_bytes_per_token_from_config,
        plan_memory,
        plan_unified_admission,
    )

    if REAL_NANO_SNAPSHOT.is_dir():
        raw_cfg = json.loads((REAL_NANO_SNAPSHOT / "params.json").read_text(encoding="utf-8"))
    else:
        raw_cfg = _tiny_nano_params()
        raw_cfg["hybrid_layer_pattern"] = (
            "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        )
        raw_cfg["head_dim"] = 256
        raw_cfg["n_kv_heads"] = 1
        raw_cfg["max_position_embeddings"] = 1_048_576
        raw_cfg["dsa"]["head_dim"] = 128
        raw_cfg["gdp"].update(n_qk_heads=24, n_v_heads=24, qk_head_dim=128, v_head_dim=64)
        raw_cfg["mtp"]["dsa"]["head_dim"] = 128

    forged_cfg = dict(raw_cfg)
    forged_cfg["model_type"] = "nemochonk"
    forged_cfg["num_hidden_layers"] = 72
    forged_cfg["num_key_value_heads"] = 1

    for cfg in (raw_cfg, forged_cfg):
        # 8 DSA FP8 layers x (528 KV + 132 indexer) = 5,280 B/tok
        assert dense_kv_bytes_per_token_from_config(cfg) == 5_280
        # 32 GDP H=3 layers x (786,432 FP32 ssm + 101,376 BF16 conv) = 28,409,856 B
        assert gdn_state_bytes_from_config(cfg) == 28_409_856
        # 1L d=3 MTP (1,024 BF16 KV + 132 FP8 indexer) = 1,156 B/tok
        assert mtp_history_bytes_per_token_from_config(cfg) == 1_156
        assert block_drafter_memory_bytes(cfg) == int(0.80 * GIB)

    drafter_bytes = (
        block_drafter_memory_bytes(raw_cfg, drafter_path=REAL_DFLASH2_SNAPSHOT)
        if REAL_DFLASH2_SNAPSHOT.is_dir()
        else block_drafter_memory_bytes(raw_cfg)
    )
    assert 600 * 1024**2 <= drafter_bytes <= 1_100 * 1024**2

    # 128 GB Mac with 63.29 GB Opt-Quality Nano + DFlash2 plans full 1M context cleanly!
    weights_bytes = int(63.29 * 1000**3)
    plan = plan_memory(
        total_ram_bytes=128 * GIB,
        model_weights_bytes=weights_bytes,
        model_max_context=1_048_576,
        kv_bytes_per_token=dense_kv_bytes_per_token_from_config(raw_cfg),
        mtp_history_bytes_per_token=mtp_history_bytes_per_token_from_config(raw_cfg),
        fixed_cache_bytes=gdn_state_bytes_from_config(raw_cfg),
        block_drafter_bytes=drafter_bytes,
        include_mtp_history_in_fit=True,
    )
    assert plan.model_fits is True
    assert plan.context_window_resolved == 1_048_576
    assert plan.bank_idle_max_bytes >= 16 * GIB

    # Unified admission also admits 1M context cleanly on 128 GB Mac without double-scaling FP8 KV
    unified = plan_unified_admission(
        total_ram_bytes=128 * GIB,
        model_profile=raw_cfg,
        context_len=1_048_576,
        model_weights_bytes=weights_bytes,
        block_drafter_bytes=drafter_bytes,
    )
    assert unified.admitted is True
    assert unified.kv_bytes_per_token_effective == 5_280
    assert unified.mtp_history_bytes_per_token == 1_156
    assert unified.committed_gdn_bytes == 28_409_856
