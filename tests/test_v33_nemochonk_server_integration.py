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


def test_daemon_parser_live_settings_and_mistral_think_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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

    # All public launchers share this decision. An explicit third draft still wins.
    from mtplx import nax_detect

    with monkeypatch.context() as patch:
        patch.setattr(nax_detect, "nax_available", lambda: True)
        args = SimpleNamespace(model=str(snap), max_response_tokens=None)
        _apply_backend_serve_defaults(args, inspection)
        assert args.depth == 2
        assert not nax_detect.lossless_default_dflash2_eligible("nemochonk", total_ram_bytes=128 << 30)
        pinned = SimpleNamespace(model=str(snap), depth=3, _cli_flags={"depth"})
        _apply_backend_serve_defaults(pinned, inspection)
        assert pinned.depth == 3
        patch.setattr(nax_detect, "nax_available", lambda: False)
        assert nax_detect.lossless_default_dflash2_eligible("nemochonk", total_ram_bytes=128 << 30)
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


@pytest.mark.parametrize(
    "family,tensor_units,smode,spec,expected",
    [
        ("nemochonk", True, True, "auto", "mtp"),
        ("nemochonk", True, False, "auto", "mtp"),
        ("nemochonk", False, True, "auto", "block-drafter"),
        ("nemochonk", True, True, "block-drafter", "block-drafter"),
        ("nemochonk", False, True, "mtp", "mtp"),
        ("nemochonk", True, True, "off", "off"),
        ("qwen4_moe", True, True, "auto", "block-drafter"),
    ],
)
def test_nano_auto_drafter_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    family: str, tensor_units: bool, smode: bool, spec: str, expected: str,
) -> None:
    from mtplx import generation, nax_detect
    from mtplx.server import openai as server

    monkeypatch.setattr(nax_detect, "nax_available", lambda: tensor_units)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER", raising=False)
    config = {"model_type": family}
    (tmp_path / "config.json").write_text(json.dumps(config))
    sidecar = tmp_path / "block_drafter"
    sidecar.mkdir()
    (sidecar / "config.json").write_text("{}")
    (sidecar / "model.safetensors").write_bytes(b"fixture")
    rt = SimpleNamespace(config=config, model_path=tmp_path, mtp_enabled=True)
    mode = "ar" if spec == "off" else "mtp"
    args = SimpleNamespace(model=str(tmp_path), speculation=spec, generation_mode=mode)
    compute = "smode_std" if smode else "lossless"
    state = SimpleNamespace(args=args, runtime=rt, compute_mode=compute)
    block = expected == "block-drafter"
    sampler = generation.SamplerConfig(
        temperature=1.0, top_p=1.0, top_k=0, min_p=0.005 if family == "nemochonk" else 0.0
    )
    decision = generation.resolve_block_drafter_request_lane(
        rt, speculation_mode=spec, mode=mode, smode_active=smode, sampler=sampler
    )
    assert decision.requested_speculation_mode == spec
    assert decision.active is block
    assert decision.executed_speculation_mode == ("ar" if spec == "off" else expected)
    assert decision.fallback_reason is None
    assert server._postcommit_publishes_trunk_only(state) is block

    # A cached sidecar alone must not change the configured lane in the HUD.
    rt._mtplx_block_drafter_cache = {sidecar: object()}
    status = server._build_smode_runtime_payload(state, resolved_mode=compute)
    assert status["speculation_active"] == expected


def test_nano_smode_auto_launcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mtplx import cli, hf_loader, model_updates, nax_detect
    from mtplx.commands import public

    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    (tmp_path / "config.json").write_text('{"model_type":"nemochonk"}')
    args = cli.build_parser().parse_args(["serve", "--model", str(tmp_path), "--s-mode"])
    assert args.speculation == "auto"
    receipt = cli._build_cli_runtime_receipt_fields(
        compute_mode=args.s_mode, model=args.model, speculation=args.speculation,
    )
    assert receipt["smode_runtime"]["speculation_active"] == "mtp"

    # No optional download for Auto when Nano's embedded drafter wins.
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("MTPLX_OFFLINE", raising=False)
    missing = {"available": True, "family": "nemochonk", "installed": False}
    monkeypatch.setattr(model_updates, "optional_drafter_status", lambda *a, **kw: missing)
    monkeypatch.setattr(hf_loader, "_query_repo_snapshot", lambda *a, **kw: pytest.fail("hub query"))
    result = public._maybe_auto_fetch_optional_drafter(
        tmp_path, include_smode_only=public._args_smode_active(args), speculation=args.speculation,
    )
    assert result is not None and result["attempted"] is False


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


@pytest.mark.parametrize("mode", ["lossless", "smode_std", "smode_extreme"])
@pytest.mark.parametrize("family", ["nemochonk", "nemochonk_text", "mistral_large5"])
def test_the_plan_counts_nanos_cache_at_its_real_size_in_every_mode(family: str, mode: str) -> None:
    # The cache is 8-bit already. S-Mode's discount for other families turned its
    # 5,280 bytes a token into 2,904, so a 96 GB Mac promised chats it cannot hold.
    from mtplx.memory_plan import GIB, plan_memory
    from mtplx.server import openai as server

    layout = server._default_kv_layout_for_compute_mode(mode, family=family)
    plan = plan_memory(
        total_ram_bytes=96 * GIB,
        model_weights_bytes=60 * GIB,
        model_max_context=1_048_576,
        kv_bytes_per_token=5_280,
        kv_quantization="off",
        compute_mode=mode,
        kv_mode=server._kv_mode_for_memory_plan(mode, layout),
    )
    assert plan.kv_bytes_per_token_effective == 5_280


def test_memory_plan_exact_nemochonk_geometry_and_128gb_fit() -> None:
    from mtplx.memory_plan import (
        GIB,
        block_drafter_memory_bytes,
        block_drafter_weights_bytes,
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
        assert block_drafter_memory_bytes(cfg) == int(1.85 * GIB)

    drafter_bytes = (
        block_drafter_weights_bytes(raw_cfg, drafter_path=REAL_DFLASH2_SNAPSHOT)
        if REAL_DFLASH2_SNAPSHOT.is_dir()
        else block_drafter_weights_bytes(raw_cfg)
    )
    assert 1_600 * 1024**2 <= drafter_bytes <= 2_100 * 1024**2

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
    assert unified.block_drafter_ring_bytes > 4 * GIB

    # 96 GB Mac (72 GiB usable): 1M DFlash2 exceeds budget -> rejected;
    # embedded MTP fits cleanly so auto speculation falls back without OOM.
    unified_96_bd = plan_unified_admission(
        total_ram_bytes=96 * GIB,
        model_profile=raw_cfg,
        context_len=1_048_576,
        model_weights_bytes=weights_bytes,
        block_drafter_bytes=drafter_bytes,
    )
    unified_96_mtp = plan_unified_admission(
        total_ram_bytes=96 * GIB,
        model_profile=raw_cfg,
        context_len=1_048_576,
        model_weights_bytes=weights_bytes,
        block_drafter_bytes=0,
    )
    assert unified_96_bd.admitted is False
    assert unified_96_mtp.admitted is True


# ---------------------------------------------------------------------------
# 6. Cache replace_state, compiled MTP verify, on-device DFlash2, tools & /health
# ---------------------------------------------------------------------------


def test_nemochonk_cache_replace_state_and_session_restore_parity() -> None:
    """P0 #1: replace_state restores offsets without metadata and matches cold suffix logits."""
    from mtplx.cache_state import restore_cache, snapshot_cache
    from mtplx.models.nemochonk import Model, ModelArgs, nemochonk_reference_mode
    from tests.test_v33_n8_nemochonk_model import _init_random_model, _tiny_args

    model = _init_random_model(_tiny_args(hybrid_layer_pattern="M-*E"), seed=141)
    prefix = [1, 3] + [61, 62, 63, 64] * 4 + [4]
    suffix = [3, 65, 4]
    with nemochonk_reference_mode():
        cold_cache = model.make_cache()
        cold_logits = model(mx.array([prefix + suffix], dtype=mx.int32), cache=cold_cache)
        mx.eval(cold_logits)

        prefill_cache = model.make_cache()
        _ = model(mx.array([prefix], dtype=mx.int32), cache=prefill_cache)
        mx.eval(*[leaf for c in prefill_cache for leaf in c.state])
        snap = snapshot_cache(prefill_cache)

        # Simulate SessionBank cache_factory restore with restore_meta_state=False.
        restored = model.make_cache()
        restore_cache(
            restored,
            snap,
            restore_meta_state=False,
            clone_states=False,
        )
        assert restored[0].offset == len(prefix)
        assert restored[1].offset == len(prefix)
        assert restored[1].idx_offset == len(prefix)
        warm_logits = model(mx.array([suffix], dtype=mx.int32), cache=restored)
        mx.eval(warm_logits)

    max_diff = float(mx.max(mx.abs(cold_logits[:, -len(suffix) :, :] - warm_logits)).item())
    assert max_diff < 1e-4, f"restored suffix logits drifted: max_diff={max_diff}"


def test_nemochonk_mixed_ring_bounded_sliding_and_chunked_taps() -> None:
    """P0 #2: mixed DFlash2 ring bounds sliding layers and grows only full-attention layers."""
    from mtplx.block_draft.runtime import StaticContextRing, unbounded_ring_capacity

    ring = StaticContextRing(
        num_layers=5,
        num_kv_heads=2,
        head_dim=16,
        capacity=512,
        bounded=False,
        dtype=mx.bfloat16,
        window=None,
        layer_capacities=(64, 64, 64, 64, 512),
        layer_windows=(48, 48, 48, 48, None),
    )
    assert ring.has_mixed_capacities is True
    assert tuple(int(k.shape[2]) for k in ring.keys) == (64, 64, 64, 64, 512)
    ring.end = 300
    ring.grow_to(1024)
    assert tuple(int(k.shape[2]) for k in ring.keys) == (64, 64, 64, 64, 1024)
    assert ring.layer_capacities == (64, 64, 64, 64, 1024)
    assert unbounded_ring_capacity(1_048_576 + 16) == 1_048_576 + 65_536


def test_nemochonk_compiled_mtp_and_zero_host_dflash2_multiturn(tmp_path: Path) -> None:
    """P0 #1 + P0 #3: compiled MTP verify + 0 host draft_chain calls + 45/45 cached turn 2."""
    import os
    from unittest.mock import patch

    from mlx.utils import tree_flatten, tree_unflatten

    from mtplx import graphbank, profiles, runtime as rt_mod
    from mtplx.backends.descriptors import descriptor_from_runtime
    from mtplx.block_draft import serve_loop as sl
    from mtplx.models import nemochonk as nm
    from mtplx.server import openai as s
    from mtplx.session_bank import SessionBank
    from mtplx.tokenizers.tekken_v15 import TekkenV15Tokenizer
    from tests.test_server_openai import _fake_state
    from tests.test_v33_n8_nemochonk_dflash2 import (
        BlockDrafter,
        FastBlockDrafterRuntime,
        TargetHead,
        _nano_dflash2_config,
        spec_from_config,
    )
    from tests.test_v33_n8_nemochonk_model import _init_random_model, _tiny_args

    snap = REAL_NANO_SNAPSHOT if REAL_NANO_SNAPSHOT.is_dir() else tmp_path
    if not REAL_NANO_SNAPSHOT.is_dir():
        _make_minimal_tekken_json(tmp_path / "tekken.json", vocab_size=256)
        (tmp_path / "params.json").write_text(json.dumps(_tiny_nano_params(256)), encoding="utf-8")
    tok = TekkenV15Tokenizer.from_file(snap, use_cache=False)

    model = _init_random_model(_tiny_args(hybrid_layer_pattern="M-*E"), seed=131)
    rt = rt_mod.MTPLXRuntime(
        model,
        tok,
        snap,
        True,
        rt_mod.MTPContract(),
        backend_id="nemochonk",
        config={"model_type": "nemochonk"},
    )
    assert graphbank.compiled_verify_mode(rt) == "on"
    spec, reason = graphbank.build_verify_state_spec(rt.make_cache())
    assert reason is None
    assert spec == [(0, "nemochonk_gdp", 2), (1, "nemochonk_dsa", 3)]

    st = _fake_state()
    st.args = args = s.parse_args(["--model", str(snap), "--warmup-tokens", "0"])
    st.profile = profiles.get_profile(args.profile)
    st.context_window = st.model_context_window_max = 1_048_576
    st.runtime = rt
    st.backend_descriptor = descriptor_from_runtime(rt, args)
    st.requests_completed = 0
    st.begin_foreground = st.end_foreground = lambda: None

    dr = BlockDrafter(
        spec_from_config(
            _nano_dflash2_config(
                num_heads=2,
                num_kv_heads=1,
                head_dim=32,
                vocab_size=192,
                num_target_layers=2,
                target_layer_ids=[0, 1],
            )
        )
    )
    dr.update(
        tree_unflatten(
            [
                (k, (mx.random.normal(v.shape) * 0.1).astype(mx.bfloat16))
                for k, v in tree_flatten(dr.parameters())
            ]
        )
    )
    mx.eval(dr.parameters())
    small = FastBlockDrafterRuntime(dr, TargetHead(model))

    env: dict[str, str] = {}
    profiles.apply_profile_env(
        args.profile,
        environ=env,
        runtime_env_overrides=s._server_runtime_env_overrides(args, None),
    )

    with (
        nm.nemochonk_reference_mode(),
        patch.dict(os.environ, env, clear=False),
        patch("mtplx.block_draft.load_or_cached_block_drafter", return_value=small),
        patch.object(s, "_begin_smart_fan_request", return_value=None),
        patch.object(s, "_end_smart_fan_request", return_value=None),
        patch.object(s, "_safe_stdout_print", return_value=None),
    ):
        for mode in ("mtp", "auto"):
            args.speculation = mode
            for live in (True, False):
                prompt = [1, 3] + [61, 62, 63, 64] * 8 + [4]
                bank = SessionBank(runtime=rt)
                for turn in (1, 2):
                    with patch.object(sl, "draft_chain", wraps=sl.draft_chain) as chain:
                        out = s._run_generation(
                            st,
                            prompt,
                            max_tokens=10,
                            temperature=None,
                            top_p=None,
                            top_k=None,
                            seed=42,
                            request_observability={},
                            session_id="A",
                            session_bank=bank,
                            session_restore_mode="reference_lease",
                            session_keep_live_ref=live,
                            session_template_hash="ta",
                            session_draft_head_identity="da",
                            session_policy_fingerprint="pa",
                        )
                    assert out["tokens"]
                    stats = out["stats"]
                    assert chain.call_count == 0
                    if turn == 2:
                        assert stats["cached_tokens"] == 45
                    if mode == "mtp":
                        cv = stats.get("compiled_verify") or {}
                        assert int(cv.get("compiled_calls", 0)) > 0
                        assert not cv.get("fallback_reasons")
                        assert "eager:eager_capture" not in (stats.get("decline_counters") or {})
                    prompt = prompt + out["tokens"] + [3, 65, 4]


def test_mistral_batch_sse_tool_extraction_and_qwen4_isolation(tmp_path: Path) -> None:
    """P1 #4: batch + SSE Mistral tool extraction + Qwen4 stream/batch isolation."""
    from unittest.mock import patch

    from fastapi.testclient import TestClient

    from mtplx import profiles
    from mtplx.server import openai as s
    from mtplx.tokenizers.tekken_v15 import TekkenV15Tokenizer
    from tests.test_server_openai import _fake_state

    snap = REAL_NANO_SNAPSHOT if REAL_NANO_SNAPSHOT.is_dir() else tmp_path
    if not REAL_NANO_SNAPSHOT.is_dir():
        _make_minimal_tekken_json(tmp_path / "tekken.json", vocab_size=256)
        (tmp_path / "params.json").write_text(json.dumps(_tiny_nano_params(256)), encoding="utf-8")
    tok = TekkenV15Tokenizer.from_file(snap, use_cache=False)

    st = _fake_state()
    st.args = args = s.parse_args(["--model", str(snap), "--warmup-tokens", "0"])
    st.profile = profiles.get_profile(args.profile)
    st.context_window = st.model_context_window_max = 1_048_576
    st.runtime.tokenizer = tok
    st.runtime.model_path = snap
    st.runtime.backend_id = args.backend_id
    st.backend_descriptor = s.descriptor_for_backend_id(args.backend_id)

    client = TestClient(s.create_app(st))
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]
    ids = (
        [34]
        + tok.encode_plain("plan")
        + [35, 9]
        + tok.encode_plain("read")
        + [32]
        + tok.encode_plain('{"path":"[THINK]hello[/THINK]"}')
    )

    def _reply(_state, prompt_ids, **kw):
        cb = kw.get("token_callback")
        if cb:
            for tid in ids:
                cb([tid])
        return {
            "text": tok.decode(ids),
            "tokens": ids,
            "prompt_tokens": len(prompt_ids),
            "stats": {
                "generation_mode": kw["generation_mode"],
                "mtp_depth": kw["depth"],
                "completion_tokens": len(ids),
            },
            "completion_tokens": len(ids),
            "finish_reason": "stop",
        }

    with patch.object(s, "_run_generation", _reply):
        for stream in (False, True):
            resp = client.post(
                "/v1/chat/completions",
                headers={"x-mtplx-cache-mode": "bypass"},
                json={
                    "stream": stream,
                    "tools": tools,
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": "Read a file."}],
                },
            )
            assert resp.status_code == 200
            if stream:
                frames = [
                    json.loads(line[6:])
                    for line in resp.text.splitlines()
                    if line.startswith("data: {")
                ]
                finish_reasons = [
                    c["finish_reason"]
                    for f in frames
                    for c in f.get("choices", [])
                    if c.get("finish_reason")
                ]
                tc_args = "".join(
                    tc.get("function", {}).get("arguments", "")
                    for f in frames
                    for c in f.get("choices", [])
                    for tc in (c.get("delta", {}).get("tool_calls") or [])
                )
                assert finish_reasons == ["tool_calls"]
                assert json.loads(tc_args) == {"path": "[THINK]hello[/THINK]"}
            else:
                choice = resp.json()["choices"][0]
                assert choice["finish_reason"] == "tool_calls"
                calls = choice["message"]["tool_calls"]
                assert len(calls) == 1
                assert calls[0]["function"]["name"] == "read"
                assert json.loads(calls[0]["function"]["arguments"]) == {
                    "path": "[THINK]hello[/THINK]"
                }

    # Qwen4 isolation: quoted [TOOL_CALLS] example must stay plain text with finish_reason="stop".
    qst = _fake_state()
    qst.args.reasoning_parser = "qwen4"
    qst.runtime.backend_id = "qwen4_moe"
    qst.runtime.tokenizer.apply_chat_template = lambda *a, **kw: [1, 2, 3]
    qst.runtime.tokenizer.decode = lambda seq, **kw: "".join(
        chr(i) for i in seq if 0 <= i < 128
    )
    qclient = TestClient(s.create_app(qst))
    qtext = 'Example: [TOOL_CALLS]read[ARGS]{"path":"a"}'

    def _qreply(_state, prompt_ids, **kw):
        cb = kw.get("token_callback")
        if cb:
            for ch in qtext:
                cb([ord(ch)])
        return {
            "text": qtext,
            "tokens": [ord(ch) for ch in qtext],
            "prompt_tokens": len(prompt_ids),
            "stats": {
                "generation_mode": kw["generation_mode"],
                "mtp_depth": kw["depth"],
                "completion_tokens": len(qtext),
            },
            "completion_tokens": len(qtext),
            "finish_reason": "stop",
        }

    with patch.object(s, "_run_generation", _qreply):
        for stream in (False, True):
            resp = qclient.post(
                "/v1/chat/completions",
                headers={"x-mtplx-cache-mode": "bypass"},
                json={
                    "stream": stream,
                    "tools": tools,
                    "max_tokens": 64,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": "Show an example."}],
                },
            )
            assert resp.status_code == 200
            if stream:
                frames = [
                    json.loads(line[6:])
                    for line in resp.text.splitlines()
                    if line.startswith("data: {")
                ]
                finish_reasons = [
                    c["finish_reason"]
                    for f in frames
                    for c in f.get("choices", [])
                    if c.get("finish_reason")
                ]
                content = "".join(
                    c.get("delta", {}).get("content") or ""
                    for f in frames
                    for c in f.get("choices", [])
                )
                tool_deltas = [
                    tc
                    for f in frames
                    for c in f.get("choices", [])
                    for tc in (c.get("delta", {}).get("tool_calls") or [])
                ]
                assert finish_reasons == ["stop"]
                assert content == qtext
                assert not tool_deltas
            else:
                choice = resp.json()["choices"][0]
                assert choice["finish_reason"] == "stop"
                assert choice["message"]["content"] == qtext
                assert "tool_calls" not in choice["message"]


def test_nemochonk_declines_propagate_to_health_without_warmup_leak() -> None:
    """P1 #5: Nano prefill incomplete + request decline deltas appear in /health once."""
    from mtplx import generation as gen
    from mtplx.engine import sites
    from mtplx.models import nemochonk as nm
    from mtplx.server import openai as s
    from tests.test_server_openai import _fake_state

    sites.reset_prefill_steps()
    nm.reset_nemochonk_decline_counters()
    try:
        before = gen._snapshot_nemochonk_declines()
        nm._record_native_decline("review_probe", "health propagation test")
        deltas = gen._delta_nemochonk_declines(before)
        assert deltas == {"nemochonk_review_probe": 1}

        req_declines = gen._record_process_prefill_steps(
            1, 2, qwen4=False, family="nemochonk", warmup=False, extra_declines=deltas
        )
        assert req_declines == {
            "nemochonk_prefill_incomplete": 1,
            "nemochonk_review_probe": 1,
        }
        # Warmup declines must stay isolated under prefill_warmup.
        gen._record_process_prefill_steps(
            0,
            1,
            qwen4=False,
            family="nemochonk",
            warmup=True,
            extra_declines={"nemochonk_warmup_probe": 2},
        )

        proc = sites.process_report()
        assert proc["prefill_native_steps"] == 1
        assert proc["prefill_total_steps"] == 2
        assert proc["prefill_coverage_basis"] == "custom_kernel_chunks"
        assert proc["decline_counters"]["nemochonk_prefill_incomplete"] == 1
        assert proc["decline_counters"]["nemochonk_review_probe"] == 1
        assert "nemochonk_warmup_probe" not in proc["decline_counters"]
        assert proc["prefill_warmup"]["decline_counters"] == {
            "nemochonk_prefill_incomplete": 1,
            "nemochonk_warmup_probe": 2,
        }

        st = _fake_state()
        st.runtime.backend_id = "nemochonk"
        receipt = s.build_runtime_receipt(st)
        assert receipt.prefill_native_steps == 1
        assert receipt.prefill_total_steps == 2
        assert receipt.decline_counters.get("nemochonk_prefill_incomplete") == 1
        assert receipt.decline_counters.get("nemochonk_review_probe") == 1
        assert "nemochonk_warmup_probe" not in receipt.decline_counters
    finally:
        sites.reset_prefill_steps()
        nm.reset_nemochonk_decline_counters()


def test_nemochonk_96gb_1m_preadmission_reaches_mtp_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0 #2a: 96 GB 1M request resolves MTP fallback before admission (no premature 507)."""
    import contextlib
    import io
    import os
    from types import SimpleNamespace as NS
    from unittest.mock import patch

    from mtplx import block_draft as bd, generation as gen, memory_plan as mp, profiles, runtime as rt_mod
    from mtplx.backends.descriptors import descriptor_from_runtime
    from mtplx.block_draft import serve_loop as sl
    from mtplx.engine_session import model_weights_bytes
    from mtplx.models import nemochonk as nm
    from mtplx.server import openai as s
    from mtplx.tokenizers.tekken_v15 import TekkenV15Tokenizer
    from tests.test_server_openai import _fake_state

    # Exercise auto admission on the Macs where Nano normally loads the sidecar.
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    if REAL_NANO_SNAPSHOT.is_dir() and REAL_DFLASH2_SNAPSHOT.is_dir():
        snap = REAL_NANO_SNAPSHOT
        cfg = rt_mod.load_config(snap)
        bd_path = sl.resolve_block_drafter_path(snap)
        w_bytes = int(model_weights_bytes(snap))
    else:
        snap = tmp_path / "nano_96g_snap"
        snap.mkdir()
        _make_minimal_tekken_json(snap / "tekken.json", vocab_size=256)
        cfg = _tiny_nano_params(256)
        cfg["hybrid_layer_pattern"] = (
            "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        )
        cfg["head_dim"] = 256
        cfg["n_kv_heads"] = 1
        cfg["max_position_embeddings"] = 1_048_576
        cfg["dsa"]["head_dim"] = 128
        cfg["gdp"].update(n_qk_heads=24, n_v_heads=24, qk_head_dim=128, v_head_dim=64)
        cfg["mtp"]["dsa"]["head_dim"] = 128
        (snap / "params.json").write_text(json.dumps(cfg), encoding="utf-8")
        bd_path = None
        w_bytes = 62_831_884_288

    tok = TekkenV15Tokenizer.from_file(snap, use_cache=False)
    st = _fake_state()
    st.args = args = s.parse_args(["--model", str(snap), "--warmup-tokens", "0"])
    st.profile = profiles.get_profile(args.profile)
    st.context_window = st.model_context_window_max = 1_048_576
    st.runtime = rt = rt_mod.MTPLXRuntime(
        NS(args=nm.ModelArgs.from_dict(cfg)),
        tok,
        snap,
        True,
        rt_mod.MTPContract(),
        backend_id="nemochonk",
        config=cfg,
    )
    st.backend_descriptor = descriptor_from_runtime(rt, args)
    st.requests_completed = 0
    st.begin_foreground = st.end_foreground = lambda: None

    env: dict[str, str] = {}
    profiles.apply_profile_env(
        args.profile,
        environ=env,
        runtime_env_overrides=s._server_runtime_env_overrides(args, None),
    )
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    rt_mod._export_derived_model_geometry(cfg)
    gb = mp.GIB
    wt = 780_773_888
    monkeypatch.setenv("MTPLX_CONTEXT_WINDOW_TOKENS", "1048576")
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", str(96 * gb))

    cap = mp.usable_engine_bytes(96 * gb)
    st.block_drafter_loaded_bytes = rt.block_drafter_bytes = wt
    st.block_drafter_active = True
    st.block_drafter_path = str(bd_path) if bd_path is not None else str(tmp_path)
    st.metal_memory_caps = {"memory_limit_bytes": cap}
    st.allow_swap = False

    pt, fixed = mp.block_drafter_ring_linear_terms(cfg, drafter_path=bd_path)
    tap_bytes = mp.block_drafter_prefill_transient_bytes(cfg, drafter_path=bd_path)
    base_kw = dict(
        total_ram_bytes=96 * gb,
        model_weights_bytes=w_bytes,
        model_max_context=1_048_576,
        kv_bytes_per_token=mp.dense_kv_bytes_per_token_from_config(cfg),
        kv_quantization="off",
        mtp_history_bytes_per_token=mp.mtp_history_bytes_per_token_from_config(cfg),
        fixed_cache_bytes=mp.gdn_state_bytes_from_config(cfg),
        usable_bytes_override=cap,
    )
    current = mp.plan_memory(
        **base_kw,
        block_drafter_bytes=wt,
        block_drafter_ring_bytes_per_token=pt,
        block_drafter_ring_fixed_bytes=fixed,
        block_drafter_tap_transient_bytes=tap_bytes,
    )
    control = mp.plan_memory(**base_kw, block_drafter_bytes=wt)
    assert current.context_window_fit < 1_048_576
    assert control.context_window_fit == 1_048_576
    rt._block_drafter_max_fit_tokens = st.block_drafter_max_fit_tokens = (
        current.context_window_fit
    )

    # Active reading simulates loaded weights + loaded drafter + 2 prior 900K rings.
    active = (
        58_516_754_878
        + wt
        + 2 * mp.block_drafter_ring_bytes(cfg, context_len=900_128, drafter_path=bd_path)
    )

    class _StopBeforeForward(BaseException):
        pass

    def _stop(*_a, **_kw):
        raise _StopBeforeForward

    rt.make_cache = rt.model.make_cache = _stop
    projected_by_plan: list[int] = []
    drafter_patch = (
        contextlib.nullcontext()
        if bd_path is not None
        else patch("mtplx.block_draft.resolve_block_drafter_path", return_value=tmp_path)
    )
    for plan in (current, control):
        st.memory_plan = plan
        ob: dict[str, object] = {}
        with (
            drafter_patch,
            patch.object(mx, "load", side_effect=AssertionError("no model reads")),
            patch.object(s, "_begin_smart_fan_request", return_value=None),
            patch.object(s, "_end_smart_fan_request", return_value=None),
            patch.object(s, "_safe_stdout_print", return_value=None),
            patch.object(s, "_read_system_memory", return_value=None),
            patch.object(s, "_release_allocator_pool"),
            patch.object(s, "_engine_idle_temporaries_bytes", return_value=0),
            patch.object(mx, "get_active_memory", return_value=active),
            patch.object(
                s,
                "_mlx_memory_stats_live",
                return_value={"ok": True, "active_memory_bytes": active, "cache_memory_bytes": 0},
            ),
            patch.object(s, "_footprint_floor", return_value=(active, {})),
            patch.object(bd, "load_or_cached_block_drafter", side_effect=_stop),
            patch.object(
                gen, "_maybe_generate_block_draft", wraps=gen._maybe_generate_block_draft
            ) as dispatch_spy,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with pytest.raises(_StopBeforeForward):
                s._run_generation(
                    st,
                    [61] * 1_048_448,
                    max_tokens=128,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    seed=42,
                    request_observability=ob,
                )
        assert dispatch_spy.call_count == 1
        assert dispatch_spy.call_args.kwargs["bypass_out"] == {
            "reason": "block_draft_memory_fallback_mtp",
            "requested_speculation_mode": "auto",
            "executed_speculation_mode": "mtp",
        }
        receipt = ob["prefill_admission_shed"]
        assert isinstance(receipt, dict)
        assert not receipt.get("refused")
        proj = int(receipt["projected_bytes_after"])
        assert proj <= cap
        projected_by_plan.append(proj)

    # Current plan excluding unused ring + tap matches weight-only control exactly.
    assert projected_by_plan[0] == projected_by_plan[1]
    assert projected_by_plan[0] / gb == pytest.approx(70.1467, abs=0.05)

    # Shorter requests within block_drafter_max_fit_tokens still price DFlash2 ring + tap.
    st.memory_plan = current
    geom_bd = s._admission_geometry(st, include_block_draft_ring=True)
    geom_mtp = s._admission_geometry(st, include_block_draft_ring=False)
    assert geom_bd.aux_bytes_per_token - geom_mtp.aux_bytes_per_token == pt
    assert geom_bd.resident_fixed_bytes - geom_mtp.resident_fixed_bytes == fixed
    assert geom_bd.flat_transient_bytes - geom_mtp.flat_transient_bytes == tap_bytes


def test_nemochonk_unbounded_ring_supersession_and_session_eviction(tmp_path: Path) -> None:
    """P0 #2b: 6-turn session retains <=1 unbounded ring, 0 clones on exclusive hits, 0 bytes after release."""
    import contextlib
    import io
    from unittest.mock import patch

    from mlx.utils import tree_flatten, tree_unflatten

    from mtplx import block_draft as bd, generation as gen, profiles, runtime as rt_mod
    from mtplx.backends.descriptors import descriptor_from_runtime
    from mtplx.block_draft.runtime import StaticContextRing
    from mtplx.models import nemochonk as nm
    from mtplx.server import openai as s
    from mtplx.session_bank import SessionBank
    from mtplx.tokenizers.tekken_v15 import TekkenV15Tokenizer
    from tests.test_server_openai import _fake_state
    from tests.test_v33_n8_nemochonk_dflash2 import (
        BlockDrafter,
        FastBlockDrafterRuntime,
        TargetHead,
        _nano_dflash2_config,
        spec_from_config,
    )
    from tests.test_v33_n8_nemochonk_model import _init_random_model, _tiny_args

    snap = REAL_NANO_SNAPSHOT if REAL_NANO_SNAPSHOT.is_dir() else tmp_path
    if not REAL_NANO_SNAPSHOT.is_dir():
        _make_minimal_tekken_json(tmp_path / "tekken.json", vocab_size=256)
        (tmp_path / "params.json").write_text(json.dumps(_tiny_nano_params(256)), encoding="utf-8")
    cfg = rt_mod.load_config(snap)
    tok = TekkenV15Tokenizer.from_file(snap, use_cache=False)

    model = _init_random_model(_tiny_args(hybrid_layer_pattern="M-*E"), seed=131)
    st = _fake_state()
    st.args = args = s.parse_args(
        ["--model", str(snap), "--warmup-tokens", "0", "--speculation", "block-drafter"]
    )
    st.profile = profiles.get_profile(args.profile)
    st.context_window = st.model_context_window_max = 1_048_576
    st.runtime = rt = rt_mod.MTPLXRuntime(
        model, tok, snap, True, rt_mod.MTPContract(), backend_id="nemochonk", config=cfg
    )
    st.backend_descriptor = descriptor_from_runtime(rt, args)
    st.requests_completed = 0
    st.begin_foreground = st.end_foreground = lambda: None

    dr = BlockDrafter(
        spec_from_config(
            _nano_dflash2_config(
                num_heads=2,
                num_kv_heads=1,
                head_dim=32,
                vocab_size=192,
                num_target_layers=2,
                target_layer_ids=[0, 1],
            )
        )
    )
    dr.update(
        tree_unflatten(
            [
                (k, (mx.random.normal(v.shape) * 0.1).astype(mx.bfloat16))
                for k, v in tree_flatten(dr.parameters())
            ]
        )
    )
    mx.eval(dr.parameters())
    small = FastBlockDrafterRuntime(dr, TargetHead(model))
    bank = SessionBank(runtime=rt)
    prompt = [1, 3] + [61, 62, 63, 64] * 8 + [4]
    expected_cached = [0, 40, 48, 56, 64, 72]
    orig_clone = StaticContextRing.clone
    drafter_patch = (
        contextlib.nullcontext()
        if REAL_DFLASH2_SNAPSHOT.is_dir()
        else patch("mtplx.block_draft.resolve_block_drafter_path", return_value=tmp_path)
    )

    with (
        nm.nemochonk_reference_mode(),
        drafter_patch,
        patch.object(bd, "load_or_cached_block_drafter", return_value=small),
        patch.object(StaticContextRing, "clone", autospec=True, side_effect=orig_clone) as clone_spy,
        patch.object(s, "_begin_smart_fan_request", return_value=None),
        patch.object(s, "_end_smart_fan_request", return_value=None),
        patch.object(s, "_safe_stdout_print", return_value=None),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        for turn in range(6):
            out = s._run_generation(
                st,
                prompt,
                max_tokens=5,
                temperature=None,
                top_p=None,
                top_k=None,
                seed=42,
                request_observability={},
                session_id="A",
                session_bank=bank,
                session_restore_mode="reference_lease",
                session_keep_live_ref=True,
                session_template_hash="ta",
                session_draft_head_identity="da",
                session_policy_fingerprint="pa",
            )
            assert out["tokens"]
            assert out["stats"]["executed_speculation_mode"] == "block-drafter"
            assert out["stats"]["cached_tokens"] == expected_cached[turn]
            rings = gen._get_block_draft_ring_cache(rt)
            assert rings is not None and len(rings) == 1
            prompt = prompt + out["tokens"] + [3, 65, 4]
        assert clone_spy.call_count == 0

        # A bounded-only ring in the same cache must be preserved untouched on release.
        bounded_ring = StaticContextRing(
            num_layers=2,
            num_kv_heads=1,
            head_dim=8,
            capacity=32,
            bounded=True,
            dtype=mx.bfloat16,
            window=16,
        )
        bounded_key = (12, 123456789)
        gen._put_block_draft_ring_cache(rt, bounded_key, bounded_ring, session_id="A")
        assert len(gen._get_block_draft_ring_cache(rt)) == 2

        bank.release_sessions(None, only_session_ids={"A"})
        rings = gen._get_block_draft_ring_cache(rt)
        assert bank.total_nbytes == 0
        assert rings is not None
        assert list(rings.keys()) == [bounded_key]
        gen._pop_block_draft_ring_cache(rt, bounded_key)
        assert len(rings) == 0
        assert sum(v.nbytes for v in rings.values()) == 0


def test_nemochonk_explicit_weight_only_unified_admission_across_contexts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0 #2c: explicit weight-only drafter bytes stay invariant across 32K/64K/900K and align with quantize.py."""
    import struct

    from mtplx.memory_plan import (
        GIB,
        ModelMemoryProfile,
        block_drafter_prefill_transient_bytes,
        block_drafter_ring_bytes,
        block_drafter_weights_bytes,
        plan_unified_admission,
    )

    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_BITS", raising=False)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_GROUP_SIZE", raising=False)

    cfg = (
        json.loads((REAL_NANO_SNAPSHOT / "params.json").read_text(encoding="utf-8"))
        if REAL_NANO_SNAPSHOT.is_dir()
        else {
            **_tiny_nano_params(),
            "hybrid_layer_pattern": (
                "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
            ),
            "head_dim": 256,
            "n_kv_heads": 1,
            "max_position_embeddings": 1_048_576,
            "dsa": {"n_heads": 4, "head_dim": 128, "topk": 2048},
            "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64},
            "mtp": {"num_layers": 1, "dsa": {"n_heads": 4, "head_dim": 128, "topk": 2048}},
        }
    )

    # Synthetic BF16 drafter header verifying attention_conv / mlp_conv / bridge exclusions match quantize.py:283.
    synth_dir = tmp_path / "synth_drafter"
    synth_dir.mkdir()
    (synth_dir / "config.json").write_text(
        json.dumps({"architectures": ["DFlash2DraftModel"], "hidden_size": 3072}),
        encoding="utf-8",
    )
    tensors = {
        "fc.weight": ("BF16", [3072, 15360]),
        "layers.0.self_attn.q_proj.weight": ("BF16", [3072, 3072]),
        "layers.0.attention_conv.kernel_projection.weight": ("BF16", [1536, 3072]),
        "layers.0.mlp_conv.kernel_projection.weight": ("BF16", [1536, 3072]),
        "selected_prefix_bridge.prev.weight": ("BF16", [3072, 3072]),
    }
    hdr: dict[str, dict[str, object]] = {}
    off = 0
    for name, (dt, shp) in tensors.items():
        nb = shp[0] * shp[1] * 2
        hdr[name] = {"dtype": dt, "shape": shp, "data_offsets": [off, off + nb]}
        off += nb
    hdr_raw = json.dumps(hdr).encode("utf-8")
    (synth_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr_raw)) + hdr_raw)

    def _q4_g64(out_d: int, in_d: int) -> int:
        return out_d * (in_d * 4 // 8) + 2 * out_d * (in_d // 64) * 2

    # Nano defaults to BF16 (unquantized) block drafter weights; MTPLX_BLOCK_DRAFTER_BITS=4
    # switches both load and pre-load memory admission to 4-bit group-64 pricing.
    expected_synth_bf16 = sum(shp[0] * shp[1] * 2 for _dt, shp in tensors.values())
    expected_synth_q4 = (
        _q4_g64(3072, 15360)
        + _q4_g64(3072, 3072)
        + 1536 * 3072 * 2
        + 1536 * 3072 * 2
        + 3072 * 3072 * 2
    )
    assert block_drafter_weights_bytes(cfg, drafter_path=synth_dir, active=True) == expected_synth_bf16
    monkeypatch.setenv("MTPLX_BLOCK_DRAFTER_BITS", "4")
    assert block_drafter_weights_bytes(cfg, drafter_path=synth_dir, active=True) == expected_synth_q4
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_BITS", raising=False)

    wt_bf16 = 1_843_440_128
    wt_q4 = 780_773_888
    bd_path = REAL_DFLASH2_SNAPSHOT if REAL_DFLASH2_SNAPSHOT.is_dir() else None
    if bd_path is not None:
        assert block_drafter_weights_bytes(cfg, drafter_path=bd_path, active=True) == wt_bf16
        monkeypatch.setenv("MTPLX_BLOCK_DRAFTER_BITS", "4")
        assert block_drafter_weights_bytes(cfg, drafter_path=bd_path, active=True) == wt_q4
        monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_BITS", raising=False)
    wt = wt_bf16

    weights_bytes = int(63.29 * 1000**3)
    profile = ModelMemoryProfile(
        config=cfg,
        model_weights_bytes=weights_bytes,
        has_mtp=True,
        block_drafter_bytes=wt,
        drafter_path=str(bd_path) if bd_path is not None else None,
    )
    for ctx in (32_768, 65_536, 900_128):
        adm_prof = plan_unified_admission(
            total_ram_bytes=128 * GIB,
            model_profile=profile,
            context_len=ctx,
        )
        adm_live = plan_unified_admission(
            total_ram_bytes=128 * GIB,
            model_profile=cfg,
            model_weights_bytes=weights_bytes,
            context_len=ctx,
            block_drafter_bytes=wt + 4096,
            drafter_path=bd_path,
        )
        expected_ring = block_drafter_ring_bytes(cfg, context_len=ctx, drafter_path=bd_path)
        assert adm_prof.block_drafter_bytes == wt
        assert adm_prof.block_drafter_ring_bytes == expected_ring
        # Live loaded count must be preferred over path estimate.
        assert adm_live.block_drafter_bytes == wt + 4096
        assert adm_live.block_drafter_ring_bytes == expected_ring

    # Rounded ring scales once per active lane; tap transient follows actual chunk size.
    adm_2lanes = plan_unified_admission(
        total_ram_bytes=256 * GIB,
        model_profile=profile,
        context_len=32_768,
        lanes=2,
        chunk_size=2048,
    )
    assert adm_2lanes.block_drafter_bytes == wt
    assert adm_2lanes.block_drafter_ring_bytes == 2 * block_drafter_ring_bytes(
        cfg, context_len=32_768, drafter_path=bd_path
    )
    adm_c2k = plan_unified_admission(
        total_ram_bytes=128 * GIB,
        model_profile=profile,
        context_len=32_768,
        chunk_size=2048,
    )
    adm_c4k = plan_unified_admission(
        total_ram_bytes=128 * GIB,
        model_profile=profile,
        context_len=32_768,
        chunk_size=4096,
    )
    tap_2k = block_drafter_prefill_transient_bytes(cfg, chunk_size=2048, drafter_path=bd_path)
    tap_4k = block_drafter_prefill_transient_bytes(cfg, chunk_size=4096, drafter_path=bd_path)
    assert tap_4k == 2 * tap_2k
    assert adm_c4k.transient_peak_bytes - adm_c2k.transient_peak_bytes >= (tap_4k - tap_2k)

    # 96 GiB / 851,968-token pre-load admission replay (no live block_drafter_bytes override):
    # honest BF16 drafter pricing rejects DFlash2 ring and selects explicit MTP fallback!
    adm_96_dflash = plan_unified_admission(
        total_ram_bytes=96 * GIB,
        model_profile=cfg,
        model_weights_bytes=weights_bytes,
        context_len=851_968,
        drafter_path=bd_path,
        include_block_drafter_ring=True,
    )
    adm_96_mtp = plan_unified_admission(
        total_ram_bytes=96 * GIB,
        model_profile=cfg,
        model_weights_bytes=weights_bytes,
        context_len=851_968,
        drafter_path=bd_path,
        include_block_drafter_ring=False,
    )
    assert adm_96_dflash.admitted is False
    assert adm_96_mtp.admitted is True
    assert adm_96_mtp.block_drafter_ring_bytes == 0
    if bd_path is not None:
        assert adm_96_dflash.block_drafter_bytes == wt_bf16
        assert adm_96_mtp.block_drafter_bytes == wt_bf16

    # MTP fallback with resident drafter weights excludes ring + tap while keeping weights.
    adm_mtp_res = plan_unified_admission(
        total_ram_bytes=96 * GIB,
        model_profile=profile,
        context_len=1_048_576,
        include_block_drafter_ring=False,
    )
    assert adm_mtp_res.admitted is True
    assert adm_mtp_res.block_drafter_bytes == wt
    assert adm_mtp_res.block_drafter_ring_bytes == 0
