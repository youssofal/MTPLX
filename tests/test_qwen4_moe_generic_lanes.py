"""Shape-generic Qwen4 speed lanes unlocked for ``qwen4_moe`` (hidden=2048)."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn

from mtplx import qwen4_draft_device_chain as device_chain
from mtplx import qwen4_draft_k20_prescatter as prescatter
from mtplx.fast_sampling import sparse_distribution_from_mlx_logits
from mtplx.frspec_draft import install_frspec_draft_head, load_frspec_ids
from mtplx.models.qwen4_exp import Qwen4ExpMTP
from mtplx.profiles import normalize_runtime_env_overrides
from mtplx.sampling import SamplerConfig
from mtplx.server import openai

QWEN4_MOE_FIXTURE = Path(__file__).parent / "fixtures" / "qwen4_moe" / "config.json"

DECOUPLED_GENERIC_LANES = (
    "MTPLX_FRSPEC_DRAFT",
    "MTPLX_QWEN4_DRAFT_K20_PRESCATTER",
    "MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN",
    "MTPLX_QWEN4_COMPILED_MTP_PREPARE",
    "MTPLX_QWEN4_BATCHED_TARGET_DISTRIBUTIONS",
    "MTPLX_QWEN4_PLE_PREFILL_LOOKAHEAD",
    "MTPLX_QWEN4_PLE_FIRST_GATHER_EARLY",
)

FLASH_NEXT_ONLY_LANES = (
    "MTPLX_QWEN4_FIXED_M4_VERIFY",
    "MTPLX_COMPILED_VERIFY",
    "MTPLX_QWEN4_M4_STAGE3",
    "MTPLX_QWEN4_M4_ROUTED_DOWN_REDUCE",
    "MTPLX_QWEN4_M4_ROUTED_DOWN_RESIDUAL_TAIL",
    "MTPLX_QWEN4_M4_ROUTED_GLU",
    "MTPLX_QWEN4_ROUTE_KERNEL",
    "MTPLX_QWEN4_OPDIET",
    "MTPLX_QWEN4_VERIFY_GLUE",
    "MTPLX_QWEN4_VERIFY_GLUE_ITEMS",
    "MTPLX_QSA_M4_FUSED_KV_GATHER",
)


def _qwen4_moe_config(
    *, q8_lm_head: bool = False, ngram_sidecar: bool = False
) -> dict[str, Any]:
    cfg = copy.deepcopy(json.loads(QWEN4_MOE_FIXTURE.read_text(encoding="utf-8")))
    if ngram_sidecar:
        cfg["text_config"]["ngram_sidecar"] = True
    if q8_lm_head:
        cfg["quantization"] = {
            "group_size": 32,
            "bits": 4,
            "mode": "affine",
            "language_model.lm_head": {
                "group_size": 64,
                "bits": 8,
                "mode": "affine",
            },
        }
    return cfg


def _flash_next_optimized_config() -> dict[str, Any]:
    quantization: dict[str, Any] = {"bits": 4, "group_size": 64, "mode": "affine"}
    quantization["language_model.lm_head"] = {
        "bits": 8,
        "group_size": 64,
        "mode": "affine",
    }
    shared = {"bits": 8, "group_size": 64, "mode": "affine"}
    routed = {"bits": 4, "group_size": 32, "mode": "affine"}
    for layer in range(48):
        prefix = f"language_model.model.layers.{layer}.mlp."
        quantization[prefix + "gate"] = dict(shared)
        quantization[prefix + "shared_expert_gate"] = dict(shared)
        for name in ("gate_proj", "up_proj", "down_proj"):
            quantization[prefix + "shared_expert." + name] = dict(shared)
            quantization[prefix + "switch_mlp." + name] = dict(routed)
    return {
        "model_type": "qwen4_exp",
        "quantization": quantization,
        "text_config": {
            "model_type": "qwen4_exp_text",
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "hc_count": 4,
            "hc_lowrank": 320,
            "indexer_compress_ratio": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "ple_layer_ids": [2],
            "ngram_size": 3,
            "ngram_vocab_size_base": 20_000_000,
            "heads_per_ngram": 8,
            "ple_embed_dim": 2560,
            "ngram_sidecar": True,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "vocab_size": 248_320,
        },
    }


@pytest.fixture
def _clean_qwen4_env(monkeypatch: pytest.MonkeyPatch) -> None:
    keys = (
        *openai._QWEN4_LANE_KEYS,
        *FLASH_NEXT_ONLY_LANES,
        "MTPLX_BATCH_TARGET_ARRAYS",
        "MTPLX_LAZY_TARGET_DISTRIBUTIONS",
        "MTPLX_QSA_GATHER",
        "MTPLX_FUSED_GATE_UP",
    )
    for key in keys:
        monkeypatch.delenv(key, raising=False)


def _serve_args(model_dir: Path, *, load_mtp: bool = True) -> argparse.Namespace:
    return argparse.Namespace(
        model=str(model_dir),
        verify_strategy="batched",
        generation_mode="mtp",
        scheduler_mode="serial",
        load_mtp=load_mtp,
    )


@pytest.mark.usefixtures("_clean_qwen4_env")
def test_qwen4_moe_forged_enables_generic_and_dual_width_verify_lanes(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "qwen4-35b-a3b"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(_qwen4_moe_config(q8_lm_head=True, ngram_sidecar=True)),
        encoding="utf-8",
    )
    args = _serve_args(model_dir)
    assert openai._served_model_is_qwen4_generic_lane_eligible(args) is True
    assert openai._served_model_is_qwen4_fixed_m4(args) is True

    overrides = openai._server_runtime_env_overrides(args, {})
    for key in DECOUPLED_GENERIC_LANES:
        assert overrides.get(key) == "1", key
    assert overrides["MTPLX_FRSPEC_VOCAB"] == "builtin:qwen38-code-64k"
    assert overrides["MTPLX_BATCH_TARGET_ARRAYS"] == "1"
    assert overrides["MTPLX_LAZY_TARGET_DISTRIBUTIONS"] == "0"
    assert overrides["MTPLX_QWEN4_FIXED_M4_VERIFY"] == "1"
    assert overrides["MTPLX_COMPILED_VERIFY"] == "1"
    assert normalize_runtime_env_overrides(overrides) == overrides


@pytest.mark.usefixtures("_clean_qwen4_env")
def test_qwen4_moe_sidecar_file_arms_ple_lookahead_even_without_config_flag(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "qwen4-35b-sidecar-file"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(_qwen4_moe_config(q8_lm_head=False, ngram_sidecar=False)),
        encoding="utf-8",
    )
    (model_dir / "ngram-table.safetensors").write_bytes(b"")
    overrides = openai._server_runtime_env_overrides(_serve_args(model_dir), {})
    assert overrides.get("MTPLX_QWEN4_PLE_PREFILL_LOOKAHEAD") == "1"
    assert overrides.get("MTPLX_QWEN4_PLE_FIRST_GATHER_EARLY") == "1"


@pytest.mark.usefixtures("_clean_qwen4_env")
def test_qwen4_moe_unforged_respects_pack_contracts(tmp_path: Path) -> None:
    model_dir = tmp_path / "qwen4-35b-raw"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(_qwen4_moe_config(q8_lm_head=False, ngram_sidecar=False)),
        encoding="utf-8",
    )
    overrides = openai._server_runtime_env_overrides(_serve_args(model_dir), {})
    assert overrides.get("MTPLX_QWEN4_BATCHED_TARGET_DISTRIBUTIONS") == "1"
    assert overrides.get("MTPLX_BATCH_TARGET_ARRAYS") == "1"
    assert overrides.get("MTPLX_LAZY_TARGET_DISTRIBUTIONS") == "0"
    assert overrides.get("MTPLX_QWEN4_COMPILED_MTP_PREPARE") == "1"
    # Without Q8/g64 lm_head or SSD n-gram sidecar, pack-checked lanes stay off.
    for key in (
        "MTPLX_FRSPEC_DRAFT",
        "MTPLX_FRSPEC_VOCAB",
        "MTPLX_QWEN4_DRAFT_K20_PRESCATTER",
        "MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN",
        "MTPLX_QWEN4_PLE_PREFILL_LOOKAHEAD",
        "MTPLX_QWEN4_PLE_FIRST_GATHER_EARLY",
        "MTPLX_QWEN4_M4_STAGE3",
        "MTPLX_QWEN4_ROUTE_KERNEL",
    ):
        assert key not in overrides, key


@pytest.mark.usefixtures("_clean_qwen4_env")
def test_qwen4_moe_no_load_mtp_and_operator_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "qwen4-35b-overrides"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(_qwen4_moe_config(q8_lm_head=True, ngram_sidecar=True)),
        encoding="utf-8",
    )

    no_mtp = openai._server_runtime_env_overrides(
        _serve_args(model_dir, load_mtp=False), {}
    )
    for key in (
        "MTPLX_QWEN4_COMPILED_MTP_PREPARE",
        "MTPLX_FRSPEC_DRAFT",
        "MTPLX_FRSPEC_VOCAB",
        "MTPLX_QWEN4_DRAFT_K20_PRESCATTER",
        "MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN",
    ):
        assert key not in no_mtp, key
    assert no_mtp.get("MTPLX_QWEN4_BATCHED_TARGET_DISTRIBUTIONS") == "1"
    assert no_mtp.get("MTPLX_QWEN4_PLE_PREFILL_LOOKAHEAD") == "1"
    assert no_mtp.get("MTPLX_QWEN4_PLE_FIRST_GATHER_EARLY") == "1"

    args = _serve_args(model_dir)
    monkeypatch.setenv("MTPLX_FRSPEC_DRAFT", "0")
    overrides = openai._server_runtime_env_overrides(args, {})
    for key in (
        "MTPLX_FRSPEC_DRAFT",
        "MTPLX_FRSPEC_VOCAB",
        "MTPLX_QWEN4_DRAFT_K20_PRESCATTER",
        "MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN",
    ):
        assert key not in overrides, key
    monkeypatch.delenv("MTPLX_FRSPEC_DRAFT")

    monkeypatch.setenv("MTPLX_QWEN4_BATCHED_TARGET_DISTRIBUTIONS", "0")
    overrides = openai._server_runtime_env_overrides(args, {})
    for key in (
        "MTPLX_QWEN4_BATCHED_TARGET_DISTRIBUTIONS",
        "MTPLX_BATCH_TARGET_ARRAYS",
        "MTPLX_LAZY_TARGET_DISTRIBUTIONS",
    ):
        assert key not in overrides, key
    monkeypatch.delenv("MTPLX_QWEN4_BATCHED_TARGET_DISTRIBUTIONS")

    for key in (
        "MTPLX_QWEN4_COMPILED_MTP_PREPARE",
        "MTPLX_QWEN4_PLE_PREFILL_LOOKAHEAD",
        "MTPLX_QWEN4_PLE_FIRST_GATHER_EARLY",
        "MTPLX_QWEN4_DRAFT_K20_PRESCATTER",
        "MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN",
    ):
        monkeypatch.setenv(key, "0")
        overrides = openai._server_runtime_env_overrides(args, {})
        assert key not in overrides, key
        monkeypatch.delenv(key)


@pytest.mark.usefixtures("_clean_qwen4_env")
def test_flash_next_fixed_m4_lanes_remain_unchanged(tmp_path: Path) -> None:
    model_dir = tmp_path / "flash-next"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(_flash_next_optimized_config()), encoding="utf-8"
    )
    args = _serve_args(model_dir)
    assert openai._served_model_is_qwen4_fixed_m4(args) is True
    overrides = openai._server_runtime_env_overrides(args, {})
    for key in (*DECOUPLED_GENERIC_LANES, *FLASH_NEXT_ONLY_LANES):
        if key == "MTPLX_QWEN4_VERIFY_GLUE_ITEMS":
            assert overrides.get(key) == "qsa_rope,qsa_rope_idx"
        else:
            assert overrides.get(key) == "1", key
    assert overrides["MTPLX_FRSPEC_VOCAB"] == "builtin:qwen38-code-64k"
    assert overrides["MTPLX_BATCH_TARGET_ARRAYS"] == "1"
    assert overrides["MTPLX_LAZY_TARGET_DISTRIBUTIONS"] == "0"


def test_builtin_frspec_vocab_matches_qwen4_moe_vocab_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _qwen4_moe_config()
    vocab_size = int(cfg["text_config"]["vocab_size"])
    assert vocab_size == 248_320

    monkeypatch.setenv("MTPLX_FRSPEC_VOCAB", "builtin:qwen38-code-64k")
    monkeypatch.delenv("MTPLX_FRSPEC_N", raising=False)
    ids = load_frspec_ids()
    assert ids is not None
    ids_np = np.asarray(ids, dtype=np.int64)
    assert ids_np.shape == (65_536,)
    assert int(ids_np[0]) >= 0
    assert int(ids_np[-1]) < vocab_size
    assert bool(np.all(ids_np[1:] > ids_np[:-1]))


def _build_hidden_2048_frspec_head(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    vocab_rows: int = 96,
    kept_ids: list[int] | None = None,
) -> tuple[nn.QuantizedLinear, Any, SimpleNamespace]:
    hidden_size = 2048
    if kept_ids is None:
        kept_ids = sorted(range(1, vocab_rows, 3))
    rng = np.random.default_rng(2048)
    weight = rng.standard_normal((vocab_rows, hidden_size)).astype(np.float32) * 0.05
    linear = nn.Linear(hidden_size, vocab_rows, bias=False)
    linear.weight = mx.array(weight, dtype=mx.float16)
    native = nn.QuantizedLinear.from_linear(
        linear, group_size=64, bits=8, mode="affine"
    )
    mx.eval(native.parameters())

    vocab_file = tmp_path / "frspec-2048.json"
    vocab_file.write_text(json.dumps({"ids": kept_ids}), encoding="utf-8")
    monkeypatch.setenv("MTPLX_FRSPEC_VOCAB", str(vocab_file))
    monkeypatch.delenv("MTPLX_FRSPEC_N", raising=False)
    monkeypatch.delenv("MTPLX_FRSPEC_LEGACY", raising=False)

    text = SimpleNamespace(_mtplx_native_mtp_draft_head=lambda: native)

    def _bind(head: Any) -> None:
        text._mtp_draft_head_logits = head.__call__

    text._mtplx_bind_draft_lm_head = _bind
    report = install_frspec_draft_head(text)
    assert report["installed"] is True
    assert report["vocab_rows"] == vocab_rows
    assert report["n"] == len(kept_ids)
    return native, text._mtplx_frspec_draft_head, text


def test_frspec_draft_hidden_2048_projection_parity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    kept_ids = sorted(range(2, 96, 3))
    native, frspec_head, _text = _build_hidden_2048_frspec_head(
        monkeypatch, tmp_path, vocab_rows=96, kept_ids=kept_ids
    )
    rng = np.random.default_rng(42)
    x = mx.array(rng.standard_normal((1, 1, 2048)).astype(np.float16))
    full_logits = native(x)
    frspec_head.arm_prescatter_capture(True)
    dense_logits = frspec_head(x)
    compact_row = frspec_head.take_prescatter_row(dense_logits)
    assert compact_row is not None
    mx.eval(full_logits, dense_logits, compact_row)

    assert tuple(dense_logits.shape) == (1, 1, 96)
    assert tuple(compact_row.shape) == (1, 1, len(kept_ids))
    # Kept rows match native Q8/g64 lm_head bit-for-bit; compact row matches scattered slots.
    assert bool(mx.array_equal(compact_row, full_logits[..., kept_ids]).item())
    assert bool(
        mx.array_equal(dense_logits[..., kept_ids], full_logits[..., kept_ids]).item()
    )
    pruned_ids = [idx for idx in range(96) if idx not in set(kept_ids)]
    assert bool(
        mx.all(dense_logits[..., pruned_ids].astype(mx.float32) < -1.0e20).item()
    )


def test_sampled_draft_chain_hidden_2048_parity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    kept_ids = sorted(range(1, 96, 2))  # 48 kept rows out of 96
    _native, frspec_head, text = _build_hidden_2048_frspec_head(
        monkeypatch, tmp_path, vocab_rows=96, kept_ids=kept_ids
    )
    sampler = SamplerConfig(temperature=0.8, top_p=0.9, top_k=12)
    rt = SimpleNamespace(model=SimpleNamespace(language_model=text))
    plan, reason = device_chain.claim(rt, sampler)
    assert reason is None
    assert plan is not None
    try:
        rng = np.random.default_rng(7)
        x = mx.array(rng.standard_normal((1, 1, 2048)).astype(np.float16))
        dense_logits = frspec_head(x)
        cand_local, cand_vals, cand_probs = device_chain.device_support(
            plan, dense_logits
        )
        u = float(np.random.default_rng(123).random())
        predicted = device_chain.device_predict(
            plan, cand_local, cand_vals, cand_probs, mx.array(u, dtype=mx.float32)
        )
        mx.eval(dense_logits, cand_local, cand_vals, cand_probs, predicted)

        chain_dist = device_chain.host_distribution(
            plan,
            np.asarray(cand_local),
            np.asarray(cand_vals),
            np.asarray(cand_probs),
        )
        assert chain_dist is not None
        host_token = device_chain.host_pick(chain_dist, u)
        assert int(predicted.item()) == host_token

        # Compare against the stock full-vocab sparse distribution over dense logits.
        stock_dist = sparse_distribution_from_mlx_logits(dense_logits[0, 0], sampler)
        assert np.array_equal(chain_dist.token_ids, stock_dist.token_ids)
        assert np.allclose(chain_dist.probs, stock_dist.probs, rtol=1e-5, atol=1e-6)
        assert host_token == device_chain.host_pick(stock_dist, u)
    finally:
        device_chain.release(plan)


def test_prescatter_k20_and_greedy_hidden_2048_parity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    kept_ids = sorted(range(0, 96, 2))  # 48 kept rows out of 96
    _native, frspec_head, _text = _build_hidden_2048_frspec_head(
        monkeypatch, tmp_path, vocab_rows=96, kept_ids=kept_ids
    )
    ids_np = np.asarray(kept_ids, dtype=np.int64)
    sampler = SamplerConfig(temperature=0.9, top_p=0.95, top_k=10)
    plan = prescatter.DraftK20PrescatterPlan(
        head=frspec_head,
        ids_np=ids_np,
        ids_mx=frspec_head._ids,
        rows=len(kept_ids),
        vocab_rows=96,
        top_k=10,
        temperature=0.9,
        top_p=0.95,
        route="native_mtp_head",
        greedy=False,
    )
    frspec_head.arm_prescatter_capture(True)
    try:
        rng = np.random.default_rng(99)
        x = mx.array(rng.standard_normal((1, 1, 2048)).astype(np.float16))
        dense_logits = frspec_head(x)
        compact_row = prescatter.take_compact_row(plan, dense_logits)
        tok_rows, prob_rows, vocab_size = prescatter.prescatter_serial_support_arrays(
            plan, compact_row, sampler
        )
        mx.eval(dense_logits)
        assert vocab_size == 96

        stock_dist = sparse_distribution_from_mlx_logits(dense_logits[0, 0], sampler)
        # Re-normalize top-p filtered support from prescatter to compare with stock.
        keep = prob_rows[0] > 0
        kept_toks = tok_rows[0][keep]
        kept_probs = prob_rows[0][keep]
        order = np.argsort(kept_toks)
        kept_toks = kept_toks[order]
        kept_probs = kept_probs[order] / kept_probs.sum()
        assert np.array_equal(kept_toks, stock_dist.token_ids)
        assert np.allclose(kept_probs, stock_dist.probs, rtol=1e-5, atol=1e-6)

        # Greedy argmax parity on a second hidden=2048 vector.
        x2 = mx.array(rng.standard_normal((1, 1, 2048)).astype(np.float16))
        dense_logits_2 = frspec_head(x2)
        greedy_tok, _ = prescatter.greedy_chain_step(
            plan, dense_logits_2, want_confidence=False
        )
        stock_argmax = mx.argmax(dense_logits_2[0, 0], axis=-1)
        mx.eval(greedy_tok, stock_argmax)
        assert int(greedy_tok.item()) == int(stock_argmax.item())
    finally:
        prescatter.release_draft_route(plan)


def test_compiled_mtp_prepare_at_hidden_2048_hc4() -> None:
    d = 2048
    hc = 4
    stub = SimpleNamespace(
        _hc=hc,
        pre_fc_norm_embedding=nn.RMSNorm(d, eps=1e-6),
        pre_fc_norm_hidden=nn.RMSNorm(d * hc, eps=1e-6),
        fc_embedding=nn.Linear(d, d, bias=False),
        fc_hidden=nn.Linear(d, d, bias=False),
    )
    stub._prepare_inputs_eager = lambda widened, tok_emb: (
        Qwen4ExpMTP._prepare_inputs_eager(stub, widened, tok_emb)
    )
    stub._mtp_prepare_inputs_impl = stub._prepare_inputs_eager
    mx.eval(
        stub.pre_fc_norm_embedding.parameters(),
        stub.pre_fc_norm_hidden.parameters(),
        stub.fc_embedding.parameters(),
        stub.fc_hidden.parameters(),
    )

    report = Qwen4ExpMTP.install_compiled_prepare(stub)
    assert report["installed"] is True
    assert report["shape"] == [1, 1, d * hc]

    widened = (mx.arange(d * hc, dtype=mx.float32) % 31).reshape(1, 1, d * hc) / 31.0
    tok_emb = (mx.arange(d, dtype=mx.float32) % 19).reshape(1, 1, d) / 19.0
    expected = stub._prepare_inputs_eager(widened, tok_emb)
    actual = stub._mtp_prepare_inputs_impl(widened, tok_emb)
    mx.eval(expected, actual)
    assert bool(mx.array_equal(actual, expected).item())
