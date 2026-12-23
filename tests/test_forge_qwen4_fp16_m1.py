"""CPU-only unit tests for Qwen4 FP16 forge fixes (external-drive CPU guard and A_log dtype)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

from mtplx.commands import forge_qwen4_exp as lane
from mtplx.models.qwen4_exp import Model, ModelArgs, TextArgs


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


# ----------------------------------------------------------------- CPU device guard


def test_cpu_forge_body_env_overrides_and_external_volume_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_dir = tmp_path / "local_source"
    local_dir.mkdir()
    external_dir = Path("/Volumes/MockExternalForgeDrive/Qwen4-Source")
    monkeypatch.setattr("mtplx.attention_split._gpu_generation", lambda: 13)

    # Auto mode (unset or "auto"): internal path stays default, /Volumes/* uses CPU.
    monkeypatch.delenv("MTPLX_FORGE_CPU_BODY", raising=False)
    assert lane._use_cpu_forge_body(local_dir) is False
    assert lane._use_cpu_forge_body(external_dir) is True

    monkeypatch.setenv("MTPLX_FORGE_CPU_BODY", "auto")
    assert lane._use_cpu_forge_body(local_dir) is False
    assert lane._use_cpu_forge_body(external_dir) is True

    # Explicit "1" / "true" forces CPU even for local storage.
    for val in ("1", "true", "TRUE", "yes"):
        monkeypatch.setenv("MTPLX_FORGE_CPU_BODY", val)
        assert lane._use_cpu_forge_body(local_dir) is True
        assert lane._use_cpu_forge_body(external_dir) is True

    # Explicit "0" / "false" disables CPU mode even for external volumes.
    for val in ("0", "false", "FALSE", "no"):
        monkeypatch.setenv("MTPLX_FORGE_CPU_BODY", val)
        assert lane._use_cpu_forge_body(local_dir) is False
        assert lane._use_cpu_forge_body(external_dir) is False

    # From M4 on the GPU converts from an external drive as well.
    monkeypatch.setenv("MTPLX_FORGE_CPU_BODY", "auto")
    for generation, uses_cpu in ((14, True), (15, True), (16, False), (17, False)):
        monkeypatch.setattr("mtplx.attention_split._gpu_generation", lambda: generation)
        assert lane._use_cpu_forge_body(external_dir) is uses_cpu
    monkeypatch.setattr("mtplx.attention_split._gpu_generation", lambda: 13)

    # Root "/" and "/Volumes" itself are never treated as external volumes.
    monkeypatch.delenv("MTPLX_FORGE_CPU_BODY", raising=False)
    assert lane._use_cpu_forge_body(Path("/")) is False
    assert lane._use_cpu_forge_body(Path("/Volumes")) is False


def test_forge_device_guard_restores_default_device_on_return_and_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    local_dir = tmp_path / "local_source"
    local_dir.mkdir()
    monkeypatch.setenv("MTPLX_FORGE_CPU_BODY", "1")

    sentinel_gpu = object()
    device_state = {"current": sentinel_gpu}
    history: list[Any] = []

    def fake_default_device():
        return device_state["current"]

    def fake_set_default_device(dev):
        device_state["current"] = dev
        history.append(dev)

    monkeypatch.setattr(mx, "default_device", fake_default_device)
    monkeypatch.setattr(mx, "set_default_device", fake_set_default_device)

    with lane._forge_device_guard(local_dir, stage="body") as used_cpu:
        assert used_cpu is True
        assert device_state["current"] == mx.cpu
    assert device_state["current"] is sentinel_gpu
    assert history == [mx.cpu, sentinel_gpu]
    assert "using CPU device" in capsys.readouterr().err

    history.clear()
    with pytest.raises(RuntimeError, match="boom"):
        with lane._forge_device_guard(local_dir, stage="mtp") as used_cpu:
            assert used_cpu is True
            assert device_state["current"] == mx.cpu
            raise RuntimeError("boom")
    assert device_state["current"] is sentinel_gpu
    assert history == [mx.cpu, sentinel_gpu]
    assert "using CPU device" in capsys.readouterr().err

    # When disabled, device calls are skipped completely.
    history.clear()
    monkeypatch.setenv("MTPLX_FORGE_CPU_BODY", "0")
    with lane._forge_device_guard(Path("/Volumes/MockExternalForgeDrive/src"), stage="body") as used_cpu:
        assert used_cpu is False
        assert device_state["current"] is sentinel_gpu
    assert history == []


# ----------------------------------------------------------------- FP16 A_log casting


def test_cast_body_weights_casts_bf16_a_log_to_fp16_and_preserves_bf16_and_f32_contracts() -> None:
    predicate = Model.cast_predicate.fget(None)
    raw = {
        "language_model.model.layers.0.linear_attn.A_log": mx.array([-1.5, -0.25, 0.5, 1.25], dtype=mx.bfloat16),
        "language_model.model.layers.1.linear_attn.A_log": mx.array([-2.0, -0.5, 0.25, 0.75], dtype=mx.float32),
        "language_model.model.layers.0.linear_attn.dt_bias": mx.array([0.1, 0.2, 0.3, 0.4], dtype=mx.bfloat16),
        "language_model.model.layers.0.ple.ple_embedding.layer_multipliers": mx.array([1, 2, 3], dtype=mx.int64),
    }

    # FP16 target: BF16 A_log casts to float16, F32 A_log stays float32, int64 stays int64, 0 BF16 left.
    fp16_out = lane._cast_body_weights(raw, target_dtype=mx.float16, cast_predicate=predicate)
    assert fp16_out["language_model.model.layers.0.linear_attn.A_log"].dtype == mx.float16
    assert fp16_out["language_model.model.layers.1.linear_attn.A_log"].dtype == mx.float32
    assert fp16_out["language_model.model.layers.0.linear_attn.dt_bias"].dtype == mx.float16
    assert fp16_out["language_model.model.layers.0.ple.ple_embedding.layer_multipliers"].dtype == mx.int64
    assert all(v.dtype != mx.bfloat16 for v in fp16_out.values())
    mx.eval(list(fp16_out.values()))
    assert fp16_out["language_model.model.layers.0.linear_attn.A_log"].tolist() == [-1.5, -0.25, 0.5, 1.25]

    # BF16 target: BF16 A_log stays bfloat16 and F32 A_log stays float32 (existing behavior intact).
    bf16_out = lane._cast_body_weights(raw, target_dtype=mx.bfloat16, cast_predicate=predicate)
    assert bf16_out["language_model.model.layers.0.linear_attn.A_log"].dtype == mx.bfloat16
    assert bf16_out["language_model.model.layers.1.linear_attn.A_log"].dtype == mx.float32
    assert bf16_out["language_model.model.layers.0.linear_attn.dt_bias"].dtype == mx.bfloat16
    assert bf16_out["language_model.model.layers.0.ple.ple_embedding.layer_multipliers"].dtype == mx.int64


def _tiny_qwen4_source(root: Path, *, a_log_dtype: mx.Dtype = mx.bfloat16) -> Path:
    args = TextArgs(
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        vocab_size=128,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        hc_count=2,
        hc_lowrank=16,
        ple_layer_ids=[2],
        ple_embed_dim=640,
        heads_per_ngram=2,
        ngram_vocab_size_base=7,
        make_ngram_vocab_size_divisible_by=4,
        ngram_sidecar=True,
    )
    config = {"model_type": "qwen4_exp", "torch_dtype": "bfloat16", "text_config": asdict(args)}
    model = Model(ModelArgs.from_dict(config))
    raw: dict[str, mx.array] = {}
    experts: dict[str, mx.array] = {}
    mx.random.seed(7)
    for key, value in tree_flatten(model.parameters()):
        if mx.issubdtype(value.dtype, mx.floating):
            dt = a_log_dtype if key.endswith("A_log") else mx.bfloat16
            value = (mx.random.normal(value.shape) * 0.03).astype(dt)
        if ".switch_mlp." in key:
            experts[key] = value
            continue
        raw_key = key.replace("language_model.model.", "model.language_model.", 1)
        if key == "language_model.lm_head.weight":
            raw_key = "lm_head.weight"
        if key.endswith("ple.conv_weight"):
            raw_key = raw_key.replace("ple.conv_weight", "ple.conv1d.weight")
            value = value.swapaxes(1, 2)
        elif key.endswith("linear_attn.conv1d.weight"):
            value = value.swapaxes(1, 2)
        raw[raw_key] = value
    for i in range(args.num_hidden_layers):
        prefix = f"language_model.model.layers.{i}.mlp"
        gate, up, down = [experts[f"{prefix}.switch_mlp.{proj}_proj.weight"] for proj in ("gate", "up", "down")]
        raw_prefix = f"model.language_model.layers.{i}.mlp.experts"
        raw[raw_prefix + ".gate_up_proj"] = mx.concatenate([gate, up], axis=1)
        raw[raw_prefix + ".down_proj"] = down
    source = root / "source"
    source.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(source / "model-00001-of-00001.safetensors"), raw)
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in raw}}),
        encoding="utf-8",
    )
    (source / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return source


def _read_pack_dtypes(pack: Path) -> dict[str, str]:
    dtypes: dict[str, str] = {}
    for path in sorted(pack.glob("*.safetensors")):
        header, _ = lane.read_safetensors_header(path)
        for key, info in header.items():
            if key != "__metadata__":
                dtypes[key] = str(info["dtype"])
    return dtypes


def test_convert_body_fp16_casts_bf16_a_log_to_f16_with_zero_bf16_remaining(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MTPLX_FORGE_CPU_BODY", "1")
    source = _tiny_qwen4_source(tmp_path / "src_fp16", a_log_dtype=mx.bfloat16)
    pack = tmp_path / "pack_fp16"

    lane.convert_body(
        source,
        pack,
        recipe={"body_bits": 4, "body_group_size": 32, "body_mode": "affine", "body_dtype": "fp16"},
        body_bits=4,
        body_group=32,
        body_mode="affine",
        target_dtype="fp16",
    )

    dtypes = _read_pack_dtypes(pack)
    a_log_keys = [k for k in dtypes if k.endswith(".linear_attn.A_log")]
    assert len(a_log_keys) == 3
    assert all(dtypes[k] == "F16" for k in a_log_keys)
    assert [k for k, dt in dtypes.items() if dt == "BF16"] == []


def test_convert_body_bf16_keeps_a_log_dtype_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MTPLX_FORGE_CPU_BODY", "1")
    source = _tiny_qwen4_source(tmp_path / "src_bf16", a_log_dtype=mx.bfloat16)
    pack = tmp_path / "pack_bf16"

    lane.convert_body(
        source,
        pack,
        recipe={"body_bits": 4, "body_group_size": 32, "body_mode": "affine", "body_dtype": "bf16"},
        body_bits=4,
        body_group=32,
        body_mode="affine",
        target_dtype="bf16",
    )

    dtypes = _read_pack_dtypes(pack)
    a_log_keys = [k for k in dtypes if k.endswith(".linear_attn.A_log")]
    assert len(a_log_keys) == 3
    assert all(dtypes[k] == "BF16" for k in a_log_keys)
    assert [k for k, dt in dtypes.items() if dt == "F16"] == []
