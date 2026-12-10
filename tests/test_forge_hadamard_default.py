"""CPU-only tests for Forge Hadamard rotation default (qwen4_exp 4-bit only, P0-7)."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.utils import load_model, quantize_model

from mtplx.cli import build_parser, main
from mtplx.commands import forge, forge_fp16, forge_hadamard, forge_mixed_convert
from mtplx.commands import forge_qwen4_exp as lane
from mtplx.models.qwen4_exp import (
    Lut4SwitchLinear,
    Model,
    ModelArgs,
    _FusedGateUpSwitchGLU,
    _lut4_dequant_f32,
)
from mtplx.quant_hadamard import HadamardRotatedQuantizedLinear
from tests.test_forge_qwen4_exp_roundtrip import _quality_source


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


# ------------------------------------------------------------------ lut4_lm math


@pytest.mark.parametrize("group_size", [32, 64])
def test_hadamard_quantize_lut4_lm_contract_and_accuracy(group_size: int) -> None:
    rng = np.random.default_rng(17 + group_size)
    # Outlier-heavy tensor to verify Hadamard rotation handles outliers cleanly.
    w_np = rng.normal(0.0, 0.05, size=(4, 64, 128)).astype(np.float32)
    w_np[:, :, 0] *= 15.0
    w_np[2, 3, :] = 0.0  # all-zero row guard
    w_mx = mx.array(w_np, dtype=mx.bfloat16)

    signs = forge_hadamard.make_lut4_signs(128, seed="unit-test-layer0")
    out = forge_hadamard.hadamard_quantize_lut4_lm(
        w_mx, group_size=group_size, signs=signs, scale_dtype=mx.float16, expert_chunk=2
    )
    out_single = forge_hadamard.hadamard_quantize_lut4_lm(
        w_mx, group_size=group_size, signs=signs, scale_dtype=mx.float16, expert_chunk=32
    )

    assert set(out.keys()) == {"lut4_weight", "scales", "hadamard_in_signs"}
    assert "weight" not in out and "biases" not in out
    assert out["lut4_weight"].dtype == mx.uint32
    assert tuple(out["lut4_weight"].shape) == (4, 64, 128 // 8)
    assert out["scales"].dtype == mx.float16
    assert tuple(out["scales"].shape) == (4, 64, 128 // group_size)
    assert out["hadamard_in_signs"].dtype == mx.int8
    assert tuple(out["hadamard_in_signs"].shape) == (128,)

    # Chunked vs unchunked encoding must be bit-identical.
    assert bool(mx.all(out["lut4_weight"] == out_single["lut4_weight"]))
    assert bool(mx.all(out["scales"].view(mx.uint16) == out_single["scales"].view(mx.uint16)))

    scales_np = np.asarray(out["scales"], dtype=np.float16)
    assert np.all(np.isfinite(scales_np))
    assert np.all(scales_np >= 0.0)
    # No -0.0 bit pattern (0x8000) in float16 scales.
    assert not np.any(scales_np.view(np.uint16) == 0x8000)
    assert np.all(scales_np[2, 3] == 0.0)

    signs_np = np.asarray(out["hadamard_in_signs"], dtype=np.int8)
    assert bool(np.all((signs_np == -1) | (signs_np == 1)))

    # Bit-exact compatibility with runtime _lut4_dequant_f32 and lower MSE than plain affine on outliers.
    deq = _lut4_dequant_f32(
        out["lut4_weight"],
        out["scales"],
        group_size,
        signs=out["hadamard_in_signs"],
        hadamard_block=32,
        unrotate=True,
    )
    w_ref = w_mx.astype(mx.float32)
    lut4_mse = float(mx.mean((deq - w_ref) ** 2))
    q_aff, s_aff, b_aff = mx.quantize(w_mx, group_size=group_size, bits=4)
    aff_deq = mx.dequantize(q_aff, s_aff, b_aff, group_size=group_size, bits=4).astype(mx.float32)
    aff_mse = float(mx.mean((aff_deq - w_ref) ** 2))
    assert lut4_mse < aff_mse


# ------------------------------------------------------ qwen4_exp lane roundtrip


def test_qwen4_exp_named_recipes_default_hadamard_4bit_and_affine_8bit() -> None:
    for name in (
        lane.SPEED_RECIPE,
        lane.QWEN4_BARE_SPEED_RECIPE,
        lane.QWEN4_SPEED_RECIPE,
        lane.QWEN4_SPEED_GDN16_RECIPE,
        lane.QWEN4_SPEED_GDN8_RECIPE,
    ):
        rec = lane.named_recipe(name)
        assert rec["body_bits"] == 4
        assert rec["body_group_size"] == 32
        assert rec["body_mode"] == "hadamard"
        assert lane.resolve_body_mode(rec) == "hadamard"

    for name in (lane.QUALITY_RECIPE, lane.QWEN4_QUALITY_RECIPE):
        rec = lane.named_recipe(name)
        assert rec["body_bits"] == 8
        assert rec["body_group_size"] == 64
        assert rec["body_mode"] == "affine"
        assert lane.resolve_body_mode(rec) == "affine"

    # Empty recipe on qwen4_exp defaults to 4-bit g32 hadamard; 8-bit defaults to affine.
    assert lane.resolve_body_mode({}) == "hadamard"
    assert lane.resolve_body_mode({"body_bits": 8}) == "affine"
    with pytest.raises(lane.Qwen4ForgeError, match="4-bit only"):
        lane.resolve_body_mode({"body_bits": 8, "body_mode": "hadamard"})
    with pytest.raises(lane.Qwen4ForgeError, match="group_size 32 or 64"):
        lane.resolve_body_mode({"body_bits": 4, "body_group_size": 128, "body_mode": "hadamard"})


@pytest.mark.parametrize("fused_env", ["1", "0"])
def test_qwen4_exp_hadamard_default_roundtrip_and_fp16_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fused_env: str
) -> None:
    monkeypatch.setenv("MTPLX_FUSED_GATE_UP", fused_env)
    monkeypatch.setenv("MTPLX_FUSED_GDN_INPROJ", "0")
    monkeypatch.setenv("MTPLX_FUSED_QSA_QKV", "0")

    source, _args = _quality_source(tmp_path, "hub")
    pack = tmp_path / f"pack-fused-{fused_env}"
    monkeypatch.setattr(lane, "convert_body", partial(lane.convert_body, shard_bytes=32_768))

    # Empty recipe defaults to 4-bit g32 Hadamard (lut4_lm) on qwen4_exp.
    report = lane.run_lane(source, pack, recipe={})
    assert report["body_mode"] == "hadamard"
    assert report["body"]["lut4_modules"] == 4 * 3  # 4 layers x (gate, up, down)

    cfg = json.loads((pack / "config.json").read_text(encoding="utf-8"))
    assert cfg["hadamard"]["enabled"] is True
    assert cfg["hadamard"]["mode"] == "lut4_lm"
    assert cfg["hadamard"]["block_size"] == 32
    assert cfg["hadamard"]["sign_mode"] == "pre"
    assert cfg["hadamard"]["shared_gate_up_signs"] is True
    assert cfg["hadamard"]["weight_key"] == "lut4_weight"
    assert cfg["mtplx_recipe"]["body_mode"] == "hadamard"
    assert cfg["mtplx_recipe"]["routed_mode"] == "lut4_lm"

    # Verify stored safetensors keys: lut4_weight + F16 scales + byte-identical gate/up signs, NO weight/biases.
    raw_tensors: dict[str, mx.array] = {}
    for shard in sorted(pack.glob("model*.safetensors")):
        raw_tensors.update(mx.load(str(shard)))
    for layer_idx in range(4):
        prefix = f"language_model.model.layers.{layer_idx}.mlp.switch_mlp"
        for proj in ("gate_proj", "up_proj", "down_proj"):
            mod = f"{prefix}.{proj}"
            assert f"{mod}.lut4_weight" in raw_tensors
            assert f"{mod}.scales" in raw_tensors
            assert f"{mod}.hadamard_in_signs" in raw_tensors
            assert f"{mod}.weight" not in raw_tensors
            assert f"{mod}.biases" not in raw_tensors
            assert raw_tensors[f"{mod}.lut4_weight"].dtype == mx.uint32
            assert raw_tensors[f"{mod}.scales"].dtype == mx.float16
            assert raw_tensors[f"{mod}.hadamard_in_signs"].dtype == mx.int8
            assert cfg["quantization"][mod]["mode"] == "lut4_lm"
        g_signs = np.asarray(raw_tensors[f"{prefix}.gate_proj.hadamard_in_signs"], dtype=np.int8)
        u_signs = np.asarray(raw_tensors[f"{prefix}.up_proj.hadamard_in_signs"], dtype=np.int8)
        assert g_signs.tobytes() == u_signs.tobytes()

    # Load through the real mlx_lm loader with strict=True and run a CPU forward pass.
    loaded, _loaded_cfg = load_model(
        pack, lazy=False, strict=True, get_model_classes=lambda config: (Model, ModelArgs)
    )
    assert loaded.attach_mtp(pack) is True
    sw0 = loaded.layers[0].mlp.switch_mlp
    if fused_env == "1":
        assert isinstance(sw0, _FusedGateUpSwitchGLU)
        assert sw0.mode == "lut4_lm"
        assert isinstance(sw0.down_proj, Lut4SwitchLinear)
    else:
        assert isinstance(sw0.gate_proj, Lut4SwitchLinear)
        assert isinstance(sw0.up_proj, Lut4SwitchLinear)
        assert isinstance(sw0.down_proj, Lut4SwitchLinear)

    table = loaded.layers[1].ple.ple_embedding.ngram_embedding
    table.attach_sidecar(pack / lane.NGRAM_FILE)
    logits = loaded(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=loaded.make_cache())
    mx.eval(logits)
    assert bool(mx.all(mx.isfinite(logits)))

    # Derive FP16 sibling and verify lut4_weight + hadamard_in_signs stay byte-identical and load strictly.
    if fused_env == "1":
        fp16_pack = tmp_path / "pack-fp16"
        forge_fp16.derive(pack, fp16_pack)
        fp16_tensors: dict[str, mx.array] = {}
        for shard in sorted(fp16_pack.glob("model*.safetensors")):
            fp16_tensors.update(mx.load(str(shard)))
        k_w = "language_model.model.layers.0.mlp.switch_mlp.gate_proj.lut4_weight"
        k_s = "language_model.model.layers.0.mlp.switch_mlp.gate_proj.hadamard_in_signs"
        assert np.asarray(fp16_tensors[k_w]).tobytes() == np.asarray(raw_tensors[k_w]).tobytes()
        assert np.asarray(fp16_tensors[k_s]).tobytes() == np.asarray(raw_tensors[k_s]).tobytes()
        loaded_fp16, _ = load_model(
            fp16_pack, lazy=False, strict=True, get_model_classes=lambda config: (Model, ModelArgs)
        )
        assert isinstance(loaded_fp16.layers[0].mlp.switch_mlp, _FusedGateUpSwitchGLU)


def test_qwen4_exp_hadamard_fused_and_unfused_logits_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MTPLX_FUSED_GDN_INPROJ", "0")
    monkeypatch.setenv("MTPLX_FUSED_QSA_QKV", "0")
    source, _ = _quality_source(tmp_path, "hub")
    pack = tmp_path / "pack-parity"
    lane.run_lane(source, pack, recipe={})

    ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    monkeypatch.setenv("MTPLX_FUSED_GATE_UP", "1")
    m_fused, _ = load_model(pack, lazy=False, strict=True, get_model_classes=lambda config: (Model, ModelArgs))
    m_fused.layers[1].ple.ple_embedding.ngram_embedding.attach_sidecar(pack / lane.NGRAM_FILE)
    logits_fused = m_fused(ids, cache=m_fused.make_cache())
    mx.eval(logits_fused)

    monkeypatch.setenv("MTPLX_FUSED_GATE_UP", "0")
    m_unfused, _ = load_model(pack, lazy=False, strict=True, get_model_classes=lambda config: (Model, ModelArgs))
    m_unfused.layers[1].ple.ple_embedding.ngram_embedding.attach_sidecar(pack / lane.NGRAM_FILE)
    logits_unfused = m_unfused(ids, cache=m_unfused.make_cache())
    mx.eval(logits_unfused)

    max_diff = float(mx.max(mx.abs(logits_fused.astype(mx.float32) - logits_unfused.astype(mx.float32))))
    assert max_diff < 1e-4, f"fused vs unfused lut4_lm logits diverged: max_diff={max_diff}"


def test_qwen4_exp_hadamard_supports_selective_dn8_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MTPLX_FUSED_GATE_UP", "1")
    source, _ = _quality_source(tmp_path, "hub")
    pack = tmp_path / "pack-dn8"
    recipe = {
        **lane.named_recipe(lane.QWEN4_BARE_SPEED_RECIPE),
        "module_overrides": [
            {"suffix": "switch_mlp.down_proj", "layers": [3], "bits": 8, "group_size": 64},
        ],
    }
    report = lane.run_lane(source, pack, recipe=recipe)
    assert report["body"]["lut4_modules"] == 4 * 3 - 1
    cfg = json.loads((pack / "config.json").read_text(encoding="utf-8"))
    assert cfg["quantization"]["language_model.model.layers.2.mlp.switch_mlp.down_proj"]["mode"] == "lut4_lm"
    assert cfg["quantization"]["language_model.model.layers.3.mlp.switch_mlp.down_proj"]["bits"] == 8
    assert cfg["quantization"]["language_model.model.layers.3.mlp.switch_mlp.down_proj"]["mode"] == "affine"
    loaded, _ = load_model(
        pack, lazy=False, strict=True, get_model_classes=lambda config: (Model, ModelArgs)
    )
    assert isinstance(loaded.layers[2].mlp.switch_mlp.down_proj, Lut4SwitchLinear)
    assert not isinstance(loaded.layers[3].mlp.switch_mlp.down_proj, Lut4SwitchLinear)


# ---------------------------------------------- CLI planner & --dry-run --json


def _fake_probe(*, source_format: str, backend: str, repo: str = "Qwen/Test") -> dict:
    return {
        "verdict": "forgeable",
        "forgeable": True,
        "supported": True,
        "already_mtplx": False,
        "source": repo,
        "hf_repo": repo,
        "source_format": source_format,
        "has_mtp_weights": True,
        "recommended_backend": backend,
        "architecture_id": "qwen4-next" if backend == "qwen4_exp" else "qwen3-next-mtp",
    }


def test_forge_build_help_documents_body_mode_and_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["forge", "build", "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "--body-mode" in help_text
    assert "--verify-existing" in help_text
    assert "--dry-run" in help_text
    assert "--json" in help_text
    assert "hadamard" in help_text
    assert "3.0.0" in help_text
    assert "\u2014" not in help_text


def test_forge_build_dry_run_json_matrix(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. qwen4_exp BF16 default -> hadamard lut4_lm 4b/g32
    monkeypatch.setattr(
        forge,
        "probe_source",
        lambda _: _fake_probe(source_format=forge.SOURCE_BF16_NATIVE, backend="qwen4_exp", repo="Qwen/Qwen4-35B-A3B"),
    )
    rc = main(["forge", "build", "--repo", "Qwen/Qwen4-35B-A3B", "--dry-run", "--json"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True
    assert plan["lane"] == "qwen4_exp"
    assert plan["body_mode"] == "hadamard"
    assert plan["body_mode_source"] == "default"
    assert plan["routed_quant_mode"] == "lut4_lm"
    assert plan["body_bits"] == 4
    assert plan["body_group_size"] == 32
    assert plan["native_metal_path"] is True


def test_forge_verify_existing_reuses_converted_dir_and_preserves_block_drafter_acceptance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    existing = tmp_path / "Qwen4-35B-Local-MTPLX"
    existing.mkdir(parents=True)
    (existing / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
    (existing / "model.safetensors").write_bytes(b"weights")
    out_dir = tmp_path / "runs"

    monkeypatch.setattr(
        forge,
        "probe_source",
        lambda _: _fake_probe(
            source_format=forge.SOURCE_BF16_NATIVE,
            backend="qwen4_exp",
            repo="Qwen/Qwen4-35B-A3B",
        ),
    )

    def _forbid(*_args, **_kwargs):
        raise AssertionError("conversion must not run when --verify-existing is passed")

    monkeypatch.setattr(forge, "_prepare_source", _forbid)
    monkeypatch.setattr(forge, "_unique_model_dir", _forbid)
    monkeypatch.setattr(forge, "_mirror_model_tree", _forbid)
    monkeypatch.setattr(forge, "_convert_with_mlx_lm", _forbid)
    monkeypatch.setattr(forge, "_calibrate_sidecar", _forbid)
    monkeypatch.setattr(forge, "_maybe_auto_fetch_forged_drafter", lambda *a, **kw: None)
    monkeypatch.setattr(forge, "_build_requires_all_depths", lambda _p: False)
    monkeypatch.setattr(forge, "_forge_verify_depths", lambda _p: [3])
    monkeypatch.setattr(
        forge,
        "_calibrate_mtp_contract",
        lambda *_a, **_kw: {"base_hidden_variant": "post_norm"},
    )

    verified_paths: list[Path] = []

    def _fake_verify(model_path: Path, run: Path, **_kw):
        verified_paths.append(model_path)
        rows = [
            {
                "depth": 0,
                "tok_s": 79.2,
                "multiplier_vs_ar": 1.0,
                "acceptance_by_position": [],
                "generation_mode": "ar",
            },
            {
                "depth": 3,
                "tok_s": 143.1,
                "multiplier_vs_ar": 143.1 / 79.2,
                "acceptance_by_position": [],
                "generation_mode": "block-drafter",
                "accepted_drafts": 997,
                "drafted_tokens": 1742,
                "acceptance_rate": round(997 / 1742, 4),
            },
        ]
        forge._write_verify(run, rows)
        return rows

    monkeypatch.setattr(forge, "_run_verify", _fake_verify)

    rc = main([
        "forge", "build",
        "--repo", "Qwen/Qwen4-35B-A3B",
        "--out", str(out_dir),
        "--run-id", "retry-verify-1",
        "--branded-name", "Qwen4-35B-Local-MTPLX",
        "--model-root", str(tmp_path),
        "--verify-existing", str(existing),
        "--no-drafter",
    ])
    assert rc == 0
    assert verified_paths == [existing.resolve()]
    # No sibling -1 directory created.
    assert not (tmp_path / "Qwen4-35B-Local-MTPLX-1").exists()
    runtime = json.loads((existing / "mtplx_runtime.json").read_text(encoding="utf-8"))
    evidence = runtime["speed_evidence"]
    assert evidence["generation_mode"] == "block-drafter"
    assert evidence["accepted_drafts"] == 997
    assert evidence["drafted_tokens"] == 1742
    assert abs(evidence["acceptance_rate"] - (997 / 1742)) < 1e-3

    # 2. qwen4_exp named preset qwen4-bare-speed -> hadamard 4b/g32
    rc = main(["forge", "build", "--repo", "Qwen/Qwen4-35B-A3B", "--recipe", "qwen4-bare-speed", "--dry-run", "--json"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["body_mode"] == "hadamard"
    assert plan["body_group_size"] == 32

    # 3. qwen4_exp explicit opt-out --body-mode affine
    rc = main(["forge", "build", "--repo", "Qwen/Qwen4-35B-A3B", "--body-mode", "affine", "--dry-run", "--json"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["body_mode"] == "affine"
    assert plan["body_mode_source"] == "explicit"

    # 4. qwen4_exp 8-bit -> affine default, and explicit hadamard refused
    rc = main(["forge", "build", "--repo", "Qwen/Qwen4-35B-A3B", "--recipe", '{"body_bits":8}', "--dry-run", "--json"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["body_mode"] == "affine"
    assert plan["body_bits"] == 8
    assert plan["body_group_size"] == 64

    rc = main(
        ["forge", "build", "--repo", "Qwen/Qwen4-35B-A3B", "--recipe", '{"body_bits":8}', "--body-mode", "hadamard", "--dry-run", "--json"]
    )
    assert rc == 2
    assert "4-bit only" in capsys.readouterr().err

    # 5. mlx_lm BF16 default -> affine (with 3.0.1 note)
    monkeypatch.setattr(
        forge,
        "probe_source",
        lambda _: _fake_probe(source_format=forge.SOURCE_BF16_NATIVE, backend="mlx_lm", repo="Qwen/Qwen3.8-27B"),
    )
    rc = main(["forge", "build", "--repo", "Qwen/Qwen3.8-27B", "--dry-run", "--json"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["body_mode"] == "affine"
    assert plan["body_mode_source"] == "default"
    assert plan["body_group_size"] == 64
    assert plan["native_metal_path"] is True
    assert "3.0.1" in plan["note"]

    # 6. mlx_lm explicit --body-mode hadamard & qwen4-* named presets are rejected BEFORE conversion
    rc = main(["forge", "build", "--repo", "Qwen/Qwen3.8-27B", "--body-mode", "hadamard", "--dry-run", "--json"])
    assert rc == 2
    assert "qwen4_exp" in capsys.readouterr().err

    rc = main(["forge", "build", "--repo", "Qwen/Qwen3.8-27B", "--recipe", "qwen4-optimized-speed", "--dry-run", "--json"])
    assert rc == 2
    assert "qwen4_exp" in capsys.readouterr().err

    # 7. Human-readable --dry-run (no --json) displays active body mode cleanly without em dashes
    rc = main(["forge", "build", "--repo", "Qwen/Qwen3.8-27B", "--dry-run"])
    assert rc == 0
    out_text = capsys.readouterr().out
    assert "Body mode:    affine" in out_text
    assert "\u2014" not in out_text

    # 8. Pre-quantized source -> affine default, explicit hadamard refused
    for pre_fmt in (
        forge.SOURCE_MLX_AFFINE,
        forge.SOURCE_COMPRESSED_TENSORS_AWQ,
        forge.SOURCE_COMPRESSED_TENSORS_NVFP4,
    ):
        monkeypatch.setattr(
            forge,
            "probe_source",
            lambda _, f=pre_fmt: _fake_probe(source_format=f, backend="mlx_lm", repo="owner/prequant"),
        )
        rc = main(["forge", "build", "--repo", "owner/prequant", "--dry-run", "--json"])
        assert rc == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan["body_mode"] == "affine"
        rc = main(["forge", "build", "--repo", "owner/prequant", "--body-mode", "hadamard", "--dry-run", "--json"])
        assert rc == 2
        capsys.readouterr()


def test_forge_mixed_convert_explicit_hadamard_hook_keeps_vocab_unrotated() -> None:
    class _TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 64)
            self.proj = nn.Linear(64, 64, bias=False)
            self.lm_head = nn.Linear(64, 32, bias=False)

        def __call__(self, x: mx.array) -> mx.array:
            return self.lm_head(self.proj(self.embed_tokens(x)))

    mx.random.seed(7)
    model = _TinyLM()
    x = mx.array([[1, 4, 7]], dtype=mx.int32)
    ref_out = model(x)
    mx.eval(ref_out)

    hook = forge_mixed_convert._hadamard_quantize_model_hook(
        quantize_model, body={"bits": 4, "group_size": 32, "mode": "hadamard"}
    )
    q_model, q_cfg = hook(model, {}, 32, 4, mode="affine", quant_predicate=None)
    assert isinstance(q_model.embed_tokens, nn.QuantizedEmbedding)
    assert isinstance(q_model.lm_head, nn.QuantizedLinear)
    assert isinstance(q_model.proj, HadamardRotatedQuantizedLinear)
    assert q_cfg["hadamard"]["enabled"] is True
    assert set(q_cfg["hadamard"]["modules"].keys()) == {"proj"}

    got_out = q_model(x)
    mx.eval(got_out)
    assert bool(mx.all(mx.isfinite(got_out)))
    max_diff = float(mx.max(mx.abs(got_out.astype(mx.float32) - ref_out.astype(mx.float32))))
    assert max_diff < 0.25


def test_forge_verify_existing_reuses_converted_dir_and_preserves_block_drafter_acceptance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    existing = tmp_path / "Qwen4-35B-Local-MTPLX"
    existing.mkdir(parents=True)
    (existing / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
    (existing / "model.safetensors").write_bytes(b"weights")
    out_dir = tmp_path / "runs"

    monkeypatch.setattr(
        forge,
        "probe_source",
        lambda _: _fake_probe(
            source_format=forge.SOURCE_BF16_NATIVE,
            backend="qwen4_exp",
            repo="Qwen/Qwen4-35B-A3B",
        ),
    )

    def _forbid(*_args, **_kwargs):
        raise AssertionError("conversion must not run when --verify-existing is passed")

    monkeypatch.setattr(forge, "_prepare_source", _forbid)
    monkeypatch.setattr(forge, "_unique_model_dir", _forbid)
    monkeypatch.setattr(forge, "_mirror_model_tree", _forbid)
    monkeypatch.setattr(forge, "_convert_with_mlx_lm", _forbid)
    monkeypatch.setattr(forge, "_calibrate_sidecar", _forbid)
    monkeypatch.setattr(forge, "_maybe_auto_fetch_forged_drafter", lambda *a, **kw: None)
    monkeypatch.setattr(forge, "_build_requires_all_depths", lambda _p: False)
    monkeypatch.setattr(forge, "_forge_verify_depths", lambda _p: [3])
    monkeypatch.setattr(
        forge,
        "_calibrate_mtp_contract",
        lambda *_a, **_kw: {"base_hidden_variant": "post_norm"},
    )

    verified_paths: list[Path] = []

    def _fake_verify(model_path: Path, run: Path, **_kw):
        verified_paths.append(model_path)
        rows = [
            {
                "depth": 0,
                "tok_s": 79.2,
                "multiplier_vs_ar": 1.0,
                "acceptance_by_position": [],
                "generation_mode": "ar",
            },
            {
                "depth": 3,
                "tok_s": 143.1,
                "multiplier_vs_ar": 143.1 / 79.2,
                "acceptance_by_position": [],
                "generation_mode": "block-drafter",
                "accepted_drafts": 997,
                "drafted_tokens": 1742,
                "acceptance_rate": round(997 / 1742, 4),
            },
        ]
        forge._write_verify(run, rows)
        return rows

    monkeypatch.setattr(forge, "_run_verify", _fake_verify)

    rc = main([
        "forge", "build",
        "--repo", "Qwen/Qwen4-35B-A3B",
        "--out", str(out_dir),
        "--run-id", "retry-verify-1",
        "--branded-name", "Qwen4-35B-Local-MTPLX",
        "--model-root", str(tmp_path),
        "--verify-existing", str(existing),
        "--no-drafter",
    ])
    assert rc == 0
    assert verified_paths == [existing.resolve()]
    assert not (tmp_path / "Qwen4-35B-Local-MTPLX-1").exists()
    runtime = json.loads((existing / "mtplx_runtime.json").read_text(encoding="utf-8"))
    evidence = runtime["speed_evidence"]
    assert evidence["generation_mode"] == "block-drafter"
    assert evidence["accepted_drafts"] == 997
    assert evidence["drafted_tokens"] == 1742
    assert abs(evidence["acceptance_rate"] - (997 / 1742)) < 1e-3
