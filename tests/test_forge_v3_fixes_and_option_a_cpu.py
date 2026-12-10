# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for Forge V3 P0-1..P0-5, P1-A, P1-C, and Option A auto-fetch."""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from mtplx import cli, model_updates, nax_detect
from mtplx.commands import forge, forge_fp16, forge_qwen4_audit, forge_qwen4_exp, public


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_safetensors_numpy(
    path: Path,
    tensors: dict[str, tuple[str, np.ndarray]],
    metadata: dict[str, str] | None = None,
) -> None:
    header: dict[str, Any] = {"__metadata__": metadata} if metadata else {}
    offset = 0
    chunks: list[bytes] = []
    for name, (dtype, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        chunks.append(raw)
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((-len(encoded)) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(chunks))


def _bf16_u16(values: list[float] | np.ndarray) -> np.ndarray:
    return (np.asarray(values, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


# ---------------------------------------------------------------------------
# P0-1: Fanless Mac and missing thermalforge safety in Forge and Tune
# ---------------------------------------------------------------------------


def test_p0_1_forge_max_demotes_cleanly_on_fanless_mac(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        forge,
        "_detect_fanless_for_forge",
        lambda: (True, "fanless Mac detected (0 cooling fans)"),
    )

    class ForbiddenMaxSession:
        def __init__(self, **_kwargs: Any) -> None:
            pytest.fail("MaxSession must not start on a fanless Mac")

    import mtplx.thermal as thermal

    monkeypatch.setattr(thermal, "MaxSession", ForbiddenMaxSession)

    assert forge._start_max_session_if_requested(True) is None
    err = capsys.readouterr().err
    assert "fanless" in err.lower()
    assert "default cooling" in err.lower()

    # _run_verify also demotes --max / --require-max-fans on fanless Macs.
    captured: dict[str, list[str]] = {}

    class FinishedProcess:
        returncode = 1

        def poll(self) -> int:
            return 1

    def fake_popen(command: list[str], **_kwargs: Any) -> FinishedProcess:
        captured["command"] = command
        return FinishedProcess()

    monkeypatch.setattr(forge.subprocess, "Popen", fake_popen)
    with pytest.raises(forge.ForgeError, match="mtplx tune failed"):
        forge._run_verify(tmp_path / "model", tmp_path / "run", max_fans=True)
    assert "--max" not in captured["command"]
    assert "--require-max-fans" not in captured["command"]


def test_p0_1_forge_max_demotes_when_controller_absent_and_fails_on_ramp_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import mtplx.thermal as thermal

    monkeypatch.setattr(forge, "_detect_fanless_for_forge", lambda: (False, None))

    class MissingControllerSession:
        def __init__(self, *, log: Any) -> None:
            self.log = log
            self.thermal = {
                "verified": {
                    "ok": False,
                    "message": "no fan controller installed",
                    "set_result": {"ok": False, "detection": {"available": False}},
                }
            }

        def start(self) -> bool:
            return False

    monkeypatch.setattr(thermal, "MaxSession", MissingControllerSession)
    assert forge._start_max_session_if_requested(True) is None
    assert "continuing with default cooling" in capsys.readouterr().err

    # Explicit strict override still fails closed when controller is absent.
    with pytest.raises(forge.ForgeError, match="refusing Forge model load"):
        forge._start_max_session_if_requested(True, require_max_fans=True)

    # Installed controller that failed to ramp still fails closed.
    class RampFailedSession:
        def __init__(self, *, log: Any) -> None:
            self.log = log
            self.thermal = {"verified": {"message": "actual RPM never ramped"}}

        def start(self) -> bool:
            return False

    monkeypatch.setattr(thermal, "MaxSession", RampFailedSession)
    with pytest.raises(forge.ForgeError, match="actual RPM never ramped"):
        forge._start_max_session_if_requested(True)


def test_p0_1_tune_max_demotes_cleanly_on_fanless_mac(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model_dir = tmp_path / "Youssofal--Qwen3.5-9B-MTPLX-Optimized-Speed"
    _write_json(
        model_dir / "mtplx_runtime.json",
        {
            "arch_id": "qwen3-next-mtp",
            "mtplx_version": "1.0.0",
            "public_model_id": "mtplx-qwen35-9b-optimized-speed",
            "hub": {"repo_id": "Youssofal/Qwen3.5-9B-MTPLX-Optimized-Speed"},
        },
    )
    monkeypatch.setattr(
        public,
        "_detect_fanless_chassis",
        lambda: (True, "fanless Mac detected (0 cooling fans)"),
    )

    class ForbiddenMaxSession:
        def __init__(self, **_kwargs: Any) -> None:
            pytest.fail("cmd_tune_public must not invoke MaxSession on a fanless Mac")

    monkeypatch.setattr("mtplx.thermal.MaxSession", ForbiddenMaxSession)
    monkeypatch.setattr(
        public,
        "_run_tune_candidates",
        lambda *_a, **_k: [
            {"candidate": "ar", "mode": "AR", "depth": None, "tok_s": 10.0, "quality_passed": True},
            {"candidate": "1", "mode": "D1", "depth": 1, "tok_s": 14.0, "quality_passed": True, "acceptance_by_depth": [0.85]},
        ],
    )
    monkeypatch.setattr(public, "_apple_hardware_context", lambda: {"chip": "Apple M3"})
    monkeypatch.setattr(public, "_software_context", lambda: {"mtplx_version": "3.0.0"})
    monkeypatch.setattr(public, "_mlx_backend_context", lambda: {"stock_mlx_likely": True})
    monkeypatch.setenv("MTPLX_TUNE_STATE", str(tmp_path / "tune-state.json"))

    args = cli.build_parser().parse_args(
        [
            "tune",
            "--model",
            str(model_dir),
            "--max",
            "--require-max-fans",
            "--json",
            "--no-save",
            "--output-dir",
            str(tmp_path / "out"),
            "--run-id",
            "fanless",
            "--depths",
            "1",
            "--yes",
        ]
    )
    args._cli_flags = {"model", "max", "require-max-fans"}
    assert public.cmd_tune_public(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["thermal"]["fanless_demoted"] is True


# ---------------------------------------------------------------------------
# P0-2: M1/M2 FP16 Qwen4 Forge coherence (trunk + ngram + vision + MTP)
# ---------------------------------------------------------------------------


def test_p0_2_qwen4_fp16_layout_resolution_and_vision_cast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(forge, "_host_chip_brand", lambda: "Apple M2 Max")
    assert forge_qwen4_exp.resolve_body_dtype({"body_dtype": "auto"}) == "fp16"
    monkeypatch.setattr(forge, "_host_chip_brand", lambda: "Apple M5 Max")
    assert forge_qwen4_exp.resolve_body_dtype({"body_dtype": "auto"}) == "bf16"
    assert forge_qwen4_exp.resolve_body_dtype({"body_dtype": "fp16"}) == "fp16"

    hdr_f16 = forge_qwen4_exp.ngram_sidecar_layout(16, 160, bits=4, group=32, float_dtype="F16")
    assert hdr_f16["ngram.weight"]["dtype"] == "U32"
    assert hdr_f16["ngram.scales"]["dtype"] == "F16"
    assert hdr_f16["ngram.biases"]["dtype"] == "F16"

    raw_f16 = forge_qwen4_exp.ngram_sidecar_layout(16, 160, bits=0, group=32, float_dtype="F16")
    assert raw_f16["ngram.weight"]["dtype"] == "F16"

    # Config float-type patch converts bfloat16 -> float16 across sections.
    cfg: dict[str, Any] = {
        "model_type": "qwen4_moe",
        "torch_dtype": "bfloat16",
        "text_config": {"dtype": "bfloat16"},
        "vision_config": {"torch_dtype": "bfloat16"},
    }
    forge_qwen4_exp._patch_config_fp16(cfg)
    assert cfg["torch_dtype"] == "float16"
    assert cfg["text_config"]["dtype"] == "float16"
    assert cfg["vision_config"]["torch_dtype"] == "float16"

    # Vision tower safetensors cast converts BF16 -> F16 cleanly on pure CPU.
    pack = tmp_path / "qwen4_fp16_pack"
    pack.mkdir()
    _write_json(pack / "config.json", {"model_type": "qwen4_moe", "vision_config": {"torch_dtype": "bfloat16"}})
    _write_safetensors_numpy(
        pack / "model-vision.safetensors",
        {
            "vision_tower.patch_embed.proj.weight": ("BF16", _bf16_u16([0.5, -1.25, 2.0, 0.25]).reshape(2, 2)),
            "vision_tower.norm.weight": ("BF16", _bf16_u16([1.0, 1.5])),
        },
    )
    assert forge._cast_vision_tower_fp16_if_present(pack) is True
    _, header = forge_fp16.read_header(pack / "model-vision.safetensors")
    assert header["vision_tower.patch_embed.proj.weight"]["dtype"] == "F16"
    assert header["vision_tower.norm.weight"]["dtype"] == "F16"
    assert json.loads((pack / "config.json").read_text())["vision_config"]["torch_dtype"] == "float16"
    # Second call is a clean no-op.
    assert forge._cast_vision_tower_fp16_if_present(pack) is False


def test_p0_2_qwen4_run_lane_forwards_fp16_to_all_three_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(forge, "_host_chip_brand", lambda: "Apple M1 Max")
    src = tmp_path / "src_qwen4"
    dst = tmp_path / "dst_qwen4"
    src.mkdir()
    _write_json(
        src / "config.json",
        {
            "model_type": "qwen4_moe",
            "torch_dtype": "bfloat16",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "num_hidden_layers": 48,
                "ple_layer_ids": [2],
                "dtype": "bfloat16",
            },
        },
    )
    seen: dict[str, Any] = {}

    def fake_ngram(source: Path, destination: Path, **kw: Any) -> dict[str, Any]:
        seen["ngram_dtype"] = kw["target_dtype"]
        return {"rows": 10, "dim": 160, "bits": 4, "group_size": 32, "bytes": 1024}

    def fake_body(source: Path, destination: Path, **kw: Any) -> dict[str, Any]:
        seen["body_dtype"] = kw["target_dtype"]
        destination.mkdir(parents=True, exist_ok=True)
        _write_json(
            destination / "config.json",
            {
                "model_type": "qwen4_moe",
                "torch_dtype": "bfloat16",
                "text_config": {"dtype": "bfloat16"},
            },
        )
        return {"shards": 1, "bytes": 1024, "parameters": 100}

    def fake_mtp(source: Path, destination: Path, **kw: Any) -> dict[str, Any]:
        seen["mtp_dtype"] = kw["target_dtype"]
        return {"written": True, "bytes": 512, "modules": {}, "dtype": kw["target_dtype"]}

    monkeypatch.setattr(forge_qwen4_exp, "write_ngram_sidecar", fake_ngram)
    monkeypatch.setattr(forge_qwen4_exp, "convert_body", fake_body)
    monkeypatch.setattr(forge_qwen4_exp, "write_mtp_sidecar", fake_mtp)

    report = forge_qwen4_exp.run_lane(
        src,
        dst,
        recipe={"body_bits": 4, "body_group_size": 64, "body_dtype": "auto"},
    )
    assert seen == {"ngram_dtype": "fp16", "body_dtype": "fp16", "mtp_dtype": "fp16"}
    assert report["body_dtype"] == "fp16"
    written_cfg = json.loads((dst / "config.json").read_text())
    assert written_cfg["torch_dtype"] == "float16"
    assert written_cfg["text_config"]["dtype"] == "float16"
    assert written_cfg["mtplx_recipe"]["body_dtype"] == "fp16"


# ---------------------------------------------------------------------------
# P0-3: Forged Qwen3.8-27B / Qwen3.x Native V3 Engine turbo profile stamp & tune
# ---------------------------------------------------------------------------


def test_p0_3_forged_qwen38_27b_and_qwen3x_stamp_turbo_and_tune_with_turbo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pack_27b = tmp_path / "Qwen3.8-27B-Custom-MTPLX"
    _write_json(
        pack_27b / "config.json",
        {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 5120,
                "intermediate_size": 17408,
                "num_hidden_layers": 64,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "linear_num_value_heads": 48,
                "mtp_num_hidden_layers": 1,
            },
        },
    )
    assert forge._recommended_profile_stamp(pack_27b, best_depth=3, recipe={}) == "turbo"
    assert forge._recommended_profile_stamp(pack_27b, best_depth=0, recipe={}) == "stable"
    assert (
        forge._recommended_profile_stamp(
            pack_27b, best_depth=3, recipe={"recommended_profile": "sustained"}
        )
        == "sustained"
    )

    rows = forge._annotate_verify_rows(
        [
            {"depth": 0, "tok_s": 25.0, "acceptance_by_position": []},
            {"depth": 3, "tok_s": 55.0, "acceptance_by_position": [0.9, 0.8, 0.7]},
        ]
    )
    stamped = forge._stamp_runtime_metadata(
        pack_27b,
        branded_name="Qwen3.8-27B-Custom-MTPLX",
        source_repo="Qwen/Qwen3.8-27B",
        source_sha="deadbeef",
        source_format=forge.SOURCE_BF16_NATIVE,
        recipe={"body_bits": 4, "body_group_size": 64},
        forge_inputs={"lane": "test"},
        rows=rows,
        mtp_contract={},
        existing=None,
    )
    assert stamped["recommended_profile"] == "turbo"
    _write_json(pack_27b / "mtplx_runtime.json", stamped)
    assert public.resolved_default_profile_name_for_ref(pack_27b) == "turbo"

    # Re-stamping a stale "sustained" pack upgrades it to "turbo" when depth > 0.
    restamped = forge._stamp_runtime_metadata(
        pack_27b,
        branded_name="Qwen3.8-27B-Custom-MTPLX",
        source_repo="Qwen/Qwen3.8-27B",
        source_sha="deadbeef",
        source_format=forge.SOURCE_MLX_AFFINE_WITH_MTP,
        recipe={},
        forge_inputs={"lane": "verify-stamp"},
        rows=rows,
        mtp_contract={},
        existing={"recommended_profile": "sustained"},
    )
    assert restamped["recommended_profile"] == "turbo"

    # _run_verify passes --profile turbo to mtplx tune for forged 27B.
    captured_cmd: dict[str, list[str]] = {}

    class FinishedProcess:
        returncode = 1

        def poll(self) -> int:
            return 1

    monkeypatch.setattr(
        forge.subprocess,
        "Popen",
        lambda cmd, **_kw: (captured_cmd.setdefault("cmd", cmd), FinishedProcess())[1],
    )
    with pytest.raises(forge.ForgeError, match="mtplx tune failed"):
        forge._run_verify(pack_27b, tmp_path / "run", max_fans=False)
    cmd = captured_cmd["cmd"]
    assert "--profile" in cmd
    assert cmd[cmd.index("--profile") + 1] == "turbo"

    # _depth_sweep_native60 activates turbo env (MTPLX_COMPILED_VERIFY=1) for forged 27B.
    observed_env: dict[str, str | None] = {}
    from types import ModuleType
    import os
    import sys

    fake_runner = ModuleType("mtplx.benchmarks.runners.mtp_depth_sweep")

    def fake_sweep(*_a: Any, **_k: Any) -> dict[str, Any]:
        observed_env["MTPLX_COMPILED_VERIFY"] = os.environ.get("MTPLX_COMPILED_VERIFY")
        observed_env["MTPLX_NAX_VERIFY"] = os.environ.get("MTPLX_NAX_VERIFY")
        return {"depths": []}

    fake_runner.run_mtp_depth_sweep = fake_sweep
    monkeypatch.setitem(sys.modules, "mtplx.benchmarks.runners.mtp_depth_sweep", fake_runner)
    monkeypatch.setattr("mtplx.server.openai.apply_memory_caps_preflight", lambda **_k: {"ok": True})
    public._depth_sweep_native60(
        model=str(pack_27b),
        prompt_suite="unused",
        depths="3",
        max_tokens=16,
        limit=1,
        seed=0,
    )
    assert observed_env["MTPLX_COMPILED_VERIFY"] == "1"
    assert observed_env["MTPLX_NAX_VERIFY"] == "1"


# ---------------------------------------------------------------------------
# P0-4: Skip 64-variant eager mtp-chain-probe on fixed-wiring Qwen4 & Inkling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config_payload,expect_empty",
    [
        ({"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}}, False),
        ({"model_type": "qwen4_exp", "text_config": {"model_type": "qwen4_exp_text"}}, False),
        ({"model_type": "inkling2_loop", "text_config": {"model_type": "inkling2_loop_text"}}, True),
    ],
)
def test_p0_4_calibrate_mtp_contract_skips_64_variant_probe_on_fixed_families(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_payload: dict[str, Any],
    expect_empty: bool,
) -> None:
    model_dir = tmp_path / "model"
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_json(model_dir / "config.json", config_payload)

    monkeypatch.setattr(
        forge.subprocess,
        "run",
        lambda *_a, **_k: pytest.fail("mtp-chain-probe must be skipped on fixed-wiring family"),
    )
    monkeypatch.setattr(
        forge,
        "_start_max_session_if_requested",
        lambda *_a, **_k: pytest.fail("MaxSession must not run when chain probe is skipped"),
    )

    contract = forge._calibrate_mtp_contract(
        model_dir,
        run_dir,
        recipe={},
        existing=None,
        max_fans=True,
    )
    if expect_empty:
        assert contract == {}
    else:
        assert isinstance(contract, dict) and contract
    progress = json.loads((run_dir / "calibrate.json").read_text())
    assert progress["label"] == "fixed_family_contract"
    assert progress["finished"] is True


# ---------------------------------------------------------------------------
# P0-5: Qwen4 Quality recipe identity and Q8 audit check
# ---------------------------------------------------------------------------


def test_p0_5_qwen4_quality_recipe_audit_and_identity(tmp_path: Path) -> None:
    from test_forge_qwen4_exp_lane import _audit_fixture

    source, pack = _audit_fixture(tmp_path)
    # Re-tag fixture as qwen4_moe (Qwen4-35B-A3B).
    _write_json(
        source / "config.json",
        {"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text", "hidden_size": 64}},
    )
    qwen4_quality = forge_qwen4_exp.named_recipe(forge_qwen4_exp.QWEN4_QUALITY_RECIPE)
    audit = forge_qwen4_audit.audit_pack(source, pack, qwen4_quality)
    assert audit["passed"] is True

    # Confirm Q8 precision enforcement runs for qwen4-optimized-quality too (not just Flash-Next!).
    tensors, _ = forge_qwen4_audit.inventory(pack)
    embed_info = tensors["language_model.model.embed_tokens.weight"]
    shard_path = pack / embed_info["file"]
    bad_bytes = shard_path.read_bytes().replace(b'"U32"', b'"F32"', 1)
    shard_path.write_bytes(bad_bytes)
    with pytest.raises(forge_qwen4_exp.Qwen4ForgeError, match="precision|shape"):
        forge_qwen4_audit.audit_pack(source, pack, qwen4_quality)

    # Confirm quality_metadata stamps Qwen4-35B-A3B identity, NEVER Flash-Next 125B.
    meta = forge_qwen4_audit.quality_metadata(
        {"repo": "Qwen/Qwen4-35B-A3B", "revision": "rev123", "revision_kind": "hub-commit"},
        audit,
        recipe_name=forge_qwen4_exp.QWEN4_QUALITY_RECIPE,
        branded_name="Qwen4-35B-A3B-MTPLX-Optimized-Quality",
        config={"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}},
        source_repo="Qwen/Qwen4-35B-A3B",
    )
    assert meta["name"] == "Qwen4-35B-A3B-MTPLX-Optimized-Quality"
    assert meta["served_id"] == "mtplx-qwen4-35b-a3b-optimized-quality"
    assert meta["recipe"]["name"] == forge_qwen4_exp.QWEN4_QUALITY_RECIPE
    assert meta["credits"]["base_model"] == "Qwen/Qwen4-35B-A3B"
    assert "Flash-Next" not in json.dumps(meta)
    assert "128 GB" not in meta["ram_guidance"]

    # Flash-Next QUALITY_RECIPE retains its Flash-Next 125B metadata unchanged.
    fn_meta = forge_qwen4_audit.quality_metadata(
        {"revision": "rev456", "revision_kind": "hub-commit"},
        audit,
    )
    assert fn_meta["served_id"] == forge_qwen4_exp.QUALITY_SERVED_ID
    assert "128 GB" in fn_meta["ram_guidance"]


# ---------------------------------------------------------------------------
# P1-A: Family-serve verification checks native_engine_active & decline counters
# ---------------------------------------------------------------------------


def test_p1_a_family_serve_native_health_gate_and_verify_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Healthy native Metal V3 passes (benign optional-drafter absence allowed).
    ok = forge._validate_family_serve_native_health(
        health={
            "native_engine_active": True,
            "qwen4_install_reports": {"lane_plan": {"declines": {}}},
        },
        spec_samples=[
            {
                "native_round_pct": 100.0,
                "prefill_native_pct": 100.0,
                "draft_native_pct": 100.0,
                "verify_native_pct": 100.0,
                "verify_total_rounds": 12,
                "decline_counters": {"block_draft_no_drafter": 1},
            }
        ],
    )
    assert ok["native_engine_active"] is True
    assert ok["unexpected_decline_counters"] == {}
    assert ok["native_round_pct"] == 100.0

    # 2. Inactive native engine fails loudly.
    with pytest.raises(forge.ForgeError, match="native_engine_active=False"):
        forge._validate_family_serve_native_health(
            health={"native_engine_active": False, "native_engine_reason": "module_missing"},
            spec_samples=[{"native_round_pct": 0.0, "verify_total_rounds": 8}],
        )

    # 3. Unexpected MoE kernel decline fails loudly (e.g. 5-bit / g128 pack).
    with pytest.raises(forge.ForgeError, match="moe_grouped_verify"):
        forge._validate_family_serve_native_health(
            health={
                "native_engine_active": True,
                "qwen4_install_reports": {
                    "lane_plan": {
                        "declines": {
                            "moe_grouped_verify": {"bits is 5, built for 4 or 8": 48}
                        }
                    }
                },
            },
            spec_samples=[{"native_round_pct": 100.0, "verify_total_rounds": 8}],
        )

    # 4. Degraded native_round_pct fails loudly.
    with pytest.raises(forge.ForgeError, match="native_round_pct=50.0%"):
        forge._validate_family_serve_native_health(
            health={"native_engine_active": True},
            spec_samples=[{"native_round_pct": 50.0, "verify_total_rounds": 10}],
        )

    # 5. End-to-end mocked _run_verify_family_serve verifies --no-drafter, /health check, and failure outcome.
    model_dir = tmp_path / "Qwen4-35B-A3B-MTPLX"
    run_dir = tmp_path / "run"
    model_dir.mkdir()
    run_dir.mkdir()
    _write_json(model_dir / "config.json", {"model_type": "qwen4_moe"})

    spawned_cmds: list[list[str]] = []

    class DummyProc:
        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            return None

        def wait(self, timeout: float = 0) -> int:
            return 0

    monkeypatch.setattr(
        forge.subprocess,
        "Popen",
        lambda cmd, **_kw: (spawned_cmds.append(list(cmd)), DummyProc())[1],
    )

    class FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self.status = 200
            self._body = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> FakeResp:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    import urllib.request

    def fake_urlopen_broken(req: Any, timeout: float = 0) -> FakeResp:
        url = req if isinstance(req, str) else req.full_url
        if url.endswith("/health"):
            return FakeResp({"status": "ok", "native_engine_active": False, "native_engine_reason": "disabled"})
        body = json.loads(req.data.decode("utf-8"))
        is_ar = body.get("generation_mode") == "ar"
        return FakeResp(
            {
                "mtplx_stats": {
                    "decode_tok_s": 30.0 if is_ar else 60.0,
                    "generated_tokens": 128,
                    "speculative_depth": 0 if is_ar else 3,
                    "acceptance_by_position": [] if is_ar else [0.9, 0.8, 0.7],
                    "native_round_pct": 0.0,
                    "verify_total_rounds": 10,
                }
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen_broken)
    with pytest.raises(forge.ForgeError, match="native_engine_active=False"):
        forge._run_verify_family_serve(model_dir, run_dir, max_fans=False, max_tokens=128, reps=1)
    assert "--no-drafter" in spawned_cmds[0]
    outcome = json.loads((run_dir / "build_outcome.json").read_text())
    assert outcome["verdict"] == "native_engine_fallback"


# ---------------------------------------------------------------------------
# P1-C: Inkling 2 Mini upstream probe reports pre-quantized NVFP4 cleanly
# ---------------------------------------------------------------------------


def test_p1_c_forge_probe_reports_inkling2_prequantized_nvfp4(tmp_path: Path) -> None:
    upstream = tmp_path / "Inkling-2-Mini"
    upstream.mkdir()
    _write_json(
        upstream / "config.json",
        {
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "text_config": {"model_type": "inkling2_loop_text"},
            "mtp_config": {"block_size": 4, "target_layer_ids": [0, 1, 2, 3], "markov_rank": 16},
        },
    )
    (upstream / "model.safetensors").write_bytes(b"placeholder")

    payload = forge.probe_source(str(upstream))
    assert payload["verdict"] == "unsupported_source"
    assert payload["forgeable"] is False
    assert payload["supported"] is False
    assert payload["diagnostic"] == "inkling_prequantized_nvfp4_upstream"
    assert "NVFP4" in payload["message"]
    assert "BF16" in payload["message"]

    # Already-branded MTPLX Inkling pack with mtplx_runtime.json still probes as already_mtplx.
    branded = tmp_path / "Inkling-2-Mini-MTPLX-Bare-Speed"
    branded.mkdir()
    _write_json(branded / "config.json", {"model_type": "inkling2_loop"})
    _write_json(branded / "mtplx_runtime.json", {"arch_id": "inkling2-loop", "mtplx_version": "3.0.0"})
    branded_probe = forge.probe_source(str(branded))
    assert branded_probe["verdict"] == "already_mtplx"
    assert branded_probe["forgeable"] is True


# ---------------------------------------------------------------------------
# P1-B (Option A): Seamless existing-pack + S-Mode + forged-pack drafter fetch
# ---------------------------------------------------------------------------


def _make_local_pack(root: Path, name: str, config: dict[str, Any]) -> Path:
    pack = root / name
    pack.mkdir(parents=True, exist_ok=True)
    _write_json(pack / "config.json", config)
    return pack


def test_option_a_start_existing_qwen4_and_inkling_default_m5_48gb_and_hw_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    qwen4_forged = _make_local_pack(
        tmp_path,
        "Qwen4-35B-A3B-MyForge-MTPLX",
        {"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}},
    )
    inkling_existing = _make_local_pack(
        tmp_path,
        "Youssofal--Inkling-2-Mini-MTPLX-Bare-Speed",
        {"model_type": "inkling2_loop", "text_config": {"model_type": "inkling2_loop_text"}},
    )

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("MTPLX_OFFLINE", raising=False)
    monkeypatch.delenv("MTPLX_AUTO_FETCH_DRAFTER", raising=False)

    install_calls: list[str] = []

    def fake_install(target: str, **_kw: Any) -> dict[str, Any]:
        install_calls.append(target)
        return {"drafter_repo_id": "pinned/drafter", "destination": str(Path(target) / "block_drafter"), "size_bytes": 100}

    import mtplx.hf_loader as hf_loader

    monkeypatch.setattr(hf_loader, "_query_repo_snapshot", lambda *_a, **_k: ("sha", {}))
    monkeypatch.setattr(model_updates, "install_optional_drafter", fake_install)
    monkeypatch.setattr(
        model_updates,
        "optional_drafter_status",
        lambda pack, **_kw: {
            "available": True,
            "installed": False,
            "default_in_lossless": True,
            "family": "inkling2_loop" if "Inkling" in str(pack) else "qwen4_moe",
            "repo_id": "incoai/Inkling-2-Mini-DFlash2" if "Inkling" in str(pack) else "RadixArk/Qwen4-35B-A3B-Dflash2",
        },
    )

    # 1. Eligible Apple Silicon fetches for BOTH existing forged Qwen4-35B (>=36 GiB) and Inkling 2 Mini (>=32 GiB)!
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "64G")

    for pack in (qwen4_forged, inkling_existing):
        monkeypatch.setattr(public, "_resolve_runtime_model_path", lambda _m, p=pack, **_k: (str(p), None))
        args = cli.build_parser().parse_args(["start", "--model", str(pack)])
        rt, res = public._invoke_quickstart_resolve_model(str(pack), args=args, cache_dir=None, download=False)
        assert rt == str(pack)
        assert res["downloaded"] is False
        assert res["optional_drafter"]["installed"] is True

    assert install_calls == [str(qwen4_forged), str(inkling_existing)]

    # 2. 32 GB Mac skips Lossless auto-fetch for Qwen4-35B (below 36 GB floor),
    #    while Inkling 2 Mini (32 GB floor) fetches on M1-M4 and skips at 24 GB.
    install_calls.clear()
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "32G")
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    monkeypatch.setattr(public, "_resolve_runtime_model_path", lambda _m, **_k: (str(qwen4_forged), None))
    args_q4 = cli.build_parser().parse_args(["start", "--model", str(qwen4_forged)])
    rt, res = public._invoke_quickstart_resolve_model(str(qwen4_forged), args=args_q4, cache_dir=None, download=False)
    assert rt == str(qwen4_forged)
    assert "optional_drafter" not in res
    assert install_calls == []

    monkeypatch.setattr(public, "_resolve_runtime_model_path", lambda _m, **_k: (str(inkling_existing), None))
    args_ink = cli.build_parser().parse_args(["start", "--model", str(inkling_existing)])
    rt, res = public._invoke_quickstart_resolve_model(str(inkling_existing), args=args_ink, cache_dir=None, download=False)
    assert rt == str(inkling_existing)
    assert res["optional_drafter"]["installed"] is True
    assert install_calls == [str(inkling_existing)]

    install_calls.clear()
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "24G")
    rt, res = public._invoke_quickstart_resolve_model(str(inkling_existing), args=args_ink, cache_dir=None, download=False)
    assert rt == str(inkling_existing)
    assert "optional_drafter" not in res
    assert install_calls == []

    # 3. M1-M4 (nax_available=False) at 36 GB fetches Lossless auto-fetch for Qwen4-35B.
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "36G")
    monkeypatch.setattr(public, "_resolve_runtime_model_path", lambda _m, **_k: (str(qwen4_forged), None))
    rt, res = public._invoke_quickstart_resolve_model(str(qwen4_forged), args=args_q4, cache_dir=None, download=False)
    assert rt == str(qwen4_forged)
    assert res["optional_drafter"]["installed"] is True
    assert install_calls == [str(qwen4_forged)]


def test_option_a_start_existing_27b_smode_and_offline_fail_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pack_27b = _make_local_pack(
        tmp_path,
        "Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed",
        {"model_type": "qwen3_8", "text_config": {"model_type": "qwen3_8_text", "num_hidden_layers": 64}},
    )
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("MTPLX_OFFLINE", raising=False)
    monkeypatch.delenv("MTPLX_AUTO_FETCH_DRAFTER", raising=False)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "64G")
    monkeypatch.setattr(public, "_resolve_runtime_model_path", lambda _m, **_k: (str(pack_27b), None))
    monkeypatch.setattr(
        model_updates,
        "optional_drafter_status",
        lambda *_a, **_k: {
            "available": True,
            "installed": False,
            "default_in_lossless": False,
            "family": "qwen3_8",
            "repo_id": "incoai/Qwen3.8-27B-DFlash2",
        },
    )

    import mtplx.hf_loader as hf_loader

    monkeypatch.setattr(hf_loader, "_query_repo_snapshot", lambda *_a, **_k: ("sha", {}))
    install_calls: list[str] = []
    monkeypatch.setattr(
        model_updates,
        "install_optional_drafter",
        lambda target, **_k: (install_calls.append(target), {"drafter_repo_id": "incoai/Qwen3.8-27B-DFlash2"})[1],
    )

    parser = cli.build_parser()

    # 1. Default Lossless on 27B does NOT auto-fetch.
    args_ll = parser.parse_args(cli._normalize_s_mode_argv(["start", "--model", str(pack_27b)]))
    rt, res = public._invoke_quickstart_resolve_model(str(pack_27b), args=args_ll, cache_dir=None, download=False)
    assert rt == str(pack_27b)
    assert install_calls == []

    # 2. Explicit --s-mode fetches 27B drafter seamlessly!
    args_smode = parser.parse_args(cli._normalize_s_mode_argv(["start", "--s-mode", "--model", str(pack_27b)]))
    rt, res = public._invoke_quickstart_resolve_model(str(pack_27b), args=args_smode, cache_dir=None, download=False)
    assert rt == str(pack_27b)
    assert res["optional_drafter"]["installed"] is True
    assert len(install_calls) == 1

    # 3. Explicit --shit-mode alias also fetches 27B drafter!
    args_shit = parser.parse_args(cli._normalize_s_mode_argv(["start", "--shit-mode", "--model", str(pack_27b)]))
    rt, res = public._invoke_quickstart_resolve_model(str(pack_27b), args=args_shit, cache_dir=None, download=False)
    assert res["optional_drafter"]["installed"] is True
    assert len(install_calls) == 2

    # 4. Explicit --speculation block-drafter fetches even without --s-mode!
    args_bd = parser.parse_args(["start", "--speculation", "block-drafter", "--model", str(pack_27b)])
    rt, res = public._invoke_quickstart_resolve_model(str(pack_27b), args=args_bd, cache_dir=None, download=False)
    assert res["optional_drafter"]["installed"] is True
    assert len(install_calls) == 3

    # 5. Skipped when --speculation mtp, --no-drafter, or --offline is passed!
    for argv in (
        ["start", "--s-mode", "--speculation", "mtp", "--model", str(pack_27b)],
        ["start", "--s-mode", "--no-drafter", "--model", str(pack_27b)],
        ["start", "--s-mode", "--offline", "--model", str(pack_27b)],
    ):
        parsed = parser.parse_args(cli._normalize_s_mode_argv(argv))
        rt, res = public._invoke_quickstart_resolve_model(str(pack_27b), args=parsed, cache_dir=None, download=False)
        assert rt == str(pack_27b)
        assert "optional_drafter" not in res
    assert len(install_calls) == 3

    # 6. Unreachable hub skips immediately without entering the 8-retry download ladder!
    monkeypatch.setattr(hf_loader, "_query_repo_snapshot", lambda *_a, **_k: (None, None))
    install_should_not_run: list[str] = []
    monkeypatch.setattr(
        model_updates,
        "install_optional_drafter",
        lambda target, **_k: install_should_not_run.append(target),
    )
    rt, res = public._invoke_quickstart_resolve_model(str(pack_27b), args=args_smode, cache_dir=None, download=False)
    assert rt == str(pack_27b)
    assert install_should_not_run == []
    assert "optional_drafter" not in res
    direct_res = public._maybe_auto_fetch_optional_drafter(
        pack_27b, include_smode_only=True, emit_stderr_note=False
    )
    assert direct_res is not None
    assert direct_res["attempted"] is False
    assert direct_res["skipped_reason"] == "hub_unreachable"
    assert install_should_not_run == []

    # 7. Mid-transfer failure fails open to native MTP without crashing!
    monkeypatch.setattr(hf_loader, "_query_repo_snapshot", lambda *_a, **_k: ("sha", {}))
    monkeypatch.setattr(
        model_updates,
        "install_optional_drafter",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("offline: DNS failed")),
    )
    rt, res = public._invoke_quickstart_resolve_model(str(pack_27b), args=args_smode, cache_dir=None, download=False)
    assert rt == str(pack_27b)
    assert res["optional_drafter"]["attempted"] is True
    assert res["optional_drafter"]["installed"] is False
    assert res["optional_drafter"]["fallback"] == "mtp"


def test_option_a_forge_qwen4_auto_fetch_respects_flags_and_offline_fail_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    forged = _make_local_pack(
        tmp_path,
        "Qwen4-35B-A3B-MTPLX",
        {"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}},
    )
    non_qwen4 = _make_local_pack(
        tmp_path,
        "Qwen3.5-9B-MTPLX",
        {"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text"}},
    )

    calls: list[dict[str, Any]] = []

    def fake_auto_fetch(pack_dir: Any, **kw: Any) -> dict[str, Any]:
        calls.append({"pack_dir": str(pack_dir), **kw})
        return {"attempted": True, "installed": True, "drafter_repo_id": "RadixArk/Qwen4-35B-A3B-Dflash2"}

    monkeypatch.setattr(public, "_maybe_auto_fetch_optional_drafter", fake_auto_fetch)

    # Non-Qwen4 forged pack does not trigger Qwen4 drafter fetch.
    assert forge._maybe_auto_fetch_forged_drafter(non_qwen4) is None
    assert calls == []

    # --no-drafter and --offline skip cleanly.
    assert forge._maybe_auto_fetch_forged_drafter(forged, no_drafter=True) is None
    assert forge._maybe_auto_fetch_forged_drafter(forged, offline=True) is None
    assert calls == []

    # Default Qwen4-35B build triggers auto-fetch cleanly.
    res = forge._maybe_auto_fetch_forged_drafter(forged)
    assert res is not None and res["installed"] is True
    assert len(calls) == 1 and calls[0]["pack_dir"] == str(forged)

    # CLI forge build parser exposes --no-drafter and --offline cleanly.
    parsed = cli.build_parser().parse_args(
        [
            "forge",
            "build",
            "--repo",
            "Qwen/Qwen4-35B-A3B",
            "--out",
            str(tmp_path / "out"),
            "--run-id",
            "r1",
            "--recipe",
            "{}",
            "--branded-name",
            "Qwen4-35B-A3B-MTPLX",
            "--no-drafter",
            "--offline",
        ]
    )
    assert parsed.no_drafter is True
    assert parsed.offline is True

    # Offline exception never crashes forge completion.
    monkeypatch.setattr(
        public,
        "_maybe_auto_fetch_optional_drafter",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("hub timeout")),
    )
    fail_open = forge._maybe_auto_fetch_forged_drafter(forged)
    assert fail_open is not None
    assert fail_open["installed"] is False
    assert fail_open["fallback"] == "mtp"


def test_option_a_serve_local_pack_forwards_smode_and_flags_and_skips_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pack_27b = _make_local_pack(
        tmp_path,
        "Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed",
        {"model_type": "qwen3_8", "text_config": {"model_type": "qwen3_8_text", "num_hidden_layers": 64}},
    )
    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(public, "_port_is_busy", lambda *_a, **_k: False)
    monkeypatch.setattr(public, "_resolve_runtime_model_path", lambda _m, **_k: (str(pack_27b), None))
    monkeypatch.setattr(
        public,
        "_maybe_auto_fetch_optional_drafter",
        lambda pack, **kw: captured.append({"pack": str(pack), **kw}) or None,
    )
    # Stop cleanly right after auto-fetch at _model_gate.
    monkeypatch.setattr(
        public,
        "_model_gate",
        lambda *_a, **_k: ({"compatibility": {"can_run": False, "exit_code": 7}}, 7),
    )

    parser = cli.build_parser()

    # Dry-run must NOT call auto-fetch.
    args_dry = parser.parse_args(cli._normalize_s_mode_argv(["serve", "--model", str(pack_27b), "--s-mode", "--dry-run"]))
    assert public.cmd_serve_public(args_dry) == 7
    assert captured == []

    # Live serve --s-mode forwards include_smode_only=True.
    args_smode = parser.parse_args(cli._normalize_s_mode_argv(["serve", "--model", str(pack_27b), "--s-mode"]))
    assert public.cmd_serve_public(args_smode) == 7
    assert len(captured) == 1
    assert captured[0]["pack"] == str(pack_27b)
    assert captured[0]["include_smode_only"] is True
    assert captured[0]["offline"] is False
    assert captured[0]["no_drafter"] is False

    # Live serve --offline --no-drafter forwards both flags.
    args_off = parser.parse_args(["serve", "--model", str(pack_27b), "--offline", "--no-drafter"])
    assert public.cmd_serve_public(args_off) == 7
    assert len(captured) == 2
    assert captured[1]["include_smode_only"] is False
    assert captured[1]["offline"] is True
    assert captured[1]["no_drafter"] is True

