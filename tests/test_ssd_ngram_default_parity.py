"""CPU-only parity tests for the SSD n-gram default flip, banner truth, and S-Mode kv-quant off."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mtplx import cli, profiles
from mtplx.backends import family_settings as fs
from mtplx.commands import public as pub
from mtplx.engine.contracts import ComputeMode
from mtplx.server import openai as srv

_NATIVE_VERSION = (
    Path(__file__).resolve().parents[1] / "native" / "VERSION"
).read_text(encoding="utf-8").strip()


def _make_dummy_pack(root: Path, *, model_type: str = "qwen4_moe", ngram_bytes: int = 0) -> Path:
    pack = root / "dummy-pack"
    pack.mkdir(parents=True, exist_ok=True)
    (pack / "config.json").write_text(
        json.dumps({"model_type": model_type, "hidden_size": 64}),
        encoding="utf-8",
    )
    (pack / "model.safetensors").write_bytes(b"\x08\x00\x00\x00\x00\x00\x00\x00{}")
    if ngram_bytes > 0:
        (pack / "ngram-table.safetensors").write_bytes(b"\x00" * ngram_bytes)
    return pack


def test_ngram_table_default_is_ssd_across_python_surfaces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for var in ("MTPLX_PLE_GPU", "MTPLX_SPECULATION_MODE", "MTPLX_ATTENTION_QUANT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("mtplx.memory_plan.detect_total_ram_bytes", lambda: 128 * 1024**3)

    assert profiles.DEFAULT_NGRAM_TABLE_MODE == "ssd"
    assert profiles.normalize_ngram_table_mode(None) == "ssd"
    assert profiles.normalize_ngram_table_mode("") == "ssd"
    assert profiles.normalize_ngram_table_mode("auto") == "auto"
    assert profiles.normalize_ngram_table_mode("ram") == "gpu"
    assert profiles.normalize_ngram_table_mode("gpu") == "gpu"
    assert profiles.normalize_ngram_table_mode("ssd") == "ssd"
    assert profiles.runtime_knob_env()["MTPLX_PLE_GPU"] == "0"
    assert pub._normalize_ngram_table_public(None) == "ssd"

    parser = cli.build_parser()
    assert parser.parse_args(["serve", "--dry-run"]).ngram_table == "ssd"
    assert parser.parse_args(["start", "--dry-run"]).ngram_table == "ssd"
    assert srv.parse_args(["--model", "fake"]).ngram_table == "ssd"

    pack = _make_dummy_pack(tmp_path)

    # Default `mtplx serve` omits `--ngram-table` and sets MTPLX_PLE_GPU=0.
    assert cli.main(["serve", "--model", str(pack), "--dry-run", "--json"]) == 0
    serve_default = json.loads(capsys.readouterr().out)
    assert serve_default["ngram_table"] == "ssd"
    assert "--ngram-table" not in serve_default["argv"]
    assert serve_default["env"]["MTPLX_PLE_GPU"] == "0"
    assert serve_default["smode_runtime"]["ngram_table_active"] == "ssd"

    # Non-default `auto` and `ram` -> `gpu` emit `--ngram-table`.
    for raw, norm, env_val in (("auto", "auto", "auto"), ("gpu", "gpu", "1"), ("ram", "gpu", "1")):
        assert (
            cli.main(
                ["serve", "--model", str(pack), "--ngram-table", raw, "--dry-run", "--json"]
            )
            == 0
        )
        p = json.loads(capsys.readouterr().out)
        assert p["ngram_table"] == norm
        idx = p["argv"].index("--ngram-table")
        assert p["argv"][idx + 1] == norm
        assert p["env"]["MTPLX_PLE_GPU"] == env_val

    # Default `mtplx start pi` omits `--ngram-table`; non-default `auto` emits it.
    assert cli.main(["start", "pi", "--model", str(pack), "--yes", "--dry-run", "--json"]) == 0
    start_default = json.loads(capsys.readouterr().out)
    assert start_default["ngram_table"] == "ssd"
    assert "--ngram-table" not in start_default["pi"]["server_command"]

    assert (
        cli.main(
            [
                "start",
                "pi",
                "--model",
                str(pack),
                "--ngram-table",
                "auto",
                "--yes",
                "--dry-run",
                "--json",
            ]
        )
        == 0
    )
    start_auto = json.loads(capsys.readouterr().out)
    assert start_auto["ngram_table"] == "auto"
    assert "--ngram-table auto" in start_auto["pi"]["server_command"]

    # A typed `--ngram-table ssd` reaches the server command, where it beats an
    # exported MTPLX_PLE_GPU; left out, the export would win.
    assert (
        cli.main(
            [
                "start",
                "pi",
                "--model",
                str(pack),
                "--ngram-table",
                "ssd",
                "--yes",
                "--dry-run",
                "--json",
            ]
        )
        == 0
    )
    start_ssd = json.loads(capsys.readouterr().out)
    assert "--ngram-table ssd" in start_ssd["pi"]["server_command"]


def test_ngram_table_operator_env_and_explicit_ssd_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pack = _make_dummy_pack(tmp_path)
    monkeypatch.setenv("MTPLX_PLE_GPU", "1")
    monkeypatch.setattr(srv, "_served_model_type_is_qwen3_5_moe", lambda _a: False)
    monkeypatch.setattr(srv, "_served_model_type_is_qwen4_exp", lambda _a: False)
    monkeypatch.setattr(srv, "_served_family_env_stamp", lambda _a: {})

    # No CLI flag: inherited MTPLX_PLE_GPU=1 is preserved.
    assert cli.main(["serve", "--model", str(pack), "--dry-run", "--json"]) == 0
    p_inherit = json.loads(capsys.readouterr().out)
    assert "--ngram-table" not in p_inherit["argv"]
    assert "MTPLX_PLE_GPU" not in p_inherit["env"]

    ov_inherit = srv._server_runtime_env_overrides(srv.parse_args(["--model", str(pack)]), {})
    assert "MTPLX_PLE_GPU" not in ov_inherit

    # Explicit `--ngram-table ssd` overrides inherited MTPLX_PLE_GPU=1 back to 0.
    assert (
        cli.main(["serve", "--model", str(pack), "--ngram-table", "ssd", "--dry-run", "--json"])
        == 0
    )
    p_explicit = json.loads(capsys.readouterr().out)
    assert "--ngram-table" in p_explicit["argv"]
    assert p_explicit["env"]["MTPLX_PLE_GPU"] == "0"

    ov_explicit = srv._server_runtime_env_overrides(
        srv.parse_args(["--model", str(pack), "--ngram-table", "ssd"]), {}
    )
    assert ov_explicit["MTPLX_PLE_GPU"] == "0"

    # Explicit `--ngram-table auto` stamps MTPLX_PLE_GPU=auto.
    ov_auto = srv._server_runtime_env_overrides(
        srv.parse_args(["--model", str(pack), "--ngram-table", "auto"]), {}
    )
    assert ov_auto["MTPLX_PLE_GPU"] == "auto"

    # With nothing exported on <192 GiB Macs, the default beats the Qwen 4 family stamp's own "auto".
    monkeypatch.delenv("MTPLX_PLE_GPU")
    monkeypatch.setattr("mtplx.memory_plan.detect_total_ram_bytes", lambda: 128 * 1024**3)
    family_auto = fs.fast_lane_env_stamp("qwen4_moe")["MTPLX_PLE_GPU"]
    assert family_auto == "auto"
    monkeypatch.setattr(srv, "_served_family_env_stamp", lambda _a: {"MTPLX_PLE_GPU": family_auto})
    ov_default = srv._server_runtime_env_overrides(srv.parse_args(["--model", str(pack)]), {})
    assert ov_default["MTPLX_PLE_GPU"] == "0"

    # A namespace built without the flag states nothing about the table.
    monkeypatch.setattr(srv, "_served_family_env_stamp", lambda _a: {})
    bare = SimpleNamespace(generation_mode="mtp", verify_strategy="capture_commit")
    assert "MTPLX_PLE_GPU" not in srv._server_runtime_env_overrides(bare, {})


def test_gpu_resident_ngram_table_suppresses_stale_ssd_banner_and_reports_gpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MTPLX_PLE_GPU", raising=False)
    # Disk file includes a 512-byte safetensors header above tensor payload bytes.
    payload_bytes = 4096
    header_bytes = 512
    pack = _make_dummy_pack(tmp_path, ngram_bytes=payload_bytes + header_bytes)

    # The shape ``post_weight_load`` leaves: a pinned layer carries ``_gpu_ple_table``
    # and no sidecar; a streamed layer carries a sidecar on its ``ngram_embedding``.
    gpu_tbl = SimpleNamespace(table_bytes=payload_bytes, weight=object())
    ple_emb_gpu = SimpleNamespace(
        _gpu_ple_table=gpu_tbl, ngram_embedding=SimpleNamespace(_sidecar=None)
    )
    layer_gpu = SimpleNamespace(ple=SimpleNamespace(ple_embedding=ple_emb_gpu))
    model_gpu = SimpleNamespace(layers=[layer_gpu])

    assert srv._gpu_ple_resident_bytes(model_gpu) == payload_bytes
    assert srv._has_streamed_ple_sidecar(model_gpu) is False
    # Zero streamed bytes -> no "n-gram table 0.0G streamed from SSD" line.
    assert srv._compute_ngram_table_streamed_bytes(model_gpu, pack, payload_bytes) == 0

    # Partial streaming (one GPU layer + one SSD layer) still reports remaining bytes.
    ple_emb_ssd = SimpleNamespace(ngram_embedding=SimpleNamespace(_sidecar=object()))
    layer_ssd = SimpleNamespace(ple=SimpleNamespace(ple_embedding=ple_emb_ssd))
    model_mixed = SimpleNamespace(layers=[layer_gpu, layer_ssd])
    assert srv._has_streamed_ple_sidecar(model_mixed) is True
    assert srv._compute_ngram_table_streamed_bytes(model_mixed, pack, payload_bytes) == header_bytes

    # Full SSD streaming reports full file size.
    model_ssd = SimpleNamespace(layers=[layer_ssd])
    assert srv._has_streamed_ple_sidecar(model_ssd) is True
    assert srv._compute_ngram_table_streamed_bytes(model_ssd, pack, 0) == payload_bytes + header_bytes

    # The fakes name the attributes the real model sets; a rename there fails here.
    model_src = (Path(srv.__file__).resolve().parents[1] / "models" / "qwen4_exp.py").read_text(
        encoding="utf-8"
    )
    assert "ple_emb._gpu_ple_table" in model_src
    assert "ngram_embedding._sidecar" in model_src

    # Live telemetry reports resolved "gpu" even when `--ngram-table auto` was requested.
    monkeypatch.setattr(
        srv,
        "_native_engine_status_fields",
        lambda: {"native_engine_active": True, "native_engine_version": _NATIVE_VERSION, "native_engine_api": 2},
    )
    monkeypatch.setattr(srv, "_native_engine_health", lambda *_a, **_k: {"serves": [], "sites": {}})
    st_gpu = SimpleNamespace(
        compute_mode=ComputeMode.SMODE_STANDARD,
        execution_profile_digest="d1",
        args=SimpleNamespace(model=str(pack), ngram_table="auto", generation_mode="mtp", load_mtp=True),
        runtime=SimpleNamespace(model=model_gpu, model_path=str(pack), config={"model_type": "qwen4_moe"}),
        v3_scheduler=None,
    )
    assert srv._runtime_receipt_health_fields(st_gpu)["smode_runtime"]["ngram_table_active"] == "gpu"

    st_ssd = SimpleNamespace(
        compute_mode=ComputeMode.LOSSLESS,
        execution_profile_digest="d2",
        args=SimpleNamespace(model=str(pack), ngram_table="auto", generation_mode="mtp", load_mtp=True),
        runtime=SimpleNamespace(model=model_ssd, model_path=str(pack), config={"model_type": "qwen4_moe"}),
        v3_scheduler=None,
    )
    assert srv._runtime_receipt_health_fields(st_ssd)["smode_runtime"]["ngram_table_active"] == "ssd"

    # Non-PLE models (e.g. Qwen 3.6) continue reporting "off", never "ssd".
    st_qwen36 = SimpleNamespace(
        compute_mode=ComputeMode.LOSSLESS,
        execution_profile_digest="d3",
        args=SimpleNamespace(model="qwen36", ngram_table="ssd", generation_mode="mtp", load_mtp=True),
        runtime=SimpleNamespace(model=None, model_path="qwen36", config={"model_type": "qwen3_5_moe"}),
        v3_scheduler=None,
    )
    assert srv._runtime_receipt_health_fields(st_qwen36)["smode_runtime"]["ngram_table_active"] == "off"


def test_smode_kv_quant_off_disables_qsa_kv_int8_without_breaking_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for var in ("MTPLX_SMODE_KV_QUANT", "MTPLX_QSA_KV_INT8", "MTPLX_PAGED_KV_QUANT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    pack = _make_dummy_pack(tmp_path)

    # Default `--s-mode` without `--kv-quant` leaves QSA INT8 KV enabled (auto).
    assert cli.main(["serve", "--model", str(pack), "--s-mode", "--dry-run", "--json"]) == 0
    p_default = json.loads(capsys.readouterr().out)
    assert "MTPLX_SMODE_KV_QUANT" not in p_default["env"]
    assert "MTPLX_QSA_KV_INT8" not in p_default["env"]
    st_default = fs.smode_env_stamp(
        "qwen4_moe",
        compute_mode="smode_std",
        capabilities=(fs.TENSOR_UNIT_GPU,),
        env={},
    )
    assert st_default["MTPLX_QSA_KV_INT8"] == "auto"

    # Explicit `--s-mode --kv-quant off` disables QSA INT8 KV cleanly.
    assert (
        cli.main(
            ["serve", "--model", str(pack), "--s-mode", "--kv-quant", "off", "--dry-run", "--json"]
        )
        == 0
    )
    p_off = json.loads(capsys.readouterr().out)
    assert p_off["env"]["MTPLX_SMODE_KV_QUANT"] == "off"
    assert p_off["env"]["MTPLX_QSA_KV_INT8"] == "0"
    # The family's own gate reads that env as off, and the default env as on.
    nax = (fs.TENSOR_UNIT_GPU,)
    assert not fs.smode_qsa_kv_int8_enabled("qwen4_moe", capabilities=nax, env=p_off["env"])
    assert fs.smode_qsa_kv_int8_enabled("qwen4_moe", capabilities=nax, env=p_default["env"])

    # An exported pin loses to the typed flag.
    monkeypatch.setenv("MTPLX_QSA_KV_INT8", "1")
    assert (
        cli.main(
            ["serve", "--model", str(pack), "--s-mode", "--kv-quant", "off", "--dry-run", "--json"]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["env"]["MTPLX_QSA_KV_INT8"] == "0"
    monkeypatch.delenv("MTPLX_QSA_KV_INT8")

    # Lossless ignores it: `--kv-quant off` there is the plain default.
    assert cli.main(["serve", "--model", str(pack), "--kv-quant", "off", "--dry-run", "--json"]) == 0
    p_lossless = json.loads(capsys.readouterr().out)
    assert "MTPLX_SMODE_KV_QUANT" not in p_lossless["env"]
    assert "MTPLX_QSA_KV_INT8" not in p_lossless["env"]

    # `start pi --s-mode --kv-quant off` forwards explicit `--paged-kv-quantization off`.
    assert (
        cli.main(
            [
                "start",
                "pi",
                "--model",
                str(pack),
                "--s-mode",
                "--kv-quant",
                "off",
                "--yes",
                "--dry-run",
                "--json",
            ]
        )
        == 0
    )
    p_start_off = json.loads(capsys.readouterr().out)
    assert "--paged-kv-quantization off" in p_start_off["pi"]["server_command"]


def test_ngram_table_high_ram_studio_ultra_auto_promotes_to_auto(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """P1-1: >=192 GiB Studio/Ultra promotes unforced default ngram-table to MTPLX_PLE_GPU=auto,
    while <192 GiB stays SSD (0), explicit `--ngram-table ssd` forces 0 even on 512 GiB,
    and `--memory-budget 128G` clamps 512 GiB back to SSD (0)."""
    for var in ("MTPLX_PLE_GPU", "MTPLX_MEMORY_BUDGET"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(srv, "_served_model_type_is_qwen3_5_moe", lambda _a: False)
    monkeypatch.setattr(srv, "_served_model_type_is_qwen4_exp", lambda _a: False)
    monkeypatch.setattr(srv, "_served_family_env_stamp", lambda _a: {"MTPLX_PLE_GPU": "auto"})
    pack = _make_dummy_pack(tmp_path)

    # 128 GiB laptop stays on SSD (0).
    monkeypatch.setattr("mtplx.memory_plan.detect_total_ram_bytes", lambda: 128 * 1024**3)
    ov_128 = srv._server_runtime_env_overrides(srv.parse_args(["--model", str(pack)]), {})
    assert ov_128["MTPLX_PLE_GPU"] == "0"
    assert cli.main(["serve", "--model", str(pack), "--dry-run", "--json"]) == 0
    p_128 = json.loads(capsys.readouterr().out)
    assert p_128["env"]["MTPLX_PLE_GPU"] == "0"
    assert p_128["smode_runtime"]["ngram_table_active"] == "ssd"

    # 192 GiB and 512 GiB Studio/Ultra auto-promote unforced default to "auto".
    for ram_gib in (192, 512):
        monkeypatch.setattr(
            "mtplx.memory_plan.detect_total_ram_bytes", lambda g=ram_gib: g * 1024**3
        )
        ov_hi = srv._server_runtime_env_overrides(srv.parse_args(["--model", str(pack)]), {})
        assert ov_hi["MTPLX_PLE_GPU"] == "auto"
        assert cli.main(["serve", "--model", str(pack), "--dry-run", "--json"]) == 0
        p_hi = json.loads(capsys.readouterr().out)
        assert p_hi["env"]["MTPLX_PLE_GPU"] == "auto"
        assert p_hi["smode_runtime"]["ngram_table_active"] == "auto"

    # Explicit `--ngram-table ssd` forces SSD (0) even on 512 GiB.
    ov_ssd_512 = srv._server_runtime_env_overrides(
        srv.parse_args(["--model", str(pack), "--ngram-table", "ssd"]), {}
    )
    assert ov_ssd_512["MTPLX_PLE_GPU"] == "0"
    assert (
        cli.main(["serve", "--model", str(pack), "--ngram-table", "ssd", "--dry-run", "--json"])
        == 0
    )
    p_ssd_512 = json.loads(capsys.readouterr().out)
    assert p_ssd_512["env"]["MTPLX_PLE_GPU"] == "0"
    assert p_ssd_512["smode_runtime"]["ngram_table_active"] == "ssd"

    # Explicit `--memory-budget 128G` clamps 512 GiB below 192 GiB -> SSD (0).
    assert (
        cli.main(
            ["serve", "--model", str(pack), "--memory-budget", "128G", "--dry-run", "--json"]
        )
        == 0
    )
    p_budget = json.loads(capsys.readouterr().out)
    assert p_budget["env"]["MTPLX_PLE_GPU"] == "0"
    assert p_budget["smode_runtime"]["ngram_table_active"] == "ssd"
