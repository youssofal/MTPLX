# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""W3P-5 preflight, real-path dry-run, and harness contract tests (CPU-only, Law 4 clean)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import v3_overnight_qualify as oq  # noqa: E402
import v3_rival_sheet as rs  # noqa: E402


def _make_pack(root: Path, name: str, *, with_config: bool = True, with_mtp: bool = True) -> Path:
    pack = root / name
    pack.mkdir(parents=True, exist_ok=True)
    if with_config:
        (pack / "config.json").write_text('{"model_type": "qwen3_5"}\n', encoding="utf-8")
    if with_mtp:
        (pack / "mtp.safetensors").write_bytes(b"stub")
    return pack


def test_resolve_model_pack_path_and_prefix_fallback(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    # Exact match
    exact = _make_pack(models_dir, "MiMo-9B-6bit")
    assert oq.resolve_model_pack_path("MiMo-9B-6bit", models_dir) == exact

    # Fallback adds Youssofal-- prefix when unprefixed name is absent
    prefixed = _make_pack(models_dir, "Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed")
    assert (
        oq.resolve_model_pack_path("Qwen3.8-27B-MTPLX-Optimized-Speed", models_dir)
        == prefixed
    )

    # Fallback strips Youssofal-- prefix when prefixed name is absent
    unprefixed = _make_pack(models_dir, "Qwen3.5-4B-MTPLX-Optimized-Speed")
    assert (
        oq.resolve_model_pack_path("Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed", models_dir)
        == unprefixed
    )

    # Prefers readable config.json over a broken directory
    broken = models_dir / "Qwen3.8-Flash-Next-MTPLX-Optimized-Speed"
    broken.mkdir()
    (broken / "config.json").symlink_to(tmp_path / "unmounted-volume" / "config.json")
    healthy = _make_pack(models_dir, "Youssofal--Qwen3.8-Flash-Next-MTPLX-Optimized-Speed")
    assert (
        oq.resolve_model_pack_path("Qwen3.8-Flash-Next-MTPLX-Optimized-Speed", models_dir)
        == healthy
    )


def test_validate_model_pack_dir_detects_broken_symlinks(tmp_path: Path) -> None:
    good = _make_pack(tmp_path, "good-pack")
    audit_good = oq.validate_model_pack_dir(good)
    assert audit_good["ok"] is True
    assert audit_good["config_readable"] is True
    assert audit_good["has_mtp"] is True
    assert audit_good["broken_symlinks"] == []

    bad = _make_pack(tmp_path, "bad-pack")
    (bad / "weights.safetensors").symlink_to(tmp_path / "missing-target.safetensors")
    audit_bad = oq.validate_model_pack_dir(bad)
    assert audit_bad["ok"] is False
    assert audit_bad["broken_symlinks"] == ["weights.safetensors"]

    missing = oq.validate_model_pack_dir(tmp_path / "does-not-exist")
    assert missing["ok"] is False
    assert missing["exists"] is False


def test_build_arm_launch_command_hermetic_and_valid_cli_flags(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    pack = _make_pack(models_dir, "Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed")
    req_log = tmp_path / "boots" / "req.jsonl"
    ssd_dir = tmp_path / "boots" / "ssd"

    mtplx_arm = oq.ArmSpec(
        arm_id="v3_smode_extreme",
        arm_label="MTPLX v3 S-Mode Extreme",
        arm_role=rs.ROLE_CANDIDATE_SMODE_EXTREME,
        compute_mode="smode_extreme",
        is_external=False,
        worktree_path=str(tmp_path / "v3-wt"),
        venv_python=str(tmp_path / "v3-wt" / ".venv" / "bin" / "python"),
        git_sha="21d0c6a41",
        extra_serve_args=("--s-mode=extreme",),
    )
    cmd, env = oq._build_arm_launch_command(
        mtplx_arm,
        port=18391,
        model_pack="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
        models_dir=models_dir,
        request_log_path=req_log,
        ssd_cache_dir=ssd_dir,
        context_window=12288,
    )
    # mtplx.cli serve has NO --request-log-jsonl flag; uses MTPLX_REQUEST_LOG_JSONL env var.
    assert "--request-log-jsonl" not in cmd
    assert env["MTPLX_REQUEST_LOG_JSONL"] == str(req_log)
    # Hermetic Regression Gate #1 isolation
    assert env["PYTHONSAFEPATH"] == "1"
    assert env["PYTHONPATH"].startswith(str(tmp_path / "v3-wt"))
    assert "--no-auth" in cmd
    assert "--context-window" in cmd
    assert "12288" in cmd
    assert "--ssd-session-cache-dir" in cmd
    assert "--s-mode=extreme" in cmd
    assert str(pack) in cmd

    # Generic external arm template substitution (Law 4 clean)
    ext_arm = oq.ArmSpec(
        arm_id="ext_runner",
        arm_label="External Runner",
        arm_role=rs.ROLE_EXTERNAL_DEFAULT,
        is_external=True,
        cmd_template=(
            "/usr/local/bin/generic-runner",
            "serve",
            "--model",
            "{model_pack}",
            "--model-dir",
            "{model_path}",
            "--port",
            "{port}",
        ),
        health_path="/v1/models",
    )
    ext_cmd, _ext_env = oq._build_arm_launch_command(
        ext_arm,
        port=18391,
        model_pack="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
        models_dir=models_dir,
        request_log_path=req_log,
        ssd_cache_dir=ssd_dir,
        context_window=12288,
    )
    assert ext_cmd == [
        "/usr/local/bin/generic-runner",
        "serve",
        "--model",
        "Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
        "--model-dir",
        str(pack),
        "--port",
        "18391",
    ]


def test_extract_served_model_name_and_verify_phase_ms() -> None:
    assert oq._extract_served_model_name({"model": "served-a"}, "fallback") == "served-a"
    assert (
        oq._extract_served_model_name(
            {"object": "list", "data": [{"id": "ext-model-id"}]}, "fallback"
        )
        == "ext-model-id"
    )
    assert oq._extract_served_model_name({}, "fallback") == "fallback"

    # Real server round_phases_ms emits verify_forward + verify_eval (not "verify")
    assert oq._extract_verify_ms_per_round({"verify": 6.25}) == pytest.approx(6.25)
    assert (
        oq._extract_verify_ms_per_round({"verify_forward": 5.125, "verify_eval": 1.375})
        == pytest.approx(6.5)
    )
    assert oq._extract_verify_ms_per_round({"draft": 1.2}) is None


def test_baseline_release_validity_vs_candidate_native_engine_gate() -> None:
    # Baseline v2.13.3 predates /health runtime_receipt reporting (native_engine_active=None -> VALID)
    base_row = rs.QualificationRow(
        run_id="r1",
        arm_id="v2_13_3",
        arm_role=rs.ROLE_BASELINE_RELEASE,
        git_sha="b16e30ee3",
        model_pack="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
        native_engine_active=None,
        expected_completion_tokens=256,
        completion_tokens=256,
        decode_tok_s=180.0,
    )
    st, reasons = rs.evaluate_row_validity(base_row)
    assert st == rs.STATUS_VALID
    assert reasons == []

    # Explicit native_engine_active=False STILL auto-VOIDs even on baseline
    base_bad = rs.QualificationRow(
        run_id="r1",
        arm_id="v2_13_3",
        arm_role=rs.ROLE_BASELINE_RELEASE,
        git_sha="b16e30ee3",
        model_pack="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
        native_engine_active=False,
        expected_completion_tokens=256,
        completion_tokens=256,
        decode_tok_s=180.0,
    )
    st_bad, reasons_bad = rs.evaluate_row_validity(base_bad)
    assert st_bad == rs.STATUS_VOID
    assert "native_engine_inactive" in reasons_bad

    # Candidate v3 arm with unverified native_engine_active=None MUST auto-VOID
    cand_unverified = rs.QualificationRow(
        run_id="r1",
        arm_id="v3_lossless",
        arm_role=rs.ROLE_CANDIDATE_LOSSLESS,
        git_sha="21d0c6a41",
        model_pack="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
        native_engine_active=None,
        expected_completion_tokens=256,
        completion_tokens=256,
        decode_tok_s=240.0,
    )
    st_c, reasons_c = rs.evaluate_row_validity(cand_unverified)
    assert st_c == rs.STATUS_VOID
    assert "native_engine_unverified" in reasons_c


def test_dry_run_preflight_checks_models_and_arms(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    _make_pack(models_dir, "Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed")

    fake_wt = tmp_path / "wt-cand"
    fake_wt.mkdir()
    fake_py = fake_wt / "python"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")

    fake_bin = tmp_path / "ext-runner"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    rival_cfg = tmp_path / "rivals.json"
    rival_cfg.write_text(
        json.dumps(
            {
                "arms": [
                    {
                        "arm_id": "ext_exact",
                        "arm_label": "External Exact",
                        "arm_role": "external_exact",
                        "cmd_template": [
                            str(fake_bin),
                            "--model",
                            "{model_path}",
                            "--port",
                            "{port}",
                        ],
                        "health_path": "/v1/models",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    run_dir = tmp_path / "dryrun-preflight"
    rc = oq.main(
        [
            "--dry-run",
            "--tranches",
            "1",
            "--pairs",
            "2",
            "--baseline-root",
            str(fake_wt),
            "--baseline-venv",
            str(fake_py),
            "--candidate-root",
            str(fake_wt),
            "--candidate-venv",
            str(fake_py),
            "--models-dir",
            str(models_dir),
            "--rival-config",
            str(rival_cfg),
            "--run-dir",
            str(run_dir),
            "--lock-path",
            str(tmp_path / "gpu.lock"),
        ]
    )
    assert rc == 0
    plan = json.loads((run_dir / "dry_run_plan.json").read_text(encoding="utf-8"))
    assert plan["mode"] == "dry_run"
    assert plan["model_packs_check"]["Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed"]["ok"] is True
    assert plan["arms_preflight"]["v2_13_3"]["ok"] is True
    assert plan["arms_preflight"]["v2_13_3"]["request_log_env_set"] is True
    assert plan["arms_preflight"]["v2_13_3"]["python_safe_path"] is True
    assert plan["arms_preflight"]["ext_exact"]["ok"] is True
    assert plan["arms_preflight"]["ext_exact"]["binary_exists"] is True


def test_energy_sampler_powermetrics_short_window_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    launched_cmds: list[list[str]] = []

    class _FakeProc:
        pid = 424242

        def __init__(self) -> None:
            self.stdout = iter([])

        def wait(self, timeout: float = 5.0) -> int:
            return 0

        def kill(self) -> None:
            pass

    def _fake_popen(cmd: list[str], **_kwargs: object) -> _FakeProc:
        launched_cmds.append(list(cmd))
        return _FakeProc()

    class _FakeIOR:
        def start(self) -> None:
            pass

        def stop(self) -> rs.EnergySample:
            return rs.EnergySample(
                energy_source=rs.ENERGY_SOURCE_IOREPORT,
                elapsed_s=0.4,
                gpu_watts=12.5,
                cpu_watts=8.0,
                system_watts=20.5,
                gpu_joules=5.0,
                system_joules=8.2,
                note="direct_libioreport",
            )

    monkeypatch.setattr(rs.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(rs.subprocess, "run", lambda *_a, **_kw: None)
    monkeypatch.setattr(rs, "IOReportEnergySession", _FakeIOR)

    sampler = rs.EnergyWindowSampler(
        allow_sudo=True,
        interval_ms=200,
        source_override=rs.ENERGY_SOURCE_POWERMETRICS,
    )
    sampler.start()
    sample = sampler.stop()

    # Must request line-buffered stdout (-b 1) on powermetrics
    assert launched_cmds and "-b" in launched_cmds[0] and "1" in launched_cmds[0]
    # When powermetrics emitted 0 samples on a sub-second window, falls back to IOReport
    assert sample.energy_source == rs.ENERGY_SOURCE_IOREPORT
    assert sample.gpu_watts == pytest.approx(12.5)
    assert sample.note == "ioreport_short_window_fallback"


def test_law4_zero_competitor_names_in_w3p5_tracked_files() -> None:
    """Assert ZERO competitor identifiers appear in tracked scripts and this test."""
    banned_fragments: tuple[tuple[str, ...], ...] = (
        ("mlx", r"[-_]", "ser", "ve"),
        ("spl", "ash"),
        ("o", "ml", "x"),
        ("u", "z", "u"),
        ("dfl", "ash"),
        ("tensor", "fold"),
        ("vl", "lm"),
        ("lla", "ma", r"\.", "cpp"),
        ("oll", "ama"),
        ("lm", "stu", "dio"),
    )
    patterns = [
        re.compile(r"\b" + "".join(frags) + r"\b", re.IGNORECASE)
        for frags in banned_fragments
    ]

    targets = [
        REPO_ROOT / "scripts" / "v3_overnight_qualify.py",
        REPO_ROOT / "scripts" / "v3_rival_sheet.py",
        REPO_ROOT / "tests" / "test_v3_overnight_harness.py",
    ]
    hits: list[str] = []
    for path in targets:
        assert path.is_file(), f"Missing tracked file: {path}"
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            for pat in patterns:
                if pat.search(line):
                    hits.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: matched {pat.pattern!r}")
    assert hits == [], "Law 4 violation:\n" + "\n".join(hits)
