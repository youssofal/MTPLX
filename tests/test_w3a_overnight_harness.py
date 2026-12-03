# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit & dry-run verification suite for W3A-5 overnight harness.

Covers:
  - Interleaved A B A B / A B B A schedule generation & Flash-Next Law 5 gate
  - Auto-VOID validation (engine off, incomplete tokens, OOM/swap spike, thermal throttle)
  - JSONL -> 3-line Markdown Rival Sheet builder (Law 6 provenance + Law 7 split)
  - --dry-run, --mock-arms, and idempotent --resume / --retry-void
  - Law 5 safety checks (GPU lock, stop-and-wait, disk floor, memory watchdog,
    fan controller restoring app daemon's own fan setting rather than 'auto')
  - User-space IOReport energy probe fallback & parsers
  - Law 4 zero-external-competitor scan across tracked W3A-5 files
"""

from __future__ import annotations

from collections import namedtuple
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import v3_overnight_qualify as oq  # noqa: E402
import v3_rival_sheet as rs  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_valid_row(**overrides: object) -> rs.QualificationRow:
    base: dict[str, object] = {
        "run_id": "run-test-001",
        "arm_id": "v3_lossless",
        "arm_label": "MTPLX v3 Lossless",
        "arm_role": rs.ROLE_CANDIDATE_LOSSLESS,
        "git_sha": "0ceb11672",
        "model_pack": "Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
        "compute_mode": "lossless",
        "profile_digest": "a" * 64,
        "chip": "Apple M5 Max",
        "macos_build": "27A100",
        "mlx_version": "0.32.0",
        "native_engine_active": True,
        "native_engine_version": "0.7.0",
        "fan_rpm": 7820.0,
        "tranche": "T1",
        "case_id": "t1_35b_code_rewrite_4gram",
        "step_id": "T1:p0:arm=v3_lossless:case=t1_35b_code_rewrite_4gram",
        "pair_index": 0,
        "sequence_index": 0,
        "thermal_pressure": "nominal",
        "prompt_tokens": 4096,
        "expected_completion_tokens": 256,
        "completion_tokens": 256,
        "ttft_cold_ms": 210.0,
        "ttft_warm_ms": 38.0,
        "prefill_tok_s": 1950.0,
        "decode_tok_s": 245.5,
        "wall_clock_s": 1.25,
        "tok_per_round": 3.82,
        "draft_ms_per_round": 1.45,
        "verify_ms_per_round": 6.95,
        "launches_per_round": 810.0,
        "gpu_busy_pct": 91.2,
        "native_round_pct": 99.6,
        "top_decline_reason": None,
        "cache_hit_rate": 0.94,
        "gpu_watts": 41.5,
        "system_watts": 56.0,
        "gpu_j_per_tok": 0.169,
        "system_j_per_tok": 0.228,
        "energy_source": rs.ENERGY_SOURCE_POWERMETRICS,
        "peak_footprint_gb": 22.4,
        "swap_delta_mb": 3.2,
        "kl_divergence_nats": 0.0001,
    }
    base.update(overrides)
    return rs.QualificationRow(**base)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 1. Interleaved A B A B Schedule Generation & Flash-Next Gate
# ---------------------------------------------------------------------------


def test_interleaved_abab_and_abba_schedule() -> None:
    arms = [
        oq.ArmSpec(
            arm_id="arm_a",
            arm_label="Arm A",
            arm_role=rs.ROLE_BASELINE_RELEASE,
            git_sha="b16e30ee3",
        ),
        oq.ArmSpec(
            arm_id="arm_b",
            arm_label="Arm B",
            arm_role=rs.ROLE_CANDIDATE_LOSSLESS,
            git_sha="0ceb11672",
        ),
    ]

    # A B A B over 2 pairs on Tranche 1 (4 cases per arm per pair => 16 steps)
    steps_abab = oq.build_interleaved_schedule(["T1"], arms, pairs=2, pattern="abab")
    assert len(steps_abab) == 16
    arm_transitions = [
        steps_abab[i].arm_id
        for i in range(0, len(steps_abab), 4)
    ]
    assert arm_transitions == ["arm_a", "arm_b", "arm_a", "arm_b"]
    # Step IDs must be strictly unique & deterministic
    assert len({s.step_id for s in steps_abab}) == len(steps_abab)
    assert [s.step_id for s in steps_abab] == [
        s.step_id
        for s in oq.build_interleaved_schedule(["T1"], arms, pairs=2, pattern="abab")
    ]

    # A B B A over 2 pairs
    steps_abba = oq.build_interleaved_schedule(["T1"], arms, pairs=2, pattern="abba")
    arm_transitions_abba = [
        steps_abba[i].arm_id for i in range(0, len(steps_abba), 4)
    ]
    assert arm_transitions_abba == ["arm_a", "arm_b", "arm_b", "arm_a"]


def test_tranche_selection_and_flash_next_gate() -> None:
    # Default 'all' excludes T4 (Flash-Next) unless --include-flash-next is set
    assert oq.parse_tranche_selection("all", include_flash_next=False) == [
        "T1",
        "T2",
        "T3",
        "T5",
        "T6",
    ]
    assert oq.parse_tranche_selection("all", include_flash_next=True) == [
        "T1",
        "T2",
        "T3",
        "T4",
        "T5",
        "T6",
    ]

    # Explicitly asking for tranche 4 without --include-flash-next MUST fail closed
    with pytest.raises(oq.Law5SafetyError, match="include-flash-next"):
        oq.parse_tranche_selection("1,4", include_flash_next=False)

    assert oq.parse_tranche_selection("4", include_flash_next=True) == ["T4"]


def test_tranche_catalog_samplers_and_concurrency_bar() -> None:
    # Qwen 3.8 packs (27B & Flash-Next) MUST use native temp=1.0 (AGENTS.md law)
    for t_cases in oq.TRANCHE_CATALOG.values():
        for case in t_cases:
            if "Qwen3.8" in case.model_pack:
                assert case.temperature == 1.0, (
                    f"{case.case_id} uses Qwen3.8 pack with temp={case.temperature}"
                )

    # Tranche 5 covers B = 1, 3, 4, 5, 8 and pins the 2.9s bar on B=4
    t5 = oq.TRANCHE_CATALOG["T5"]
    assert [c.concurrency_streams for c in t5] == [1, 3, 4, 5, 8]
    b4 = next(c for c in t5 if c.concurrency_streams == 4)
    assert b4.ttft_bar_s == pytest.approx(2.9)

    # Tranche 6 covers all 5 agent clients
    t6_clients = {c.client_name for c in oq.TRANCHE_CATALOG["T6"]}
    assert t6_clients == {"pi", "opencode", "claude_code", "codex", "hermes"}

    # Tranche 3 covers W8 baseline + toggleable bfloat_mma / cached_residual_mix
    t3_ids = [c.case_id for c in oq.TRANCHE_CATALOG["T3"]]
    assert any("bfloat_mma" in cid for cid in t3_ids)
    assert any("cached_residual_mix" in cid for cid in t3_ids)


# ---------------------------------------------------------------------------
# 2. Auto-VOID Tagging (All Disqualifiers)
# ---------------------------------------------------------------------------


def test_auto_void_rules() -> None:
    # Baseline valid row
    ok_row = _make_valid_row()
    status, reasons = rs.evaluate_row_validity(ok_row)
    assert status == rs.STATUS_VALID
    assert reasons == []

    # 1. Native engine inactive -> VOID
    r_eng = _make_valid_row(native_engine_active=False)
    st, rsn = rs.evaluate_row_validity(r_eng)
    assert st == rs.STATUS_VOID
    assert "native_engine_inactive" in rsn

    # 2. Incomplete completion tokens (e.g. 85 != 256) -> VOID
    r_tok = _make_valid_row(expected_completion_tokens=256, completion_tokens=85)
    st, rsn = rs.evaluate_row_validity(r_tok)
    assert st == rs.STATUS_VOID
    assert any("completion_tokens_mismatch:85!=256" in x for x in rsn)

    # 3. OOM detected -> VOID
    r_oom = _make_valid_row(oom_detected=True)
    st, rsn = rs.evaluate_row_validity(r_oom)
    assert st == rs.STATUS_VOID
    assert "oom_detected" in rsn

    # 4. Swap spike > threshold -> VOID
    r_swap = _make_valid_row(swap_delta_mb=512.0)
    st, rsn = rs.evaluate_row_validity(r_swap, max_swap_delta_mb=256.0)
    assert st == rs.STATUS_VOID
    assert any(x.startswith("swap_spike:") for x in rsn)

    # 5. Thermal throttle (heavy / trapping / sleeping) -> VOID
    for bad_level in ("heavy", "trapping", "sleeping"):
        r_th = _make_valid_row(thermal_pressure=bad_level)
        st, rsn = rs.evaluate_row_validity(r_th)
        assert st == rs.STATUS_VOID
        assert f"thermal_throttle:{bad_level}" in rsn

    # 6. Non-finite KL divergence -> VOID
    r_kl = _make_valid_row(kl_divergence_nats=float("nan"))
    st, rsn = rs.evaluate_row_validity(r_kl)
    assert st == rs.STATUS_VOID
    assert "kl_divergence_non_finite" in rsn

    # 7. External arm (native_engine_active=None) is VALID when clean, VOID on token mismatch
    r_ext_ok = _make_valid_row(
        arm_id="ext_default",
        arm_role=rs.ROLE_EXTERNAL_DEFAULT,
        is_external_arm=True,
        native_engine_active=None,
    )
    st, rsn = rs.evaluate_row_validity(r_ext_ok)
    assert st == rs.STATUS_VALID
    assert rsn == []

    r_ext_bad = _make_valid_row(
        arm_id="ext_default",
        arm_role=rs.ROLE_EXTERNAL_DEFAULT,
        is_external_arm=True,
        native_engine_active=None,
        completion_tokens=100,
    )
    st, _ = rs.evaluate_row_validity(r_ext_bad)
    assert st == rs.STATUS_VOID


# ---------------------------------------------------------------------------
# 3. JSONL -> 3-Line Markdown Rival Sheet Builder (Law 6 / Law 7 / T6)
# ---------------------------------------------------------------------------


def test_jsonl_to_markdown_three_scoreboards_and_void_exclusion(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "rows.jsonl"
    md_path = tmp_path / "rival_sheet.md"
    summary_path = tmp_path / "summary.json"

    rows = [
        # Pair 0 & 1 baseline release
        _make_valid_row(
            arm_id="v2_13_3",
            arm_label="MTPLX v2.13.3",
            arm_role=rs.ROLE_BASELINE_RELEASE,
            git_sha="b16e30ee3",
            decode_tok_s=180.0,
            gpu_j_per_tok=0.220,
            system_j_per_tok=0.310,
            kl_divergence_nats=0.0,
            pair_index=0,
        ),
        _make_valid_row(
            arm_id="v2_13_3",
            arm_label="MTPLX v2.13.3",
            arm_role=rs.ROLE_BASELINE_RELEASE,
            git_sha="b16e30ee3",
            decode_tok_s=184.0,
            gpu_j_per_tok=0.216,
            system_j_per_tok=0.304,
            kl_divergence_nats=0.0,
            pair_index=1,
        ),
        # Candidate v3 lossless
        _make_valid_row(
            arm_id="v3_lossless",
            arm_label="MTPLX v3 Lossless",
            arm_role=rs.ROLE_CANDIDATE_LOSSLESS,
            git_sha="0ceb11672",
            decode_tok_s=240.0,
            gpu_j_per_tok=0.165,
            system_j_per_tok=0.225,
            kl_divergence_nats=0.0002,
            pair_index=0,
        ),
        # Candidate v3 S-Mode Standard & Extreme
        _make_valid_row(
            arm_id="v3_smode_std",
            arm_label="MTPLX v3 S-Mode Std",
            arm_role=rs.ROLE_CANDIDATE_SMODE_STD,
            compute_mode="smode_std",
            decode_tok_s=310.0,
            peak_footprint_gb=13.5,
            gpu_j_per_tok=0.128,
            system_j_per_tok=0.174,
            kl_divergence_nats=0.0012,
            pair_index=0,
        ),
        _make_valid_row(
            arm_id="v3_smode_extreme",
            arm_label="MTPLX v3 S-Mode Extreme",
            arm_role=rs.ROLE_CANDIDATE_SMODE_EXTREME,
            compute_mode="smode_extreme",
            decode_tok_s=365.0,
            peak_footprint_gb=10.2,
            gpu_j_per_tok=0.109,
            system_j_per_tok=0.148,
            kl_divergence_nats=0.0025,
            pair_index=0,
        ),
        # External engine Exact & Default (generic Law-4-clean labels)
        _make_valid_row(
            arm_id="ext_exact",
            arm_label="External Engine Exact",
            arm_role=rs.ROLE_EXTERNAL_EXACT,
            compute_mode="external_exact",
            is_external_arm=True,
            native_engine_active=None,
            decode_tok_s=205.0,
            gpu_j_per_tok=0.195,
            system_j_per_tok=0.268,
            kl_divergence_nats=0.0,
            pair_index=0,
        ),
        _make_valid_row(
            arm_id="ext_default",
            arm_label="External Engine Default",
            arm_role=rs.ROLE_EXTERNAL_DEFAULT,
            compute_mode="external_default",
            is_external_arm=True,
            native_engine_active=None,
            decode_tok_s=220.0,
            gpu_j_per_tok=0.181,
            system_j_per_tok=0.250,
            kl_divergence_nats=0.0014,
            pair_index=0,
        ),
        # VOID row with outrageous bogus decode_tok_s that MUST NEVER enter aggregates!
        _make_valid_row(
            arm_id="v3_lossless",
            arm_label="MTPLX v3 Lossless",
            arm_role=rs.ROLE_CANDIDATE_LOSSLESS,
            decode_tok_s=9999.9,
            native_engine_active=False,
            pair_index=1,
        ),
    ]
    for r in rows:
        rs.append_row_jsonl(jsonl_path, r)

    # Validate CLI exits non-zero with --fail-on-void when void row exists
    assert rs.main(["validate", "--input", str(jsonl_path), "--fail-on-void"]) == 1
    assert rs.main(["validate", "--input", str(jsonl_path)]) == 0

    # Render CLI builds Markdown + JSON summary
    rc = rs.main(
        [
            "render",
            "--input",
            str(jsonl_path),
            "--out",
            str(md_path),
            "--json-summary",
            str(summary_path),
        ]
    )
    assert rc == 0
    md = md_path.read_text(encoding="utf-8")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["total_rows"] == 8
    assert summary["valid_rows"] == 7
    assert summary["void_rows"] == 1
    assert summary["void_ledger"][0]["void_reasons"] == ["native_engine_inactive"]

    # All 3 required scoreboard lines present
    assert "## Scoreboard Line 1: MTPLX v3 Lossless vs Last Release (v2.13.3)" in md
    assert "## Scoreboard Line 2: MTPLX v3 Lossless vs External Engine (Exact & Default)" in md
    assert "## Scoreboard Line 3: MTPLX v3 Opt-In S-Mode (Standard & Extreme) vs External Default" in md

    # Bogus VOID value MUST NOT leak into any scoreboard table
    assert "9999.9" not in md
    # Exact median of baseline (180.0, 184.0) = 182.0 and candidate = 240.0 (+31.9%)
    assert "182.0" in md
    assert "240.0" in md
    assert "+31.9%" in md
    # KL & J/tok & row provenance present
    assert "0.0012" in md
    assert "0.1090" in md
    assert "rows.jsonl:L" in md
    assert "native_engine_inactive" in md


def test_unmeasured_law7_cell_leads_report() -> None:
    row = _make_valid_row(launches_per_round=None)
    rs.validate_and_stamp_row(row)
    md = rs.render_rival_sheet_markdown([row])
    assert "Unmeasured Law 7 Cells" in md
    assert "Launches/rd" in md


# ---------------------------------------------------------------------------
# 4. --dry-run, --mock-arms, and Idempotent --resume / --retry-void
# ---------------------------------------------------------------------------


def test_dry_run_and_port_8000_refusal(tmp_path: Path) -> None:
    run_dir = tmp_path / "dryrun"
    rc = oq.main(
        [
            "--dry-run",
            "--tranches",
            "1,5",
            "--pairs",
            "2",
            "--run-dir",
            str(run_dir),
            "--lock-path",
            str(tmp_path / "gpu.lock"),
        ]
    )
    assert rc == 0
    assert (run_dir / "manifest.json").is_file()
    plan = json.loads((run_dir / "dry_run_plan.json").read_text(encoding="utf-8"))
    assert plan["mode"] == "dry_run"
    assert plan["tranches"] == ["T1", "T5"]
    assert plan["total_scheduled_steps"] > 0
    assert not (run_dir / "rows.jsonl").exists()

    # Law 5: port 8000 MUST be refused
    rc_8000 = oq.main(
        [
            "--dry-run",
            "--port",
            "8000",
            "--tranches",
            "1",
            "--run-dir",
            str(tmp_path / "bad_port"),
        ]
    )
    assert rc_8000 == 2

    # Mutually exclusive --max-fan and --provisional MUST be refused
    rc_both = oq.main(
        [
            "--dry-run",
            "--max-fan",
            "--provisional",
            "--tranches",
            "1",
            "--run-dir",
            str(tmp_path / "bad_flags"),
        ]
    )
    assert rc_both == 2


def test_mock_arms_end_to_end_and_resume_idempotency(tmp_path: Path) -> None:
    # Provide an external rival config JSON (Law 4 clean generic runner spec)
    rival_cfg = tmp_path / "rivals.json"
    rival_cfg.write_text(
        json.dumps(
            {
                "arms": [
                    {
                        "arm_id": "ext_exact",
                        "arm_label": "External Exact",
                        "arm_role": "external_exact",
                        "cmd_template": ["echo", "{port}", "{model_path}"],
                    },
                    {
                        "arm_id": "ext_default",
                        "arm_label": "External Default",
                        "arm_role": "external_default",
                        "cmd_template": ["echo", "{port}", "{model_path}"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    run_dir = tmp_path / "mock_run"
    rc = oq.main(
        [
            "--dry-run",
            "--mock-arms",
            "--tranches",
            "1,5",
            "--pairs",
            "2",
            "--rival-config",
            str(rival_cfg),
            "--run-dir",
            str(run_dir),
            "--lock-path",
            str(tmp_path / "gpu.lock"),
        ]
    )
    assert rc == 0
    rows_path = run_dir / "rows.jsonl"
    md_path = run_dir / "rival_sheet.md"
    assert rows_path.is_file()
    assert md_path.is_file()

    full_rows = rs.load_rows_jsonl(rows_path)
    total_expected = len(full_rows)
    assert total_expected > 0
    assert all(r.status == rs.STATUS_VALID for r in full_rows)

    md_text = md_path.read_text(encoding="utf-8")
    assert "## Scoreboard Line 1:" in md_text
    assert "## Scoreboard Line 2:" in md_text
    assert "## Scoreboard Line 3:" in md_text
    assert "## Unified Concurrency TTFT Gate" in md_text
    assert "**PASS**" in md_text

    # 1. Re-running --resume on a completed run MUST be 100% idempotent (0 new rows!)
    res_noop = oq.run_qualification(
        run_dir=run_dir,
        tranches=["T1", "T5"],
        arms=[],
        mock_arms=True,
        resume=True,
        lock_path=tmp_path / "gpu.lock",
    )
    assert res_noop["executed_steps_this_invocation"] == 0
    assert len(rs.load_rows_jsonl(rows_path)) == total_expected

    # 2. Simulate interruption by truncating rows.jsonl to first 5 lines, then --resume
    kept = rows_path.read_text(encoding="utf-8").splitlines()[:5]
    rows_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    res_resume = oq.run_qualification(
        run_dir=run_dir,
        tranches=["T1", "T5"],
        arms=[],
        mock_arms=True,
        resume=True,
        lock_path=tmp_path / "gpu.lock",
    )
    assert res_resume["executed_steps_this_invocation"] == total_expected - 5
    resumed_rows = rs.load_rows_jsonl(rows_path)
    assert len(resumed_rows) == total_expected
    assert len({r.step_id for r in resumed_rows}) == total_expected

    # 3. Mark one row VOID and verify --resume --retry-void re-runs ONLY that step
    raw_lines = rows_path.read_text(encoding="utf-8").splitlines()
    first_obj = json.loads(raw_lines[0])
    first_obj["native_engine_active"] = False
    raw_lines[0] = json.dumps(first_obj, sort_keys=True)
    rows_path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    res_retry = oq.run_qualification(
        run_dir=run_dir,
        tranches=["T1", "T5"],
        arms=[],
        mock_arms=True,
        resume=True,
        retry_void=True,
        lock_path=tmp_path / "gpu.lock",
    )
    assert res_retry["executed_steps_this_invocation"] == 1


# ---------------------------------------------------------------------------
# 5. Law 5 Safety Checks (Fan Restore, Lock, Disk Floor, Stop-and-Wait, Watchdog)
# ---------------------------------------------------------------------------


def test_fan_controller_restores_app_daemon_setting_not_auto(tmp_path: Path) -> None:
    fake_tf = tmp_path / "thermalforge"
    fake_tf.write_text("#!/bin/sh\n", encoding="utf-8")
    app_settings = tmp_path / "settings.json"
    app_settings.write_text(json.dumps({"fan_mode": "smart", "port": 8000}), encoding="utf-8")

    cmd_calls: list[list[str]] = []
    http_calls: list[tuple[str, str, object]] = []
    poll_count = {"n": 0}

    def fake_run_cmd(argv: list[str], **_kw: object) -> tuple[int, str, str]:
        cmd_calls.append(list(argv))
        if argv[-1] == "status":
            poll_count["n"] += 1
            rpm = 2400 if poll_count["n"] == 1 else 7800
            return (
                0,
                json.dumps(
                    {
                        "fans": [
                            {"index": 0, "actual_rpm": rpm, "max_rpm": 7826, "mode": "auto", "target_rpm": 2400},
                            {"index": 1, "actual_rpm": rpm, "max_rpm": 7826, "mode": "auto", "target_rpm": 2400},
                        ]
                    }
                ),
                "",
            )
        return 0, "", ""

    def fake_http(url: str, *, method: str = "GET", body: object = None, **_kw: object) -> tuple[int, dict | None]:
        http_calls.append((method, url, body))
        if method == "GET" and url.endswith("/health"):
            return 200, {"ok": True, "fan_mode": "smart"}
        if method == "POST" and url.endswith("/v1/mtplx/thermal/fan_mode"):
            return 200, {"ok": True, "mode": "smart"}
        return 404, None

    ctl = oq.ThermalFanController(
        thermalforge_path=fake_tf,
        app_settings_path=app_settings,
        run_cmd_fn=fake_run_cmd,
        http_json_fn=fake_http,
        sleep_fn=lambda _s: None,
    )
    verified = ctl.enable_max_fan_and_verify(snapshot_save_path=tmp_path / "snap.json")
    assert verified["verified"] is True
    assert verified["min_rpm"] == 7800.0
    assert any(c[-1] == "max" and c[0] == "sudo" for c in cmd_calls)

    # Restore MUST POST the app daemon's own fan_mode ("smart") — NEVER call thermalforge auto!
    res = ctl.restore(save_result_path=tmp_path / "restore.json")
    assert res["ok"] is True
    assert res["plan"]["kind"] == "app_daemon_api"
    assert res["plan"]["mode"] == "smart"
    assert ("POST", "http://127.0.0.1:8000/v1/mtplx/thermal/fan_mode", {"mode": "smart"}) in http_calls
    assert not any(c[-1] == "auto" for c in cmd_calls)

    # Second restore call is idempotent no-op
    res2 = ctl.restore()
    assert res2["skipped"] is True


def test_fan_controller_restores_manual_rpm_when_no_daemon(tmp_path: Path) -> None:
    fake_tf = tmp_path / "thermalforge"
    fake_tf.write_text("#!/bin/sh\n", encoding="utf-8")
    cmd_calls: list[list[str]] = []

    def fake_run_cmd(argv: list[str], **_kw: object) -> tuple[int, str, str]:
        cmd_calls.append(list(argv))
        if argv[-1] == "status":
            return (
                0,
                json.dumps(
                    {
                        "fans": [
                            {"index": 0, "actual_rpm": 5200, "max_rpm": 7826, "mode": "manual", "target_rpm": 5200},
                        ]
                    }
                ),
                "",
            )
        return 0, "", ""

    ctl = oq.ThermalFanController(
        thermalforge_path=fake_tf,
        app_settings_path=tmp_path / "missing_settings.json",
        run_cmd_fn=fake_run_cmd,
        http_json_fn=lambda *_a, **_kw: (0, None),
        sleep_fn=lambda _s: None,
    )
    ctl.capture_pre_run_snapshot()
    ctl.max_fan_enabled = True
    res = ctl.restore()
    assert res["ok"] is True
    assert res["plan"]["kind"] == "thermalforge_set"
    assert res["plan"]["target_rpm"] == 5200
    assert ["sudo", "-n", str(fake_tf), "set", "5200"] in cmd_calls
    assert not any(c[-1] == "auto" for c in cmd_calls)


def test_gpu_model_lock_excludes_second_holder(tmp_path: Path) -> None:
    lock_path = tmp_path / "gpu-model.lock"
    with oq.GpuModelLock(lock_path=lock_path, run_id="r1"):
        with pytest.raises(oq.Law5SafetyError, match="held by another process"):
            with oq.GpuModelLock(lock_path=lock_path, run_id="r2"):
                pass
    # Once released, re-acquiring succeeds cleanly
    with oq.GpuModelLock(lock_path=lock_path, run_id="r3"):
        assert "r3" in lock_path.read_text(encoding="utf-8")


def test_stop_server_and_wait_orders_teardown_and_memory_recheck() -> None:
    class _FakeProc:
        def __init__(self) -> None:
            self.pid = 999999  # non-existent PID, falls back to proc.terminate()
            self._rc: int | None = None

        def poll(self) -> int | None:
            return self._rc

        def terminate(self) -> None:
            self._rc = 0

        def wait(self, timeout: float = 10.0) -> int:
            self._rc = 0
            return 0

        def kill(self) -> None:
            self._rc = -9

    mem_calls = {"n": 0}
    port_calls = {"n": 0}

    def fake_port(_port: int) -> bool:
        port_calls["n"] += 1
        return port_calls["n"] == 1  # open once, then closed

    def fake_mem() -> dict[str, int]:
        mem_calls["n"] += 1
        avail = 40 * oq.GIB if mem_calls["n"] == 1 else 60 * oq.GIB
        return {"available_bytes": avail, "swap_used_bytes": 0, "compressor_bytes": 0}

    out = oq.stop_server_and_wait(
        _FakeProc(),
        port=18391,
        pre_load_mem={"available_bytes": 62 * oq.GIB},
        read_mem_fn=fake_mem,
        port_check_fn=fake_port,
        sleep_fn=lambda _s: None,
    )
    assert out["events"] == [
        "send_sigterm",
        "exited_after_sigterm",
        "port_closed",
        "memory_rechecked",
    ]
    assert mem_calls["n"] >= 2


def test_disk_floor_memory_watchdog_and_process_scanner(tmp_path: Path) -> None:
    Usage = namedtuple("Usage", ["total", "used", "free"])

    low = oq.check_disk_floor(
        tmp_path,
        min_free_gb=60.0,
        disk_usage_fn=lambda _p: Usage(1000 * oq.GIB, 955 * oq.GIB, 45 * oq.GIB),
    )
    assert low["ok"] is False

    warn = oq.check_disk_floor(
        tmp_path,
        min_free_gb=60.0,
        disk_usage_fn=lambda _p: Usage(1000 * oq.GIB, 910 * oq.GIB, 90 * oq.GIB),
    )
    assert warn["ok"] is True
    assert warn["warning"] is not None

    # Memory watchdog triggers kill callback on swap spike
    snaps = iter(
        [
            {"available_bytes": 60 * oq.GIB, "swap_used_bytes": 100 * oq.MIB, "compressor_bytes": 1 * oq.GIB},
            {"available_bytes": 55 * oq.GIB, "swap_used_bytes": 1400 * oq.MIB, "compressor_bytes": 2 * oq.GIB},
        ]
    )
    tripped: list[str] = []
    wd = oq.MemoryWatchdog(
        pid=None,
        on_trip=lambda reason: tripped.append(reason),
        swap_kill_mb=1024.0,
        read_mem_fn=lambda: next(snaps),
    )
    wd.sample_once()
    assert wd.oom_tripped is True
    assert tripped and tripped[0].startswith("swap_growth:")

    # Competing model process scanner detects live servers and ignores --dry-run
    fake_ps = [
        {"pid": 50001, "pgid": 50001, "ppid": 1, "command": "/usr/local/bin/mtplx serve --model foo"},
        {"pid": 50002, "pgid": 50002, "ppid": 1, "command": "/usr/local/bin/mtplx start --dry-run --json"},
        {"pid": 50003, "pgid": 50003, "ppid": 1, "command": "/opt/bin/custom-runner --port 18391"},
    ]
    found = oq.scan_competing_model_processes(
        extra_binary_names=["/opt/bin/custom-runner"],
        ps_rows=fake_ps,
    )
    found_pids = {r["pid"] for r in found}
    assert found_pids == {50001, 50003}


# ---------------------------------------------------------------------------
# 6. User-Space IOReport Probe Fallback & Energy Parsers
# ---------------------------------------------------------------------------


def test_energy_probe_fallback_hierarchy_and_parsers() -> None:
    # 1. powermetrics preferred when sudo allowed and succeeds
    assert (
        rs.probe_energy_source(
            allow_sudo=True,
            preferred="auto",
            check_powermetrics=lambda: True,
            check_ioreport=lambda: True,
        )
        == rs.ENERGY_SOURCE_POWERMETRICS
    )

    # 2. Automatic user-space IOReport fallback when sudo fails
    assert (
        rs.probe_energy_source(
            allow_sudo=True,
            preferred="auto",
            check_powermetrics=lambda: False,
            check_ioreport=lambda: True,
        )
        == rs.ENERGY_SOURCE_IOREPORT
    )

    # 3. Automatic user-space IOReport when allow_sudo=False (--provisional rented Mac box)
    pm_called = {"called": False}

    def _should_not_call_pm() -> bool:
        pm_called["called"] = True
        return True

    assert (
        rs.probe_energy_source(
            allow_sudo=False,
            preferred="auto",
            check_powermetrics=_should_not_call_pm,
            check_ioreport=lambda: True,
        )
        == rs.ENERGY_SOURCE_IOREPORT
    )
    assert pm_called["called"] is False

    # 4. Explicit "unavailable" when neither backend works
    assert (
        rs.probe_energy_source(
            allow_sudo=True,
            preferred="auto",
            check_powermetrics=lambda: False,
            check_ioreport=lambda: False,
        )
        == rs.ENERGY_SOURCE_UNAVAILABLE
    )

    # 5. Live read-only no-sudo probe must return a valid canonical source without error
    live_src = rs.probe_energy_source(allow_sudo=False)
    assert live_src in rs.VALID_ENERGY_SOURCES

    # 6. powermetrics parser accuracy
    pm_txt = (
        "CPU Power: 4200 mW\n"
        "GPU Power: 38500 mW\n"
        "Combined Power (CPU + GPU + ANE): 44100 mW\n"
        "GPU HW active residency:  93.40%\n"
    )
    pm_s = rs.parse_powermetrics_output(pm_txt, elapsed_s=2.0)
    assert pm_s.energy_source == rs.ENERGY_SOURCE_POWERMETRICS
    assert pm_s.gpu_watts == pytest.approx(38.5)
    assert pm_s.system_watts == pytest.approx(44.1)
    assert pm_s.gpu_busy_pct == pytest.approx(93.4)
    gj, sj = pm_s.joules_per_token(256)
    assert gj == pytest.approx((38.5 * 2.0) / 256.0, rel=1e-4)
    assert sj == pytest.approx((44.1 * 2.0) / 256.0, rel=1e-4)

    # 7. macmon user-space IOReport JSONL parser accuracy
    mm_txt = json.dumps(
        {
            "gpu_power": 36.2,
            "cpu_power": 3.8,
            "sys_power": 52.0,
            "gpu_usage": [1450, 0.885],
        }
    )
    mm_s = rs.parse_macmon_jsonl(mm_txt, elapsed_s=2.0)
    assert mm_s.energy_source == rs.ENERGY_SOURCE_IOREPORT
    assert mm_s.gpu_watts == pytest.approx(36.2)
    assert mm_s.system_watts == pytest.approx(52.0)
    assert mm_s.gpu_busy_pct == pytest.approx(88.5)


def test_parse_external_log_metrics_generic_regex() -> None:
    sample_log = "spec line: rounds=64 acc=180 draft=192 copy=24\n"
    pat = r"rounds=(?P<rounds>\d+)\s+acc=(?P<accepted>\d+)\s+draft=(?P<drafted>\d+)\s+copy=(?P<lookup_kept>\d+)"
    got = oq.parse_external_log_metrics(sample_log, pat)
    assert got == {"rounds": 64, "accepted": 180, "drafted": 192, "lookup_kept": 24}


# ---------------------------------------------------------------------------
# 7. Law 4 Zero-Competitor Scan Across All Tracked W3A-5 Files
# ---------------------------------------------------------------------------


def test_law4_zero_competitor_names_in_tracked_w3a5_files() -> None:
    """Assert ZERO competitor identifiers appear in tracked scripts/v3_*.py & this test."""
    # Construct patterns dynamically from fragments so even this test contains zero raw hits.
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
    patterns = [re.compile(r"\b" + "".join(frags) + r"\b", re.IGNORECASE) for frags in banned_fragments]

    targets = [
        REPO_ROOT / "scripts" / "v3_rival_sheet.py",
        REPO_ROOT / "scripts" / "v3_overnight_qualify.py",
        REPO_ROOT / "tests" / "test_w3a_overnight_harness.py",
    ]
    hits: list[str] = []
    for path in targets:
        assert path.is_file(), f"Expected tracked file missing: {path}"
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            for pat in patterns:
                if pat.search(line):
                    hits.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: matched {pat.pattern!r}")
    assert hits == [], "Law 4 violation — competitor references found:\n" + "\n".join(hits)
