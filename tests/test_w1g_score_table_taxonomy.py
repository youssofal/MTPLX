"""Targeted unit tests for scripts/score_table.py Seam 4C decline taxonomy,
per-arm expected-declines sidecar, prior_main unsupported_family handling,
zero-round native_round_pct, and alert-first row ordering.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
from typing import Any

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_score_table():
    script_path = REPO_ROOT / "scripts" / "score_table.py"
    spec = importlib.util.spec_from_file_location("mtplx_score_table_w1g", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _full_receipt(**overrides: Any) -> dict[str, Any]:
    """Complete 12-metric receipt with zero blanks so sort/status tests are exact."""
    rec: dict[str, Any] = {
        "run_id": "cand-lossless",
        "arm": "cand_lossless",
        "group": "qwen4-35b|lossless|product",
        "engine": "mtplx-v3",
        "role": "candidate",
        "model": "qwen4-35b",
        "mode": "lossless",
        "tier": "product",
        "interleaved": True,
        "thermal_pressure": "nominal->nominal",
        "die_temp_c": 52.0,
        "max_tokens": None,
        "temperature": 1.0,
        "wall_s": 100.0,
        "output_tokens": 18000,
        "decode_tok_s": 180.0,
        "decode_sustained_tok_s": 165.0,
        "long_ctx_decode": {"4K": 180.0, "32K": 172.0, "64K": 160.0},
        "prefill_tok_s": 5400.0,
        "ttft_cold_s": 0.42,
        "ttft_warm_s": 0.04,
        "prefix_cache_hit_pct": 92.0,
        "gpu_util_pct": 97.5,
        "mem_bw_gb_s": 330.0,
        "mem_bw_pct": 53.7,
        "pkg_j_tok": 0.21,
        "gpu_j_tok": 0.18,
        "cpu_j_tok": 0.03,
        "pkg_watts": 37.8,
        "dispatches_direct": 720.0,
        "dispatches_indirect": 12.0,
        "cbs_per_round": 1.0,
        "gpu_ms_per_dispatch": 0.019,
        "eager_steps": 0,
        "host_syncs": 1,
        "cpu_ms_per_round": 0.12,
        "peak_ram_gb": 24.5,
        "max_ctx_tokens": 262144,
        "mean_kl": 0.0012,
        "accept_pct": 64.5,
        "prefill_native_pct": 100.0,
        "draft_native_rounds": 9900,
        "draft_total_rounds": 10000,
        "verify_native_rounds": 9920,
        "verify_total_rounds": 10000,
        "decline_counters": {},
    }
    rec.update(overrides)
    return rec


def test_compile_lifecycle_counters_do_not_void_candidate() -> None:
    st = _load_score_table()
    rec = _full_receipt(
        decline_counters={
            "key_new": 8,
            "native_site:key_new": 4,
            "recording": 12,
            "native_site:recording": 6,
            "verifying": 6,
            "native_site:verifying": 3,
            "warming": 2,
            "native_site:warming": 1,
            "native_site:accept:key_new": 1,
            "native_site:accept:recording": 2,
            "block_draft_propose_compiled": 19,
            "block_draft_verify_compiled": 19,
            # 42 site lifecycle events total -> 54 <= 84 and 54/10000 = 0.54% <= 5%
            "qwen4_draft_non_native": 54,
            # Final 1-token tail
            "fixed_m4_short_window": 1,
        },
        draft_site_lifecycle={"key_new": 12, "recording": 18, "verifying": 9, "warming": 3},
        block_draft_propose_lifecycle={"key_new": 4, "recording": 10, "verifying": 5},
        block_draft_verify_lifecycle={"key_new": 4, "recording": 10, "verifying": 5},
        short_window_is_tail=True,
    )
    row = st.parse_receipt(rec, "cand.json", native_floor_pct=95.0, require_uncapped=True)
    assert not row.is_void(), row.void_reasons
    assert row.unexpected_declines == {}
    assert row.baseline_known_defects == {}
    assert row.compile_lifecycle_counters["block_draft_propose_compiled"] == 19
    assert row.compile_lifecycle_counters["qwen4_draft_non_native"] == 54
    assert row.compile_lifecycle_counters["fixed_m4_short_window"] == 1
    assert any("compile_lifecycle:" in n for n in row.notes)


def test_conditional_lifecycle_counters_void_when_unbounded() -> None:
    st = _load_score_table()

    # qwen4_draft_non_native without ANY site recording/bucket transitions -> true fallback.
    rec_no_site = _full_receipt(decline_counters={"qwen4_draft_non_native": 5})
    row_no_site = st.parse_receipt(rec_no_site, "a.json", native_floor_pct=95.0, require_uncapped=True)
    assert row_no_site.is_void()
    assert row_no_site.unexpected_declines == {"qwen4_draft_non_native": 5}

    # qwen4_draft_non_native exceeding 2x site lifecycle count -> true fallback.
    rec_excess = _full_receipt(
        decline_counters={"native_site:recording": 2, "qwen4_draft_non_native": 10}
    )
    row_excess = st.parse_receipt(rec_excess, "b.json", native_floor_pct=95.0, require_uncapped=True)
    assert row_excess.is_void()
    assert row_excess.unexpected_declines == {"qwen4_draft_non_native": 10}

    # fixed_m4_short_window > 1 on a single request -> true fallback.
    rec_short = _full_receipt(decline_counters={"fixed_m4_short_window": 3})
    row_short = st.parse_receipt(rec_short, "c.json", native_floor_pct=95.0, require_uncapped=True)
    assert row_short.is_void()
    assert row_short.unexpected_declines == {"fixed_m4_short_window": 3}

    # fixed_m4_short_window == 1 with max_tokens == 1 is bounded (non-headline micro).
    rec_mt1 = _full_receipt(
        tier="micro",
        max_tokens=1,
        decline_counters={"fixed_m4_short_window": 1},
    )
    row_mt1 = st.parse_receipt(rec_mt1, "d.json", native_floor_pct=95.0, require_uncapped=False)
    assert not row_mt1.is_void()
    assert row_mt1.compile_lifecycle_counters == {"fixed_m4_short_window": 1}

    # Multi-turn receipt allows up to num_turns final 1-token tails when positively evidenced.
    rec_turns_unproven = _full_receipt(num_turns=4, decline_counters={"fixed_m4_short_window": 4})
    assert st.parse_receipt(rec_turns_unproven, "e0.json", native_floor_pct=95.0, require_uncapped=True).is_void()
    rec_turns = _full_receipt(
        num_turns=4,
        short_window_is_tail=True,
        decline_counters={"fixed_m4_short_window": 4},
    )
    row_turns = st.parse_receipt(rec_turns, "e.json", native_floor_pct=95.0, require_uncapped=True)
    assert not row_turns.is_void()
    assert row_turns.compile_lifecycle_counters == {"fixed_m4_short_window": 4}


@pytest.mark.parametrize(
    "counter_key",
    [
        "resting",
        "native_site:resting",
        "refused",
        "native_site:refused:signature_unstable",
        "native_site:accept:refused:signature_unstable",
        "refused:layout_mismatch",
        "signature_unstable",
        "state_shared",
        "strided_inputs",
        "capacity_not_bucketed",
        "no_compiled_lane",
        "eager:v3_lookup_block",
        "eager:ccopy_block",
        "width_off_the_ladder",
        "unsupported_prequant",
        "block_draft_bypass_short_prompt",
        "lane_retired",
        "brand_new_unlisted_fallback",
    ],
)
def test_true_fallback_counters_void_candidate(counter_key: str) -> None:
    st = _load_score_table()
    rec = _full_receipt(decline_counters={counter_key: 1})
    row = st.parse_receipt(rec, "fb.json", native_floor_pct=95.0, require_uncapped=True)
    assert row.is_void()
    assert row.unexpected_declines == {counter_key: 1}
    assert any(f"unexpected_decline_counters:{counter_key}=1" in v for v in row.void_reasons)


def test_inline_expected_declines_never_masks_candidate() -> None:
    st = _load_score_table()
    rec = _full_receipt(
        expected_declines=["resting"],
        decline_counters={"resting": 64},
    )
    row = st.parse_receipt(rec, "inline.json", native_floor_pct=95.0, require_uncapped=True)
    assert row.is_void()
    assert row.unexpected_declines == {"resting": 64}


def test_sidecar_allows_baseline_known_defect_and_still_voids_candidate(
    tmp_path: pathlib.Path,
) -> None:
    st = _load_score_table()
    sidecar = tmp_path / "expected_declines.json"
    sidecar.write_text(
        json.dumps(
            {
                "arms": {
                    "prior_v3_da2cb5843_lossless": {
                        "classification": "baseline_known_defect",
                        "allowed_declines": [
                            "resting",
                            "native_site:resting",
                            "state_shared",
                            "capacity_not_bucketed",
                            "eager:v3_lookup_block",
                            "native_site:refused:*",
                        ],
                        "note": "known da2cb5843 pre-fix defects",
                    },
                    "cand_trying_to_cheat": {
                        "classification": "baseline_known_defect",
                        "allowed_declines": ["resting"],
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    # Passing case: prior_v3 carries allowed known defects + candidate is clean.
    raw_dir = tmp_path / "raw_pass"
    raw_dir.mkdir()
    # Place sidecar copy inside raw_dir as well to prove load_raw_records skips it.
    sidecar_in_raw = raw_dir / "expected_declines_baseline.json"
    sidecar_in_raw.write_text(sidecar.read_text(encoding="utf-8"), encoding="utf-8")

    (raw_dir / "rows.json").write_text(
        json.dumps(
            [
                _full_receipt(
                    run_id="prior_v3_da2cb5843_lossless",
                    arm="prior_v3_da2cb5843_lossless",
                    role="prior_v3",
                    decode_tok_s=150.0,
                    wall_s=120.0,
                    draft_native_rounds=16421,
                    draft_total_rounds=16463,
                    verify_native_rounds=16810,
                    verify_total_rounds=16911,
                    decline_counters={
                        "native_site:key_new": 8,
                        "native_site:recording": 17,
                        "native_site:verifying": 6,
                        "qwen4_draft_non_native": 42,
                        "native_site:resting": 64,
                        "capacity_not_bucketed": 6,
                        "eager:v3_lookup_block": 6,
                        "native_site:refused:signature_unstable": 1,
                    },
                    draft_site_lifecycle={"key_new": 8, "recording": 17, "verifying": 6},
                ),
                _full_receipt(
                    run_id="cand-clean",
                    arm="cand_clean",
                    role="candidate",
                    prior_main="unsupported_family",
                    decode_tok_s=185.0,
                    wall_s=96.0,
                    decline_counters={"native_site:key_new": 4, "native_site:recording": 4},
                ),
            ]
        ),
        encoding="utf-8",
    )

    md_path = tmp_path / "pass.md"
    json_path = tmp_path / "pass.json"
    rc = st.main(
        [
            "--raw-dir",
            str(raw_dir),
            "--expected-declines",
            str(sidecar_in_raw),
            "--out",
            str(md_path),
            "--json-out",
            str(json_path),
            "--strict",
            "--allow-no-release-companion",
            "--require-uncapped",
        ]
    )
    assert rc == 0
    md_text = md_path.read_text(encoding="utf-8")
    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary["total_rows"] == 2
    assert summary["void_rows"] == 0
    assert summary["baseline_known_defect_rows"] == 1
    assert "[baseline_known_defect]" in md_text
    assert "## Table Notes" in md_text
    assert "known da2cb5843 pre-fix defects" in md_text

    v3_row = next(r for r in summary["rows"] if r["role"] == "prior_v3")
    assert v3_row["decline_classification"] == "baseline_known_defect"
    assert v3_row["status"] == "KNOWN_DEFECT"
    assert v3_row["baseline_known_defects"]["native_site:resting"] == 64
    assert v3_row["baseline_known_defects"]["native_site:refused:signature_unstable"] == 1
    assert v3_row["unexpected_declines"] == {}

    cand_row = next(r for r in summary["rows"] if r["role"] == "candidate")
    assert cand_row["status"] == "OK"
    assert cand_row["prior_main_status"] == "unsupported_family"
    assert cand_row["prior_v3_delta_pct"] == pytest.approx(20.0, abs=0.1)

    # Disallowed extra defect on prior_v3 STILL voids prior_v3.
    loaded_sidecar = st.load_expected_declines(sidecar)
    v3_extra = st.parse_receipt(
        _full_receipt(
            run_id="prior_v3_da2cb5843_lossless",
            arm="prior_v3_da2cb5843_lossless",
            role="prior_v3",
            decline_counters={"resting": 4, "strided_inputs": 1},
        ),
        "v3_extra.json",
        native_floor_pct=95.0,
        require_uncapped=True,
        expected_declines=loaded_sidecar,
    )
    assert v3_extra.is_void()
    assert v3_extra.baseline_known_defects == {"resting": 4}
    assert v3_extra.unexpected_declines == {"strided_inputs": 1}

    # Candidate listed in sidecar with allowed_declines MUST STILL VOID strictly.
    cheat_cand = st.parse_receipt(
        _full_receipt(
            run_id="cand-cheat",
            arm="cand_trying_to_cheat",
            role="candidate",
            decline_counters={"resting": 2},
        ),
        "cheat.json",
        native_floor_pct=95.0,
        require_uncapped=True,
        expected_declines=loaded_sidecar,
    )
    assert cheat_cand.is_void()
    assert cheat_cand.unexpected_declines == {"resting": 2}
    assert cheat_cand.baseline_known_defects == {}
    assert any("sidecar_candidate_exemption_rejected" in v for v in cheat_cand.void_reasons)


def test_sidecar_rejects_non_baseline_classification_with_allowed_declines(
    tmp_path: pathlib.Path,
) -> None:
    st = _load_score_table()
    bad = tmp_path / "bad_sidecar.json"
    bad.write_text(
        json.dumps(
            {
                "arms": {
                    "some_arm": {
                        "classification": "candidate",
                        "allowed_declines": ["resting"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="baseline_known_defect"):
        st.load_expected_declines(bad)


def test_prior_main_unsupported_family_requires_prior_v3(tmp_path: pathlib.Path) -> None:
    st = _load_score_table()

    # 1) Candidate declares prior_main: unsupported_family WITHOUT prior_v3 -> fails --strict
    #    on missing_prior_v3_baseline (NOT missing_prior_main_baseline).
    no_v3 = tmp_path / "no_v3.json"
    no_v3.write_text(
        json.dumps([_full_receipt(run_id="cand-no-v3", prior_main="unsupported_family")]),
        encoding="utf-8",
    )
    j_no_v3 = tmp_path / "no_v3_out.json"
    rc_no_v3 = st.main(
        ["--raw-dir", str(no_v3), "--out", str(tmp_path / "no_v3.md"), "--json-out", str(j_no_v3), "--strict"]
    )
    assert rc_no_v3 == 1
    row_no_v3 = json.loads(j_no_v3.read_text(encoding="utf-8"))["rows"][0]
    assert "missing_prior_v3_baseline" in row_no_v3["void_reasons"]
    assert "missing_prior_main_baseline" not in row_no_v3["void_reasons"]
    assert row_no_v3["prior_main_status"] == "unsupported_family"

    # 2) Dedicated prior_main placeholder row with status=unsupported_family + valid prior_v3 -> PASS.
    with_placeholder = tmp_path / "placeholder.json"
    with_placeholder.write_text(
        json.dumps(
            [
                {
                    "run_id": "v2.13.3-qwen4",
                    "group": "qwen4-35b|lossless|product",
                    "engine": "mtplx",
                    "role": "prior_main",
                    "model": "qwen4-35b",
                    "mode": "lossless",
                    "tier": "product",
                    "status": "unsupported_family",
                    "note": "qwen4_moe introduced in V3",
                },
                _full_receipt(run_id="v3-base", role="prior_v3", decode_tok_s=155.0, wall_s=115.0),
                _full_receipt(run_id="cand-ok", role="candidate", decode_tok_s=185.0, wall_s=95.0),
            ]
        ),
        encoding="utf-8",
    )
    j_ph = tmp_path / "ph_out.json"
    md_ph = tmp_path / "ph.md"
    rc_ph = st.main(
        [
            "--raw-dir",
            str(with_placeholder),
            "--out",
            str(md_ph),
            "--json-out",
            str(j_ph),
            "--strict",
            "--allow-no-release-companion",
            "--require-uncapped",
        ]
    )
    assert rc_ph == 0
    ph_summary = json.loads(j_ph.read_text(encoding="utf-8"))
    assert ph_summary["void_rows"] == 0
    assert ph_summary["rows_with_blanks"] == 0
    ph_row = next(r for r in ph_summary["rows"] if r["role"] == "prior_main")
    assert ph_row["status"] == "UNSUPPORTED_FAMILY"
    assert ph_row["is_unsupported_family"] is True
    assert "main:unsupported" in md_ph.read_text(encoding="utf-8")


def test_native_round_pct_min_and_zero_rounds_is_none() -> None:
    st = _load_score_table()

    # min(draft, verify), never verify-only.
    _, dft, ver, rnd, errs = st.compute_stage_native_pct(
        {
            "draft_native_rounds": 96,
            "draft_total_rounds": 100,
            "verify_native_rounds": 100,
            "verify_total_rounds": 100,
        }
    )
    assert dft == pytest.approx(96.0)
    assert ver == pytest.approx(100.0)
    assert rnd == pytest.approx(96.0)
    assert errs == []

    # total_rounds == 0 returns None (never 100.0) and flags bogus 100.0 claims.
    _, dft0, ver0, rnd0, errs0 = st.compute_stage_native_pct(
        {
            "total_rounds": 0,
            "draft_native_rounds": 0,
            "draft_total_rounds": 0,
            "verify_native_rounds": 0,
            "verify_total_rounds": 0,
            "native_round_pct": 100.0,
        }
    )
    assert dft0 is None and ver0 is None and rnd0 is None
    assert "invalid_native_round_pct_100_at_zero_rounds" in errs0


def test_sort_order_puts_regressions_voids_losses_blanks_first(tmp_path: pathlib.Path) -> None:
    st = _load_score_table()
    rows_file = tmp_path / "order.json"
    rows_file.write_text(
        json.dumps(
            [
                _full_receipt(run_id="base-v3", role="prior_v3", decode_tok_s=180.0, wall_s=100.0),
                _full_receipt(run_id="ext-fast", role="external", engine="other", decode_tok_s=190.0, wall_s=95.0),
                _full_receipt(run_id="cand-ok", prior_main="unsupported_family", decode_tok_s=200.0, wall_s=90.0),
                _full_receipt(run_id="cand-blank", prior_main="unsupported_family", decode_tok_s=200.0, wall_s=90.0, gpu_util_pct=None),
                _full_receipt(run_id="cand-ext-loss", prior_main="unsupported_family", decode_tok_s=185.0, wall_s=98.0),
                _full_receipt(run_id="cand-regr", prior_main="unsupported_family", decode_tok_s=162.0, wall_s=100.0),
                _full_receipt(run_id="cand-void", prior_main="unsupported_family", decode_tok_s=200.0, wall_s=90.0, decline_counters={"resting": 1}),
                _full_receipt(run_id="cand-halt", prior_main="unsupported_family", decode_tok_s=130.0, wall_s=100.0),
            ]
        ),
        encoding="utf-8",
    )
    md_out = tmp_path / "order.md"
    j_out = tmp_path / "order.json.out"
    rc = st.main(["--raw-dir", str(rows_file), "--out", str(md_out), "--json-out", str(j_out)])
    assert rc == 0
    order = [r["run_id"] for r in json.loads(j_out.read_text(encoding="utf-8"))["rows"]]
    assert order.index("cand-halt") < order.index("cand-void")
    assert order.index("cand-void") < order.index("cand-regr")
    assert order.index("cand-regr") < order.index("cand-ext-loss")
    assert order.index("cand-ext-loss") < order.index("cand-blank")
    assert order.index("cand-blank") < order.index("cand-ok")
