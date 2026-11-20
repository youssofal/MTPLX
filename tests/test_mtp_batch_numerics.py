from __future__ import annotations

from pathlib import Path
import shlex

import pytest


def test_numerics_names_are_closed_and_normalized():
    from mtplx.mtp_batch_numerics import (
        MTPBatchNumerics,
        normalize_mtp_batch_numerics,
    )

    assert normalize_mtp_batch_numerics(None) is MTPBatchNumerics.THROUGHPUT
    assert (
        normalize_mtp_batch_numerics("balanced")
        is MTPBatchNumerics.BALANCED
    )
    assert (
        normalize_mtp_batch_numerics("b1-exact")
        is MTPBatchNumerics.B1_EXACT
    )
    with pytest.raises(ValueError, match="throughput, balanced, b1-exact"):
        normalize_mtp_batch_numerics("auto")


def test_public_serve_parser_exposes_mtp_batch_numerics():
    from mtplx.cli import build_parser

    args = build_parser().parse_args(
        ["serve", "--mtp-batch-numerics", "balanced"]
    )

    assert args.mtp_batch_numerics == "balanced"


def test_native_default_uses_geometry_and_honors_both_scheduler_pins(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from mtplx.engine import runtime
    from mtplx.kernels import launch_cuts
    from mtplx.mtp_batch_numerics import apply_cohort_serve_defaults
    from tests.a3b_tiny_synth import TEXT_CONFIG

    monkeypatch.setenv(launch_cuts.ENV, "a,+cohort_verify")
    monkeypatch.setattr(runtime, "enabled", lambda: True)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe", "text_config": TEXT_CONFIG}))
    def args(**settings):
        return SimpleNamespace(depth=3, scheduler_mode="serial", generation_mode=None, verify_strategy="capture_commit", **settings)

    bare = args()
    apply_cohort_serve_defaults(bare, tmp_path, generation_mode="mtp")
    assert (bare.scheduler_mode, bare.mtp_batch_numerics, bare.batch_wait_ms) == ("mtp_batch", "b1-exact", 0)
    for pinned in (args(_cli_flags={"scheduler-mode"}), args(mtplx_config={"scheduler_mode":"serial"})):
        apply_cohort_serve_defaults(pinned, tmp_path, generation_mode="mtp")
        assert pinned.scheduler_mode == "serial"
    monkeypatch.setenv("MTPLX_APP_PARENT_PID", "1")
    monkeypatch.setenv("MTPLX_APP_PRESET_FLAGS", "scheduler-mode,batching-preset,adaptive-policy,batch-wait-ms")
    app = args(_cli_flags={"scheduler-mode", "batching-preset", "adaptive-policy"}, batching_preset="latency",
               adaptive_policy="expected_value")
    apply_cohort_serve_defaults(app, tmp_path, generation_mode="mtp")
    assert (app.scheduler_mode, app.batching_preset, app.adaptive_policy) == ("mtp_batch", "agent", "none")
    app_pin = args(_cli_flags={"scheduler-mode", "batching-preset"}, batching_preset="latency")
    monkeypatch.delenv("MTPLX_APP_PRESET_FLAGS")
    apply_cohort_serve_defaults(app_pin, tmp_path, generation_mode="mtp")
    assert app_pin.scheduler_mode == "serial"
    stock_ar = args()
    apply_cohort_serve_defaults(stock_ar, tmp_path, generation_mode="ar")
    assert stock_ar.scheduler_mode == "serial"
    monkeypatch.setenv(launch_cuts.ENV, "a,-cohort_verify")
    disabled = args()
    apply_cohort_serve_defaults(disabled, tmp_path, generation_mode="mtp")
    assert disabled.scheduler_mode == "serial"


def test_qwen35b_concurrency_guide_launch_command_is_public_and_complete():
    from mtplx.cli import build_parser

    guide = (
        Path(__file__).parents[1] / "docs/concurrency/qwen35b-mtp-batch.md"
    ).read_text(encoding="utf-8")
    launch_section = guide.split("Use the full construction contract.", 1)[1]
    command = launch_section.split("```bash\n", 1)[1].split("\n```", 1)[0]
    argv = shlex.split(command.replace("\\\n", " "))

    assert argv[:2] == ["mtplx", "serve"]
    args = build_parser().parse_args(argv[1:])
    assert args.model == "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed"
    assert args.download is True
    assert args.scheduler_mode == "mtp_batch"
    assert args.batching_preset == "throughput"
    assert args.generation_mode == "mtp"
    assert args.load_mtp is True
    assert args.depth == 1
    assert args.max_active_requests == 8
    assert args.decode_batch_max == 8
    assert args.context_window == 131072
    assert args.profile == "turbo"
    assert args.verify_strategy == "target_prefix"
    assert args.verify_core == "stock"
    assert args.mtp_batch_numerics == "throughput"
