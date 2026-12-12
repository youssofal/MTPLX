"""bench --harness depth-sweep must honor or loudly refuse every flag (#285).

Four flags used to be accepted by argparse and silently discarded
(depths/seed hardcoded, --stock-ar and --generation-mode never read), so
"different" A/B configs produced byte-identical runs.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from mtplx.cli import _cmd_bench_profile, build_parser


@pytest.fixture(autouse=True)
def _isolated_environ(monkeypatch):
    """The bench handler applies the profile's env block to os.environ
    in-process (intended product behavior); without isolation those writes
    leak into every later test — MTPLX_DROP_EVENTS from performance-cold
    silenced the context-copy block events two files down the suite."""
    monkeypatch.setattr(os, "environ", os.environ.copy())


def _bench_args(*extra: str):
    parser = build_parser()
    return parser.parse_args(
        ["bench", "--profile", "performance-cold", "--harness", "depth-sweep", *extra]
    )


def test_stock_ar_is_refused_loudly():
    args = _bench_args("--stock-ar")
    with pytest.raises(SystemExit, match="stock-ar is not available"):
        _cmd_bench_profile(args)


def test_depths_seed_and_ar_mode_reach_the_runner(monkeypatch, tmp_path):
    captured: dict = {}

    def fake_sweep(model, prompts, **kwargs):
        captured.update(kwargs)
        return {"depths": [], "seed": kwargs.get("seed")}

    import mtplx.benchmarks.runners.mtp_depth_sweep as sweep_mod

    monkeypatch.setattr(sweep_mod, "run_mtp_depth_sweep", fake_sweep)
    monkeypatch.setattr(
        "mtplx.benchmarks.runners.preflight.run_preflight",
        lambda *a, **k: {"clean": True},
    )
    args = _bench_args(
        "--depths",
        "1,2",
        "--seed",
        "1234",
        "--generation-mode",
        "ar",
        "--output",
        str(tmp_path / "sweep.json"),
    )
    _cmd_bench_profile(args)
    assert captured["depths"] == "1,2"
    assert captured["seed"] == 1234
    assert captured["compare_ar"] is True and captured["ar_only"] is True


def test_defaults_preserve_the_profile_contract(monkeypatch, tmp_path):
    captured: dict = {}

    def fake_sweep(model, prompts, **kwargs):
        captured.update(kwargs)
        return {"depths": []}

    import mtplx.benchmarks.runners.mtp_depth_sweep as sweep_mod

    monkeypatch.setattr(sweep_mod, "run_mtp_depth_sweep", fake_sweep)
    args = _bench_args("--output", str(tmp_path / "sweep.json"))
    _cmd_bench_profile(args)
    assert captured["depths"] == "3"
    assert captured["seed"] == 0
    assert captured["compare_ar"] is False and captured["ar_only"] is False
    assert captured["verify_strategy"] == "capture_commit"


@pytest.mark.parametrize("action", [[], ["run"]])
@pytest.mark.parametrize(
    "flags,pair",
    [
        ([], ("1", "0")),
        (["--no-batch-target-arrays"], ("0", "0")),
        (["--generation-mode", "ar"], ("0", "1")),
    ],
)
def test_bench_reads_match_loaded_verifier_and_report(monkeypatch, tmp_path, action, flags, pair):
    from mtplx.benchmarks.runners import mtp_depth_sweep as sweep
    from mtplx.commands import public

    keys = ("MTPLX_BATCH_TARGET_ARRAYS", "MTPLX_LAZY_TARGET_DISTRIBUTIONS")
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    model = str(tmp_path)
    output = tmp_path / "sweep.json"
    monkeypatch.setattr(public, "_resolve_runtime_model_path", lambda *a, **kw: (model, None))
    monkeypatch.setattr(public, "_model_gate", lambda *a, **kw: ({}, None))
    monkeypatch.setattr(public, "run_exactness_smoke", lambda *a, **kw: {"passed": True})
    monkeypatch.setattr("mtplx.benchmarks.runners.preflight.run_preflight", lambda *_: {})
    monkeypatch.setattr("mtplx.server.openai.apply_memory_caps_preflight", lambda **kw: {})
    monkeypatch.setattr("mtplx.draft_lm_head._install_draft_lm_head", lambda *a, **kw: {})
    monkeypatch.setattr(sweep, "load", lambda *a, **kw: SimpleNamespace(dense_verify_default=True))

    def empty_suite(_):
        assert tuple(os.environ[k] for k in keys) == pair
        return []

    monkeypatch.setattr(sweep, "load_prompt_suite", empty_suite)
    monkeypatch.setattr(public, "build_benchmark_envelope", lambda **kw: {
        "runtime_env": kw["runtime_env"], "quality": {"passed": True},
    })
    args = _bench_args(
        *action, "--model", model, "--output", str(output),
        "--output-dir", model, "--run-id", "trial", *flags,
    )
    assert args.func(args) == 0
    if action:
        report = json.loads((tmp_path / "trial/envelope.json").read_text())["runtime_env"]
        assert all(key not in os.environ for key in keys)
    else:
        report = json.loads(output.read_text())["profile"]["fast_path_env"]
    assert tuple(report[k] for k in keys) == pair
