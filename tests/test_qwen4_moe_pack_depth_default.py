"""A pack's declared mtp_depth_default must survive the family depth default."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from mtplx.cli import build_parser
from mtplx.commands import public


def _run(tmp_path, runtime, cli_flags=(), depth=3, contract_only=False):
    (tmp_path / "mtplx_runtime.json").write_text(json.dumps(runtime))
    inspection = {
        "model_dir": str(tmp_path),
        "model_type": "qwen4_moe",
        "family": "qwen4_moe",
        "recommended_backend": "qwen4_moe",
    }
    args = SimpleNamespace(
        model=str(tmp_path),
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        draft_temperature=0.6,
        draft_top_p=None,
        draft_top_k=20,
        depth=depth,
        _cli_flags=set(cli_flags),
    )
    profile = public.get_profile("sustained")
    public._apply_model_contract_depth_default(args, inspection, profile)
    if contract_only:
        return args.depth
    public._apply_backend_serve_defaults(args, inspection)
    return args.depth


def test_pack_declared_depth_default_beats_family_default(tmp_path):
    assert _run(tmp_path, {"mtp_depth_default": 3, "mtp_depth_max": 3}) == 3


def test_pack_with_only_depth_max_uses_family_default(tmp_path):
    assert _run(tmp_path, {"mtp_depth_max": 3}) == 2


def test_pack_with_non_numeric_declared_default_uses_family_default(tmp_path):
    assert _run(tmp_path, {"mtp_depth_default": "auto", "mtp_depth_max": 3}) == 2


def test_unset_none_depth_still_gets_family_default(tmp_path):
    (tmp_path / "mtplx_runtime.json").write_text(
        json.dumps({"mtp_depth_default": 3, "mtp_depth_max": 3})
    )
    inspection = {
        "model_dir": str(tmp_path),
        "model_type": "qwen4_moe",
        "family": "qwen4_moe",
        "recommended_backend": "qwen4_moe",
    }
    args = SimpleNamespace(
        model=str(tmp_path),
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        draft_temperature=0.6,
        draft_top_p=None,
        draft_top_k=20,
        depth=None,
        _cli_flags=set(),
    )
    public._apply_backend_serve_defaults(args, inspection)
    assert args.depth == 2


def test_pack_depth_default_is_applied_by_contract_path(tmp_path):
    runtime = {"mtp_depth_default": 3, "mtp_depth_max": 3}
    assert _run(tmp_path, runtime, contract_only=True) == 3


def test_recommended_mtp_depth_spelling_beats_family_default(tmp_path):
    assert _run(tmp_path, {"recommended_mtp_depth": 3, "mtp_depth_max": 3}) == 3


def test_explicit_depth_flag_is_kept(tmp_path):
    runtime = {"mtp_depth_default": 3, "mtp_depth_max": 3}
    assert _run(tmp_path, runtime, cli_flags={"depth"}, depth=3) == 3
    assert _run(tmp_path, {"mtp_depth_max": 3}, cli_flags={"depth"}, depth=3) == 3


class _DepthSeen(Exception):
    pass


def _run_path_depth(monkeypatch, tmp_path, runtime, command="run", extra_args=()):
    """Depth `mtplx run`/`chat`/`ask` hands to generation when no --depth is given."""
    (tmp_path / "mtplx_runtime.json").write_text(json.dumps(runtime))
    inspection = {
        "model_dir": str(tmp_path),
        "model_type": "qwen4_moe",
        "family": "qwen4_moe",
        "recommended_backend": "qwen4_moe",
    }
    monkeypatch.setattr(public, "_resolve_runtime_model_path", lambda *a, **kw: (str(tmp_path), None))
    monkeypatch.setattr(public, "_model_gate", lambda *a, **kw: (inspection, None))
    monkeypatch.setattr(public, "_apply_runtime_compatibility_mode", lambda *a, **kw: None)

    def _stop(args, *_a, **_kw):
        raise _DepthSeen(args.depth)

    monkeypatch.setattr(public, "_apply_in_process_profile", _stop)
    args = build_parser().parse_args(
        [command, "--model", str(tmp_path), "--prompt", "hi", *extra_args]
    )
    args._cli_flags = {"depth"} if "--depth" in extra_args else set()
    try:
        public._generate_one_shot_public(args, command=command)
    except _DepthSeen as seen:
        return seen.args[0]
    raise AssertionError("generation was never reached")


@pytest.mark.parametrize("command", ["run", "chat", "ask"])
@pytest.mark.parametrize("declared", [1, 2, 3])
def test_run_path_uses_pack_declared_depth_default(monkeypatch, tmp_path, command, declared):
    runtime = {"mtp_depth_default": declared, "mtp_depth_max": 3}
    assert _run_path_depth(monkeypatch, tmp_path, runtime, command) == declared


@pytest.mark.parametrize("command", ["run", "chat", "ask"])
def test_run_path_without_declared_default_uses_family_default(monkeypatch, tmp_path, command):
    assert _run_path_depth(monkeypatch, tmp_path, {"mtp_depth_max": 3}, command) == 2


def test_run_path_preserves_internal_zero_depth(monkeypatch, tmp_path):
    """Compatibility fallback to target-only decoding keeps internal depth 0."""
    inspection = {
        "model_dir": str(tmp_path),
        "model_type": "qwen4_moe",
        "family": "qwen4_moe",
        "recommended_backend": "qwen4_moe",
    }
    args = SimpleNamespace(model=str(tmp_path), depth=0, _cli_flags=set())
    public._apply_model_contract_depth_default(args, inspection, None)
    assert args.depth == 0
