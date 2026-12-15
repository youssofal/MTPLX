"""A pack's declared mtp_depth_default must survive the family depth default."""

from __future__ import annotations

import json
from types import SimpleNamespace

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


def test_pack_depth_default_is_applied_by_contract_path(tmp_path):
    runtime = {"mtp_depth_default": 3, "mtp_depth_max": 3}
    assert _run(tmp_path, runtime, contract_only=True) == 3


def test_recommended_mtp_depth_spelling_beats_family_default(tmp_path):
    assert _run(tmp_path, {"recommended_mtp_depth": 3, "mtp_depth_max": 3}) == 3


def test_explicit_depth_flag_is_kept(tmp_path):
    runtime = {"mtp_depth_default": 3, "mtp_depth_max": 3}
    assert _run(tmp_path, runtime, cli_flags={"depth"}, depth=3) == 3
    assert _run(tmp_path, {"mtp_depth_max": 3}, cli_flags={"depth"}, depth=3) == 3
