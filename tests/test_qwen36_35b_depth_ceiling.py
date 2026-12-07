"""The 35B-A3B lane's depth ceiling: its head used recursively, up to 6.

The family contract (Qwen native MTP) stops at 3; the 35B-A3B lane declares
its own ceiling (``profiles.QWEN36_35B_LANE_MAX_DEPTH``) and `mtplx serve`
hands it to the server (``--lane-depth-ceiling``), where it bounds a request's
depth, the live settings, the launch default's clamp and what the server
reports. The lane's default depth is unchanged (3, with the per-round choice
on or off). A request drafting 6 gets a bank 7 rows wide.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mtplx.backends.descriptors import QWEN3_NEXT_DESCRIPTOR, descriptor_from_runtime
from mtplx.commands import public
from mtplx.profiles import (
    QWEN36_35B_LANE_FIXED_DEPTH,
    QWEN36_35B_LANE_MAX_DEPTH,
    QWEN36_35B_LANE_POLICY,
    QWEN36_35B_LANE_POLICY_DEPTH,
)
from mtplx.server import openai

pytest.importorskip("fastapi")
from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_server_openai import _fake_state  # noqa: E402


def _runtime() -> SimpleNamespace:
    return SimpleNamespace(backend_id=QWEN3_NEXT_DESCRIPTOR.backend_id, model_path="/models/qwen36-a3b")


def test_the_lane_ceiling_raises_the_family_maximum_and_nothing_else():
    plain = descriptor_from_runtime(_runtime(), SimpleNamespace(model="/models/qwen36-a3b"))
    lane = descriptor_from_runtime(
        _runtime(), SimpleNamespace(model="/models/qwen36-a3b", _lane_depth_ceiling=QWEN36_35B_LANE_MAX_DEPTH)
    )
    assert plain.draft_semantics.maximum == 3
    assert lane.draft_semantics.maximum == QWEN36_35B_LANE_MAX_DEPTH == 6
    assert (lane.draft_semantics.default, lane.draft_semantics.minimum) == (
        plain.draft_semantics.default,
        plain.draft_semantics.minimum,
    )
    assert lane.sampler_defaults == plain.sampler_defaults
    # A ceiling below the family's never lowers it.
    low = descriptor_from_runtime(_runtime(), SimpleNamespace(model="/models/qwen36-a3b", _lane_depth_ceiling=2))
    assert low.draft_semantics.maximum == 3


def _lane_args(**cli: object) -> SimpleNamespace:
    args = SimpleNamespace(
        _cli_flags=set(cli.pop("_typed", ())),
        scheduler_mode="serial",
        adaptive_policy="none",
        depth=2,
        verify_strategy="target_prefix",
        chat_template_profile=None,
    )
    for key, value in cli.items():
        setattr(args, key, value)
    return args


@pytest.mark.parametrize(
    "model_id",
    sorted(public.QWEN36_35B_LANE_MODEL_IDS),
)
def test_every_lane_model_declares_the_ceiling_and_keeps_its_default_depth(model_id):
    args = _lane_args()
    public._apply_qwen36_35b_optimized_speed_defaults(args, model_id)
    assert args._lane_depth_ceiling == QWEN36_35B_LANE_MAX_DEPTH
    # The default is the fixed depth with the policy off; the lane's own
    # choice is what the adaptive-depth switch turns on.
    assert (args.depth, args.adaptive_policy) == (QWEN36_35B_LANE_FIXED_DEPTH, "none") == (3, "none")
    assert args._lane_adaptive_policy == QWEN36_35B_LANE_POLICY == "rounds"
    assert QWEN36_35B_LANE_POLICY_DEPTH == 3


def test_another_model_declares_no_ceiling():
    args = _lane_args()
    public._apply_qwen36_35b_optimized_speed_defaults(args, "mtplx-qwen36-27b-optimized-speed")
    assert not hasattr(args, "_lane_depth_ceiling")


def test_the_cli_checks_a_typed_depth_against_the_lanes_ceiling(monkeypatch):
    monkeypatch.delenv("MTPLX_EXPERIMENT_DEPTH_CEILING", raising=False)
    lines: list[str] = []
    lane = SimpleNamespace(
        model="/models/qwen36-a3b", model_id=public.QWEN36_35B_OPTIMIZED_SPEED_PUBLIC_MODEL_ID, _cli_flags={"model-id"}
    )
    assert public._public_depth_ceiling(lane) == 6
    for depth in (4, 5, 6):
        lane.depth = depth
        assert public._validate_public_depth(lane, printer=lines.append) is None
    lane.depth = 7
    assert public._validate_public_depth(lane, printer=lines.append) == 2
    assert "between 1 and 6" in lines[0]
    other = SimpleNamespace(model="/models/other", model_id="mtplx-qwen36-27b-optimized-speed", _cli_flags={"model-id"})
    assert public._public_depth_ceiling(other) == 3


def test_dense_head_accepts_seven_proposals_and_rejects_eight(tmp_path):
    import json

    config = dict(
        model_type="qwen3_5", hidden_size=2560, intermediate_size=9216, num_hidden_layers=32,
        full_attention_interval=4, num_attention_heads=16, num_key_value_heads=4, head_dim=256,
        vocab_size=248320, linear_num_key_heads=16, linear_num_value_heads=32,
        linear_key_head_dim=128, linear_value_head_dim=128, mtp_num_hidden_layers=1,
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "mtp.safetensors").touch()
    args = SimpleNamespace(model=str(tmp_path), depth=7, model_id=None, _cli_flags={"model"})
    assert public._public_depth_ceiling(args) == 7
    assert public._validate_public_depth(args) is None
    args.depth = 8
    assert public._validate_public_depth(args) == 2
    runtime = _runtime()
    runtime.model_path = tmp_path
    runtime.model = SimpleNamespace(mtp=SimpleNamespace(layers=[object()]))
    runtime.dense_verify_default = runtime.mtp_enabled = True
    assert descriptor_from_runtime(runtime).draft_semantics.maximum == 7
    runtime.dense_verify_default = False
    assert descriptor_from_runtime(runtime).draft_semantics.maximum == 3


def test_the_server_takes_the_ceiling_from_serve():
    assert openai.parse_args(["--lane-depth-ceiling", "6"])._lane_depth_ceiling == 6
    assert openai.parse_args([])._lane_depth_ceiling is None


def _request(depth: int | None) -> SimpleNamespace:
    return SimpleNamespace(depth=depth, mtp_depth=None, speculative_depth=None, model_extra={})


def test_the_server_serves_a_request_up_to_the_lanes_ceiling():
    state = _fake_state()
    state.args._lane_depth_ceiling = 6
    assert openai._request_depth_for_generation(state, _request(6), generation_mode="mtp") == 6
    with pytest.raises(HTTPException) as refused:
        openai._request_depth_for_generation(state, _request(7), generation_mode="mtp")
    assert refused.value.status_code == 400 and "between 1 and 6" in str(refused.value.detail)
    # The launch default is clamped to the lane's ceiling, not the family's.
    state.args.depth = 6
    assert openai._request_depth_for_generation(state, _request(None), generation_mode="mtp") == 6


def test_without_the_ceiling_a_depth_above_three_is_refused():
    state = _fake_state()
    with pytest.raises(HTTPException) as refused:
        openai._request_depth_for_generation(state, _request(4), generation_mode="mtp")
    assert refused.value.status_code == 400


def test_the_live_settings_take_a_depth_up_to_the_ceiling():
    state = _fake_state()
    state.args._lane_depth_ceiling = 6
    client = TestClient(openai.create_app(state))
    response = client.post("/v1/mtplx/settings", json={"depth": 6})
    assert response.status_code == 200, response.text
    assert state.args.depth == 6
    assert client.post("/v1/mtplx/settings", json={"depth": 7}).status_code == 400


def test_adaptive_depth_off_launches_the_lane_at_depth_three_too():
    # With the draft head's norm repaired, fixed depth 3 drafts faster than 1
    # on this MoE (window layersw5), so the app's "adaptive depth" off
    # (--adaptive-policy none, no --depth) keeps the lane's depth 3.
    args = _lane_args(_typed={"adaptive-policy"})
    public._apply_qwen36_35b_optimized_speed_defaults(args, public.QWEN36_35B_OPTIMIZED_SPEED_PUBLIC_MODEL_ID)
    assert (args.depth, args.adaptive_policy) == (QWEN36_35B_LANE_FIXED_DEPTH, "none") == (3, "none")
    assert args._lane_depth_ceiling == QWEN36_35B_LANE_MAX_DEPTH


def test_a_typed_choice_stays_and_drafts_up_to_three():
    args = _lane_args(adaptive_policy="rounds", _typed={"adaptive-policy"})
    public._apply_qwen36_35b_optimized_speed_defaults(args, public.QWEN36_35B_OPTIMIZED_SPEED_PUBLIC_MODEL_ID)
    assert (args.depth, args.adaptive_policy) == (QWEN36_35B_LANE_POLICY_DEPTH, "rounds")


def test_the_batch_service_keeps_its_own_contract():
    args = _lane_args(scheduler_mode="mtp_batch")
    public._apply_qwen36_35b_optimized_speed_defaults(args, public.QWEN36_35B_OPTIMIZED_SPEED_PUBLIC_MODEL_ID)
    assert (args.depth, args.verify_strategy) == (1, "target_prefix")
    assert not hasattr(args, "_lane_adaptive_policy")


def test_the_server_takes_the_lanes_policy_from_serve():
    assert openai.parse_args(["--lane-adaptive-policy", "rounds"])._lane_adaptive_policy == "rounds"
    assert openai.parse_args([])._lane_adaptive_policy is None


def test_the_apps_switch_turns_the_lanes_own_choice_on():
    # The app sends expected_value when it turns "adaptive depth" on over a
    # daemon running no policy (InferenceParamsOverlay); on the 35B lane that
    # is the lane's own per-round choice, at the same depth.
    state = _fake_state()
    state.args._lane_adaptive_policy = "rounds"
    state.args._lane_depth_ceiling = 6
    state.args.depth = 3
    state.args.adaptive_policy = "none"
    client = TestClient(openai.create_app(state))
    response = client.post("/v1/mtplx/settings", json={"depth": 3, "adaptive_policy": "expected_value"})
    assert response.status_code == 200, response.text
    assert (state.args.adaptive_policy, state.args.depth) == ("expected_value", 3)
    # Off again: the fixed depth, the policy off.
    response = client.post("/v1/mtplx/settings", json={"depth": 3, "adaptive_policy": "none"})
    assert response.status_code == 200, response.text
    assert (state.args.adaptive_policy, state.args.depth) == ("none", 3)


def test_another_lane_keeps_the_policy_it_was_sent():
    state = _fake_state()
    state.args.adaptive_policy = "none"
    client = TestClient(openai.create_app(state))
    response = client.post("/v1/mtplx/settings", json={"adaptive_policy": "expected_value"})
    assert response.status_code == 200, response.text
    assert state.args.adaptive_policy == "expected_value"


def test_a_daemon_already_on_another_policy_keeps_what_it_was_sent():
    state = _fake_state()
    state.args._lane_adaptive_policy = "rounds"
    state.args.adaptive_policy = "rounds"
    client = TestClient(openai.create_app(state))
    response = client.post("/v1/mtplx/settings", json={"adaptive_policy": "expected_value"})
    assert response.status_code == 200, response.text
    assert state.args.adaptive_policy == "expected_value"


@pytest.mark.parametrize("depth, width", [(1, None), (3, None), (5, None), (6, 7)])
def test_a_request_drafting_six_gets_a_bank_seven_rows_wide(monkeypatch, depth, width):
    from mtplx import generation

    monkeypatch.delenv("MTPLX_COMPILED_VERIFY_MAX_LEN", raising=False)
    assert generation._compiled_verify_width_for_depth(depth) == width


def test_a_wider_bank_set_by_its_switch_is_kept(monkeypatch):
    from mtplx import generation

    monkeypatch.setenv("MTPLX_COMPILED_VERIFY_MAX_LEN", "8")
    assert generation._compiled_verify_width_for_depth(6) is None
