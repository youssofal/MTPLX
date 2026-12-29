"""The native engine is on by itself, and the same from every launch surface.

The app, ``mtplx start`` and bare ``mtplx serve`` all end in one server
process. The engine and what shipped with it (its dispatch form, the launch
cuts of the default set, the first-word stream patch) are decided inside that
process by code defaults, so the three surfaces resolve the same lane as long
as none of them passes one of the engine's switches. This file holds that: no
launch environment, launch command, pack stamp or app source names a switch
of ``mtplx/engine/switches.py``, and with none set the defaults are the
proven set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
from test_env_flag_parsing import _flash_next_fixed_m4_config, _flash_next_quantization

from mtplx import launch_lane as ll
from mtplx.cli import main
from mtplx.engine import runtime as engine_runtime
from mtplx.engine import switches
from mtplx.kernels import launch_cuts

ROOT = Path(__file__).resolve().parents[1]
APP_SOURCES = ROOT / "apps" / "MTPLXApp" / "Sources"
APP_FIXTURE = ROOT / "apps" / "MTPLXApp" / "Tests" / "Fixtures" / "launch_lane_matrix.json"


def _names_in(value) -> set[str]:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return {name for name in switches.NAMES if name in text}


@pytest.fixture()
def unset(monkeypatch):
    for name in switches.NAMES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.mark.parametrize("entry_point", ll.ENTRY_POINTS)
@pytest.mark.parametrize("client", ll.CLIENTS)
def test_no_launch_lane_sets_an_engine_switch(client, entry_point):
    for seat_gib in ll.SEATS_GIB:
        lane = ll.resolve_launch_lane(
            client=client, family="qwen4_exp", memory_bytes=seat_gib * ll.GIB,
            entry_point=entry_point,
        )
        assert _names_in(lane) == set(), (client, entry_point, seat_gib)
    assert _names_in(ll.cli_start_defaults(client)) == set()


def test_the_app_names_no_engine_switch():
    assert _names_in(APP_FIXTURE.read_text(encoding="utf-8")) == set()
    sources = list(APP_SOURCES.rglob("*.swift"))
    assert len(sources) > 50
    for path in sources:
        assert _names_in(path.read_text(encoding="utf-8")) == set(), path.name


@pytest.mark.parametrize("client", ["opencode", "hermes", "pi"])
def test_start_passes_no_engine_switch(client, monkeypatch, tmp_path, capsys):
    from mtplx.commands import public

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MTPLX_OPENCODE_CONFIG", str(tmp_path / "opencode.json"))
    monkeypatch.setenv("MTPLX_OPENCODE_DESKTOP_SETTINGS_STORE", str(tmp_path / "d.dat"))
    monkeypatch.setattr(
        public, "_detect_total_ram_bytes_for_opencode_defaults", lambda: 128 * ll.GIB
    )
    code = main(["start", client, "--dry-run", "--json", "--model", "models/example", "--yes"])
    out = capsys.readouterr().out
    assert code == 0 and json.loads(out)
    assert _names_in(out) == set()


@pytest.mark.parametrize("stage3", [True, False], ids=["optimized_speed", "bare_speed"])
def test_the_server_stamps_no_engine_switch_for_a_flash_next_pack(stage3, unset, tmp_path):
    from mtplx.server.openai import _server_runtime_env_overrides

    model = tmp_path / "flash-next"
    model.mkdir()
    config = _flash_next_fixed_m4_config()
    config["quantization"] = _flash_next_quantization(
        lm_head_bits=8 if stage3 else 4, stage3=stage3
    )
    (model / "config.json").write_text(json.dumps(config))
    args = argparse.Namespace(
        model=str(model), verify_strategy="batched", generation_mode="mtp",
        scheduler_mode="serial",
    )
    overrides = _server_runtime_env_overrides(args, {})
    # The lane the engine's site lives in is on for both default packs ...
    assert overrides["MTPLX_QWEN4_FIXED_M4_VERIFY"] == "1"
    assert overrides["MTPLX_COMPILED_VERIFY"] == "1"
    # ... and nothing the server stamps touches engine rollback switches other than
    # the intentional compiled copy-window fast lane stamped by family_settings.
    assert set(overrides) & switches.NAMES <= {"MTPLX_FIXED_M4_COPY_WINDOWS"}


def test_with_nothing_set_the_proven_set_is_what_runs(unset):
    assert switches.set_now() == {}
    assert engine_runtime.mode() == "auto"
    assert (
        engine_runtime.DEFAULT_DISPATCH, engine_runtime.DEFAULT_BARRIERS,
        engine_runtime.DEFAULT_SPLIT,
    ) == ("hybrid", "minimal", 256)
    launch_cuts.load_all()
    # Four more register only when a model loads on a Mac that needs them, which an earlier file may have done.
    at_load = {"one_read_rows", "prompt_attention", "prompt_rows", "prompt_seen"}
    assert {name for name in launch_cuts.CUTS if launch_cuts.requested(name)} - at_load == {
        "decode_widths", "dense_causal_attention", "dense_down_residual", "dense_gate_up", "dense_kv_trim", "dense_recurrent_rows",
        "dense_residual_norm", "dense_tape_commit", "exact_draft_step", "exact_proposal_chain",
        "expert_block", "gdn_commit", "gdn_qkv_view", "gdn_rows", "hc_down_split", "hc_mixer_row",
        "hc_read_widths", "hc_v3_pending", "moe_draft_row", "moe_one_row", "moe_shared", "qsa_block_topk",
        "qsa_epilogue", "qsa_epilogue_row", "qsa_idx_f32", "qsa_pooled_inplace", "qsa_q_heads",
        "qsa_rows_attend", "qsa_select_widths", "ranked_draft_read", "recurrent_projections",
        "moe_prefill_combine", "draft_expert_block", "packed_verify_attention",
        "compact_draft_vocabulary", "compact_draft_weights", "sampled_draft_chain",
        "one_read_group", "packed_products", "plain_mixers", "wide_experts", "wide_products",
    }
    # The cuts outside the default set have no real-pack row yet: named only.
    for name in ("topk_select", "qsa_draft_rows"):
        assert name in launch_cuts.CUTS and not launch_cuts.requested(name)

    from mtplx.server.openai import _ThinkingContentStreamSplitter as Splitter

    # First word: reasoning text flows at once unless a marker may be arriving.
    assert Splitter._thinking_emit_len("The user wants", 32) == len("The user wants")
    assert Splitter._thinking_emit_len("so the answer is </thi", 32) == len("so the answer is ")
    unset.setenv("MTPLX_STREAM_REASONING_MARKER_HOLD", "0")
    assert Splitter._thinking_emit_len("The user wants", 32) == 0


def test_one_switch_reader_serves_the_dense_trunk_and_the_35b(unset):
    import inspect

    # One signature for every caller: the cut's name, nothing else.
    assert list(inspect.signature(launch_cuts.requested).parameters) == ["name"]
    # The dense trunk's compact vocabulary and sampled chain ride the same
    # default set and class B admission as the 35B's, so the switch moves both.
    for name in ("compact_draft_vocabulary", "sampled_draft_chain"):
        assert launch_cuts.ADMITTED_BEYOND_A[name] == "B" and launch_cuts.requested(name)
        unset.setenv(launch_cuts.ENV, "a,-" + name)
        assert not launch_cuts.requested(name)
        unset.delenv(launch_cuts.ENV)
    # A cell a measurement kept off serves only when the switch names the cut.
    unset.setenv(launch_cuts.ENV, "a")
    assert launch_cuts.requested("dense_causal_attention") and not launch_cuts.named("dense_causal_attention")
    unset.setenv(launch_cuts.ENV, "a,+dense_causal_attention")
    assert launch_cuts.named("dense_causal_attention")
    unset.setenv(launch_cuts.ENV, "off,dense_causal_attention")
    assert not launch_cuts.named("dense_causal_attention")


def test_the_engine_handle_takes_the_defaults(unset):
    if not engine_runtime.available():
        pytest.skip(f"no compiled module here: {engine_runtime.unavailable()}")
    info = engine_runtime.Engine(label="defaults").info()
    assert (info["dispatch"], info["barriers"], info["split"]) == ("hybrid", "minimal", 256)
    assert info["encode_early"] is False and info["spin_us"] == 0
