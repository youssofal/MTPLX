"""Targeted CPU/synthetic unit tests for W1-D binding, RAM pin guard, CLI parity, and forge defaults.

Zero 35B GPU model loads, zero live thermalforge calls, zero skipped gate tests.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest

from mtplx import launch_lane as ll
from mtplx import runtime as rt_mod
from mtplx.cli import build_parser
from mtplx.commands import forge_split_h32 as fsh
from mtplx.commands import public as public_cmd
from mtplx.kernels import launch_cuts, moe_grouped_verify, moe_rows
from mtplx.models import qwen4_exp

ROOT = Path(__file__).resolve().parents[1]
SWIFT_CMD_BUILDER = (
    ROOT
    / "apps"
    / "MTPLXApp"
    / "Sources"
    / "MTPLXAppCore"
    / "Services"
    / "MTPLXCommandBuilder.swift"
)
CALIB_SCRIPT = Path(
    "/Users/youssof/Projects/MTPLX-release/mtplx/outputs/"
    "v3-overnight-plan-20261207/scripts/collect_calib_64k_leakfree.py"
)
GIB = 1024**3


def _assert_no_live_thermalforge() -> None:
    assert os.environ.get("MTPLX_THERMALFORGE_FORBID_LIVE") == "1"


# ---------------------------------------------------------------------------
# 1. moe_rows.install_draft_layer standalone binding (no trunk _SERVED needed)
# ---------------------------------------------------------------------------


def test_moe_rows_install_draft_layer_binds_standalone_without_trunk_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """8-bit and mixed-bit trunks leave _SERVED empty; mtp.layers[0] must still prove & bind."""
    _assert_no_live_thermalforge()
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    launch_cuts.reset_for_tests()
    moe_rows.reset_state()
    try:
        assert moe_rows._SERVED == {}
        assert moe_rows.install_draft_layer(None) == {
            "cut": moe_rows.DRAFT_CUT,
            "bound": False,
            "reason": "no draft head layer",
        }

        empty_layer = SimpleNamespace(mlp=None)
        empty_rep = moe_rows.install_draft_layer(empty_layer)
        assert empty_rep["bound"] is False
        assert empty_rep["reason"] == "no draft head expert block"
        assert "trunk's one-row joined form" not in empty_rep["reason"]

        table_dtypes: list[Any] = []
        probed_seeds: list[int] = []
        import mtplx.qwen4_m4_stage3 as stage3

        monkeypatch.setattr(launch_cuts, "serves", lambda cut: cut == moe_rows.DRAFT_CUT)
        monkeypatch.setattr(stage3, "_validate_block_contract", lambda blk, index=0: "fake_pack")
        monkeypatch.setattr(moe_rows._shared, "geometry_of", lambda blk, layer=None: "fake_geom")
        monkeypatch.setattr(moe_rows._shared, "_contract", lambda blk: None)
        monkeypatch.setattr(moe_rows, "_joined_reason", lambda blk: None)
        monkeypatch.setattr(moe_rows, "_joined_down_reason", lambda blk: None)
        monkeypatch.setattr(
            moe_rows,
            "_ensure_tables_ready",
            lambda dtype=mx.bfloat16: table_dtypes.append(dtype) or None,
        )
        monkeypatch.setattr(
            moe_rows,
            "_draft_case",
            lambda blk, seed, geom=None: probed_seeds.append(int(seed)) or None,
        )

        for stream_dt in (mx.bfloat16, mx.float16):
            table_dtypes.clear()
            probed_seeds.clear()
            fake_mlp = SimpleNamespace(
                shared_expert=SimpleNamespace(gu_scales=mx.zeros((1,), dtype=stream_dt))
            )
            layer = SimpleNamespace(mlp=fake_mlp)
            rep = moe_rows.install_draft_layer(layer)
            assert rep == {"cut": moe_rows.DRAFT_CUT, "bound": True, "reason": None}
            assert getattr(layer, moe_rows._DRAFT_ATTR) == "joined"
            assert table_dtypes == [stream_dt]
            assert probed_seeds == [8901, 8902, 8903]
            assert moe_rows._SERVED == {}
    finally:
        launch_cuts.reset_for_tests()
        moe_rows.reset_state()


def test_moe_rows_ensure_tables_ready_caches_and_resets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moe_rows.reset_state()
    checked: list[Any] = []
    materialized: list[tuple[str, Any]] = []
    monkeypatch.setattr(moe_rows, "_tables_check", lambda dt: checked.append(dt) or None)
    monkeypatch.setattr(
        moe_rows,
        "_tables",
        lambda ctx, dt: materialized.append((ctx, dt)) or (None, None),
    )
    try:
        assert moe_rows._ensure_tables_ready(mx.bfloat16) is None
        assert moe_rows._ensure_tables_ready(mx.bfloat16) is None
        assert checked == [mx.bfloat16]
        assert materialized == [
            (launch_cuts.EAGER_PLAIN, mx.bfloat16),
            (launch_cuts.EAGER_PLAIN, mx.bfloat16),
        ]
        moe_rows.reset_state()
        assert moe_rows._ensure_tables_ready(mx.bfloat16) is None
        assert checked == [mx.bfloat16, mx.bfloat16]
    finally:
        moe_rows.reset_state()


# ---------------------------------------------------------------------------
# 2. qwen4_exp M=1 moe_grouped_verify gate & _supports_deferred_combine flag
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows,expect_grouped", [(1, True), (4, True), (16, True), (17, False)])
@pytest.mark.parametrize("defer_combine", [False, True])
def test_qwen4_decoder_layer_routes_m1_through_m16_to_moe_grouped_verify(
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    expect_grouped: bool,
    defer_combine: bool,
) -> None:
    layer = qwen4_exp.DecoderLayer.__new__(qwen4_exp.DecoderLayer)
    # Initialize minimal nn.Module dict via object.__setattr__ so __contains__ works
    qwen4_exp.nn.Module.__init__(layer)
    hidden_dim = 8
    hc = 4
    layer.is_linear = False
    layer.attn_hyper_connection = lambda h, pending=None: (
        mx.zeros((1, rows, hidden_dim), dtype=mx.bfloat16),
        h,
        mx.ones((1, rows, hc), dtype=mx.bfloat16),
    )
    layer.self_attn = lambda mixed, cache: mixed
    layer.mlp_hyper_connection = lambda hyper, pending=None: (
        mx.ones((1, rows, hidden_dim), dtype=mx.bfloat16),
        hyper,
        mx.ones((1, rows, hc), dtype=mx.bfloat16),
    )
    fallback_calls: list[int] = []
    grouped_calls: list[tuple[int, bool]] = []

    class _FakeMLP:
        _mtplx_moe_grouped_verify = True
        _mtplx_moe_grouped_down_mode = "auto"

        def __call__(self, x: mx.array) -> mx.array:
            fallback_calls.append(int(x.shape[1]))
            return x * 2.0

    layer.mlp = _FakeMLP()
    monkeypatch.setattr(moe_grouped_verify, "serves", lambda mlp, r, dt: True)

    def _fake_forward(mlp: Any, mixed: mx.array, hyper: Any = None, inject: Any = None, *, down_mode: str = "auto"):
        grouped_calls.append((int(mixed.shape[1]), hyper is None))
        if hyper is None:
            return mixed * 3.0
        return hyper + 1.0

    monkeypatch.setattr(moe_grouped_verify, "forward", _fake_forward)

    h_in = mx.zeros((1, rows, hc * hidden_dim), dtype=mx.bfloat16)
    out = layer(
        h_in,
        input_ids=None,
        ssm_mask=None,
        cache=None,
        defer_combine=defer_combine,
    )
    if expect_grouped:
        assert grouped_calls == [(rows, defer_combine)]
        assert fallback_calls == []
    else:
        assert grouped_calls == []
        assert fallback_calls == [rows]
    if defer_combine:
        assert isinstance(out, tuple) and len(out) == 2


def test_qwen4_supports_deferred_combine_capability_flag() -> None:
    assert qwen4_exp.DecoderLayer._supports_deferred_combine is True

    base = qwen4_exp.DecoderLayer.__new__(qwen4_exp.DecoderLayer)
    assert qwen4_exp._layer_supports_deferred_combine(base) is True

    base_disabled = qwen4_exp.DecoderLayer.__new__(qwen4_exp.DecoderLayer)
    base_disabled._supports_deferred_combine = False
    assert qwen4_exp._layer_supports_deferred_combine(base_disabled) is False

    class _ForwardingSub(qwen4_exp.DecoderLayer):
        def __call__(
            self,
            hidden,
            *,
            input_ids,
            ssm_mask,
            cache,
            tap_prev_out=None,
            pending=None,
            defer_combine: bool = False,
        ):
            return hidden

    class _KwargsSub(qwen4_exp.DecoderLayer):
        def __call__(self, hidden, **kwargs):
            return hidden

    class _LegacySub(qwen4_exp.DecoderLayer):
        def __call__(self, hidden, *, input_ids, ssm_mask, cache, tap_prev_out=None):
            return hidden

    class _DuckSupported:
        _supports_deferred_combine = True

        def __call__(self, hidden, *, pending=None, defer_combine: bool = False):
            return hidden

    class _PlainObject:
        def __call__(self, hidden, *, pending=None, defer_combine: bool = False):
            return hidden

    assert qwen4_exp._layer_supports_deferred_combine(_ForwardingSub.__new__(_ForwardingSub)) is True
    assert qwen4_exp._layer_supports_deferred_combine(_KwargsSub.__new__(_KwargsSub)) is True
    assert qwen4_exp._layer_supports_deferred_combine(_LegacySub.__new__(_LegacySub)) is False
    assert qwen4_exp._layer_supports_deferred_combine(_DuckSupported()) is True
    assert qwen4_exp._layer_supports_deferred_combine(_PlainObject()) is False
    assert qwen4_exp._layer_supports_deferred_combine(None) is False

    src = (ROOT / "mtplx" / "models" / "qwen4_exp.py").read_text(encoding="utf-8")
    assert "type(layer) is DecoderLayer" not in src
    assert "type(layer) is not DecoderLayer" not in src
    assert "type(next_layer) is DecoderLayer" not in src


# ---------------------------------------------------------------------------
# 3. runtime.py default moe_grouped_verify install & pin_metadata_enabled guard
# ---------------------------------------------------------------------------


def _fake_qwen4_runtime(num_layers: int, *, moe: bool = True) -> SimpleNamespace:
    layers = [
        SimpleNamespace(mlp=SimpleNamespace(switch_mlp=object()) if moe else SimpleNamespace())
        for _ in range(num_layers)
    ]
    text_m = SimpleNamespace(model=SimpleNamespace(layers=layers), mtp=None)
    return SimpleNamespace(model=SimpleNamespace(language_model=text_m))


def test_runtime_installs_moe_grouped_verify_without_env_and_warns_on_decline(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv("MTPLX_QWEN4_MOE_COALESCED", raising=False)
    monkeypatch.delenv("MTPLX_QWEN4_MOE_COALESCED_DOWN", raising=False)

    calls: list[tuple[int, tuple[int, ...], str]] = []
    draft_calls: list[Any] = []
    import mtplx.qwen4_m4_stage3 as stage3

    def _fake_install(layers, *, rows=(4,), down_mode="auto"):
        calls.append((len(layers), tuple(rows), str(down_mode)))
        return {
            "cut": "moe_grouped_verify",
            "layers": len(layers),
            "bound": len(layers) - 1,
            "rows": tuple(rows),
            "down_mode": down_mode,
            "declined": {"router_not_quantized": 1},
        }

    monkeypatch.setattr(moe_grouped_verify, "install", _fake_install)
    monkeypatch.setattr(
        stage3,
        "install_draft_row_layer",
        lambda text_m: draft_calls.append(text_m) or {"bound": True},
    )

    rt = _fake_qwen4_runtime(4, moe=True)
    with caplog.at_level(logging.WARNING, logger="mtplx.runtime"):
        rep = rt_mod._install_qwen4_moe_grouped_verify(rt)

    assert rep is not None and rep["bound"] == 3 and rep["layers"] == 4
    assert calls == [(4, tuple(range(1, 17)), "auto")]
    assert len(draft_calls) == 1
    captured = capsys.readouterr()
    assert "WARNING: moe_grouped_verify declined binding on 1/4 Qwen4 MoE layer(s)" in captured.err
    assert "router_not_quantized" in captured.err
    assert any("declined binding on 1/4" in rec.message for rec in caplog.records)

    # Dense Qwen4 model must not invoke moe_grouped_verify.install or warn
    calls.clear()
    draft_calls.clear()
    dense_rt = _fake_qwen4_runtime(4, moe=False)
    assert rt_mod._install_qwen4_moe_grouped_verify(dense_rt) is None
    assert calls == [] and draft_calls == []
    assert capsys.readouterr().err == ""

    # Explicit opt-out via MTPLX_QWEN4_MOE_COALESCED=0 skips install
    monkeypatch.setenv("MTPLX_QWEN4_MOE_COALESCED", "0")
    assert rt_mod._install_qwen4_moe_grouped_verify(_fake_qwen4_runtime(4, moe=True)) is None
    assert calls == []


@pytest.mark.parametrize(
    ("ram_gib", "expected"),
    [(8, False), (16, False), (24, False), (32, False), (36, True), (48, True), (64, True), (128, True)],
)
def test_pin_metadata_enabled_auto_off_on_small_macs(
    monkeypatch: pytest.MonkeyPatch,
    ram_gib: int,
    expected: bool,
) -> None:
    monkeypatch.delenv("MTPLX_PLE_PIN_META", raising=False)
    monkeypatch.setattr(rt_mod, "_detect_total_system_memory_bytes", lambda: ram_gib * GIB)
    assert rt_mod.pin_metadata_enabled() is expected


def test_pin_metadata_enabled_respects_explicit_env_and_load_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mtplx import ple_row_gather

    monkeypatch.delenv("MTPLX_PLE_PIN_META", raising=False)
    assert rt_mod._apply_small_mac_ple_pin_default(32 * GIB) is False
    assert os.environ.get("MTPLX_PLE_PIN_META") == "0"
    assert ple_row_gather.pin_metadata_enabled() is False

    # Explicit override = 1 wins even on 16 GiB Mac
    monkeypatch.setenv("MTPLX_PLE_PIN_META", "1")
    assert rt_mod.pin_metadata_enabled(16 * GIB) is True
    assert rt_mod._apply_small_mac_ple_pin_default(16 * GIB) is True
    assert os.environ.get("MTPLX_PLE_PIN_META") == "1"

    # Explicit override = 0 wins even on 128 GiB Mac
    monkeypatch.setenv("MTPLX_PLE_PIN_META", "0")
    assert rt_mod.pin_metadata_enabled(128 * GIB) is False

    # Large Mac (> 32 GiB) leaves env unset and enabled
    monkeypatch.delenv("MTPLX_PLE_PIN_META", raising=False)
    assert rt_mod._apply_small_mac_ple_pin_default(64 * GIB) is True
    assert "MTPLX_PLE_PIN_META" not in os.environ


# ---------------------------------------------------------------------------
# 4. CLI & 3-surface parity (cli.py, launch_lane.py, public.py)
# ---------------------------------------------------------------------------


def test_cli_ask_run_chat_bench_do_not_hardcode_stale_06_or_depth_3() -> None:
    parser = build_parser()
    ask_ns = parser.parse_args(["ask", "hello"])
    run_ns = parser.parse_args(["run", "hello"])
    chat_ns = parser.parse_args(["chat", "--prompt", "hello"])
    bench_ns = parser.parse_args(["bench", "run"])

    for ns in (ask_ns, run_ns, chat_ns):
        assert ns.temperature is None
        assert ns.top_p is None
        assert ns.top_k is None
        assert ns.depth is None
    assert bench_ns.temperature is None
    assert bench_ns.top_p is None
    assert bench_ns.top_k is None

    # Explicit flags still parse verbatim
    explicit = parser.parse_args(["run", "hello", "--temperature", "0.7", "--depth", "4"])
    assert explicit.temperature == 0.7
    assert explicit.depth == 4

    # _validate_public_depth accepts None and rejects 0
    assert public_cmd._validate_public_depth(run_ns, printer=lambda _line: None) is None
    bad_ns = argparse.Namespace(depth=0)
    assert public_cmd._validate_public_depth(bad_ns, printer=lambda _line: None) == 2


def test_public_resolves_family_native_sampler_and_depth_for_qwen4(tmp_path: Path) -> None:
    qwen4_moe_ref = "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
    qwen4_insp = {
        "model_dir": "/models/Qwen4-35B-A3B-MTPLX-Optimized-Speed",
        "model_type": "qwen4_moe",
        "text_config": {"model_type": "qwen4_moe_text", "num_experts": 256},
        "compatibility": {"backend_id": "qwen4_exp"},
    }
    ns = build_parser().parse_args(["run", "hello", "--model", qwen4_moe_ref])
    ns._cli_flags = set()
    public_cmd._apply_backend_serve_defaults(ns, qwen4_insp)
    assert (ns.temperature, ns.top_p, ns.top_k) == (1.0, 0.95, 20)
    assert ns.depth == 2

    bench_ns = build_parser().parse_args(["bench", "run", "--model", qwen4_moe_ref])
    assert public_cmd._resolve_family_sampler_values(
        bench_ns, inspection=qwen4_insp, model_ref=qwen4_moe_ref
    ) == (1.0, 0.95, 20)

    tune_cfg = public_cmd._tune_settings(bench_ns, model=qwen4_moe_ref, depths=[1, 2, 3])
    assert (tune_cfg["temperature"], tune_cfg["top_p"], tune_cfg["top_k"]) == (1.0, 0.95, 20)

    direct_cmd = public_cmd._direct_http_bench_command(
        bench_ns,
        model=qwen4_moe_ref,
        suite="flappy",
        run_id="r1",
        output_dir=tmp_path / "direct-check",
        seed=42,
    )
    assert direct_cmd[direct_cmd.index("--temperature") + 1] == "1.0"
    assert direct_cmd[direct_cmd.index("--top-p") + 1] == "0.95"
    assert direct_cmd[direct_cmd.index("--top-k") + 1] == "20"
    assert direct_cmd[direct_cmd.index("--depth") + 1] == "2"

    # Qwen 3.6 keeps 0.6 / 0.95 / 20
    qwen36_ref = "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed"
    qwen36_ns = build_parser().parse_args(["bench", "run", "--model", qwen36_ref])
    assert public_cmd._resolve_family_sampler_values(qwen36_ns, model_ref=qwen36_ref) == (
        0.6,
        0.95,
        20,
    )

    # Explicit T=0.0 is never overwritten
    greedy_ns = build_parser().parse_args(
        ["bench", "run", "--model", qwen4_moe_ref, "--temperature", "0.0"]
    )
    assert public_cmd._resolve_family_sampler_values(
        greedy_ns, inspection=qwen4_insp, model_ref=qwen4_moe_ref
    ) == (0.0, 0.95, 20)


@pytest.mark.parametrize("mode", ["default", "smart", "max", "overdrive"])
def test_fan_mode_overdrive_supported_and_idempotent(mode: str) -> None:
    parser = build_parser()
    for argv in (
        ["serve", "--fan-mode", mode],
        ["start", "pi", "--fan-mode", mode],
        ["run", "hi", "--fan-mode", mode],
        ["ask", "hi", "--fan-mode", mode],
        ["chat", "--prompt", "hi", "--fan-mode", mode],
    ):
        ns = parser.parse_args(argv)
        assert public_cmd._fan_mode_from_args(ns) == mode
        # Second call inside cmd_serve_public must stay idempotent
        assert public_cmd._fan_mode_from_args(ns) == mode
        assert ns.fan_mode == mode
        assert ns.max is (mode == "max")

    conflict = argparse.Namespace(fan_mode="overdrive", max=True)
    with pytest.raises(ValueError, match="--max cannot be combined"):
        public_cmd._fan_mode_from_args(conflict)


def test_public_consumes_app_preset_flags_before_popping_child_env() -> None:
    src = (ROOT / "mtplx" / "commands" / "public.py").read_text(encoding="utf-8")
    apply_idx = src.index("apply_cohort_serve_defaults(args, runtime_model")
    pop_idx = src.index('child_env_base.pop("MTPLX_APP_PRESET_FLAGS", None)')
    assert apply_idx < pop_idx


def test_launch_lane_matches_swift_builder_and_qwen4_moe_depth_2() -> None:
    pairs = (
        ("chat", "chat"),
        ("pi", "pi"),
        ("hermes", "hermes"),
        ("openCode", "opencode"),
        ("claudeCode", "claude-code"),
        ("codex", "codex"),
    )
    swift_src = SWIFT_CMD_BUILDER.read_text(encoding="utf-8")
    fn_start = swift_src.index("static func preset(")
    preset_body = swift_src[fn_start:]

    for swift_case, py_client in pairs:
        m = re.search(rf"case\s+[^\n:]*\.{re.escape(swift_case)}\b[^\n:]*:", preset_body)
        assert m is not None, f"missing Swift case .{swift_case}"
        nxt = re.search(r"\n\s*case\s+\.", preset_body[m.end() :])
        blk = preset_body[m.start() : (m.end() + nxt.start() if nxt else len(preset_body))]

        def _field(name: str) -> str | None:
            fm = re.search(rf"\b{name}\s*:\s*(\"[^\"]+\"|TargetPreset\.[A-Za-z0-9_]+)", blk)
            if not fm:
                return None
            raw = fm.group(1)
            if raw == "TargetPreset.piSchedulerMode":
                return ll.PI_SCHEDULER_MODE
            if raw == "TargetPreset.piBatchingPreset":
                return ll.PI_BATCHING_PRESET
            return raw.strip('"')

        lanes = [
            ll.resolve_launch_lane(
                client=py_client,
                family="qwen4_moe",
                memory_bytes=128 * GIB,
                entry_point=ep,
            )
            for ep in ll.ENTRY_POINTS
        ]
        for lane in lanes:
            ch = lane["choices"]
            assert ch["scheduler_mode"]["value"] == _field("schedulerMode")
            assert ch["batching_preset"]["value"] == _field("batchingPreset")
            assert ch["ssd_session_cache"]["value"] == _field("ssdSessionCache")
            assert ch["depth"]["value"] == 2
            assert ch["depth"]["source"] == "family"
            assert ch["adaptive_policy"]["value"] == "none"
            assert ch["temperature"]["value"] is None
        assert ll.comparable_lane(lanes[0]) == ll.comparable_lane(lanes[1]) == ll.comparable_lane(lanes[2])

    hermes_lane = ll.resolve_launch_lane(
        client="hermes", family="qwen4_moe", memory_bytes=128 * GIB, entry_point="start"
    )
    assert hermes_lane["choices"]["preserve_thinking"]["value"] == "auto"
    assert ll.cli_start_defaults("hermes")["preserve_thinking"] == "auto"

    # launch_lane remains pure Python without importing MLX
    out = subprocess.check_output(
        [sys.executable, "-c", "import sys, mtplx.launch_lane; print('mlx' in sys.modules)"],
        cwd=str(ROOT),
        text=True,
    ).strip()
    assert out == "False"


# ---------------------------------------------------------------------------
# 5. forge_split_h32.py defaults (mhc_bf16=True, ple_bf16=True, routers 8b/g64)
# ---------------------------------------------------------------------------


def test_forge_split_h32_defaults_preserve_hc_ple_bf16_and_quantize_routers_8b_g64() -> None:
    cfg = fsh.V5SplitH32Config()
    assert cfg.mhc_bf16 is True
    assert cfg.ple_bf16 is True
    assert "mlp.gate" not in fsh._BF16_KEEP_SUFFIXES
    assert "shared_expert_gate" not in fsh._BF16_KEEP_SUFFIXES

    for bf16_path in (
        "language_model.model.layers.0.attn_hyper_connection.input_mix_weight_down",
        "language_model.model.layers.0.attn_hyper_connection.input_mix_weight_up",
        "language_model.model.layers.0.mlp_hyper_connection.input_mix_weight_down",
        "language_model.model.layers.0.mlp_hyper_connection.input_mix_weight_up",
        "language_model.model.hyper_connection_mixer.input_mix_weight_down",
        "language_model.model.layers.1.ple.key_proj",
        "language_model.model.layers.1.ple.value_proj",
        "language_model.model.layers.0.attn_hyper_connection.block_inject_weight",
        "language_model.model.layers.0.linear_attn.in_proj_a",
        "language_model.model.layers.0.linear_attn.in_proj_b",
    ):
        assert fsh.module_policy(bf16_path, cfg)["kind"] == "bf16", bf16_path

    # Even with group_size=32 on routed experts, routers quantize to 8b/g64 affine
    for test_cfg in (cfg, fsh.V5SplitH32Config(group_size=32)):
        for router_path in (
            "language_model.model.layers.0.mlp.gate",
            "language_model.model.layers.0.mlp.shared_expert_gate",
        ):
            pol = fsh.module_policy(router_path, test_cfg)
            assert pol["kind"] == "affine"
            assert pol["bits"] == 8
            assert pol["group_size"] == 64
            assert pol["block_size"] == 0


# ---------------------------------------------------------------------------
# 6. Leak-free calibration collector overlap & guard helpers (CPU-only)
# ---------------------------------------------------------------------------


def test_calib_collector_forbidden_paths_and_16gram_detector() -> None:
    assert CALIB_SCRIPT.is_file(), f"missing {CALIB_SCRIPT}"
    spec = importlib.util.spec_from_file_location("collect_calib_64k_leakfree", CALIB_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for bad in (
        "/a/kld_stage3b/traces/bf16_own.tokens.json",
        "/a/kld_stage3b/human_prose_corpus.txt",
        "/a/traces_pi_v2_deepseek/ds_pi_128k_sql.tokens.json",
        "/a/deepseek_pi_sessions/session.jsonl",
        "/a/pi_traces/pi_128k_flappy_a.tokens.json",
        "/a/bowmasters.jsonl",
        "/a/mac_app.jsonl",
    ):
        with pytest.raises(RuntimeError, match="forbidden evaluation source path"):
            mod._assert_clean_source_path(Path(bad))

    eval_ids = list(range(100, 140))
    eval_digests = mod._token_ngram_digest_set(eval_ids, 16)
    clean_ids = list(range(500, 560))
    assert mod._exact_token_ngram_overlaps(clean_ids, [("t", eval_ids)], eval_digests, 16) == []

    leaky_ids = list(range(500, 510)) + list(range(110, 126)) + list(range(600, 610))
    hits = mod._exact_token_ngram_overlaps(leaky_ids, [("t", eval_ids)], eval_digests, 16)
    assert len(hits) == 1 and hits[0]["eval_pos"] == 10

    eval_words = [f"word{i}" for i in range(40)]
    eval_w_digests = mod._word_ngram_digest_set(eval_words, 16)
    assert mod._exact_word_ngram_overlaps([f"other{i}" for i in range(30)], [("t", eval_words)], eval_w_digests, 16) == []
    leaky_words = ["x", "y"] + eval_words[5:21] + ["z"]
    whits = mod._exact_word_ngram_overlaps(leaky_words, [("t", eval_words)], eval_w_digests, 16)
    assert len(whits) == 1 and whits[0]["eval_word_pos"] == 5
