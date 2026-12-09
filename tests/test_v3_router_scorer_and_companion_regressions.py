"""Regression tests closing all 8 Round 3 adversarial review findings (5 P0, 3 P1)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _cpu_and_forbid_live(monkeypatch: pytest.MonkeyPatch):
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv("MTPLX_THERMALFORGE_FORBID_LIVE", "1")
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _load_score_table():
    spec = importlib.util.spec_from_file_location("score_table", ROOT / "scripts" / "score_table.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["score_table"] = mod
    spec.loader.exec_module(mod)
    return mod


def _base_row(**overrides):
    rec = {
        "run_id": "cand-r3",
        "arm": "cand_r3",
        "group": "qwen4-35b|lossless|product",
        "engine": "mtplx-v3",
        "role": "candidate",
        "model": "qwen4-35b",
        "mode": "lossless",
        "tier": "product",
        "sampler": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
        "thermal_pressure": "nominal",
        "thermal_pressure_end": "nominal",
        "die_temp_c": 52.0,
        "timestamp_utc": "2026-12-07T10:00:00Z",
        "wall_s": 40.0,
        "decode_tok_s": 150.0,
        "prefill_tok_s": 5000.0,
        "ttft_ms": 200.0,
        "gpu_util_pct": 95.0,
        "mem_bw_gbs": 420.0,
        "mem_bw_pct": 80.0,
        "energy_j_per_tok": 0.25,
        "power_w": 38.0,
        "metal_dispatches_per_round": 782,
        "metal_cbs_per_round": 3,
        "gpu_ms_per_launch": 0.02,
        "python_overhead_ms_per_round": 0.1,
        "peak_ram_gb": 34.0,
        "max_kv_tokens": 131072,
        "mean_kl_vs_bf16": 0.0345,
        "accept_pct": 65.0,
        "prefill_native_steps": 4,
        "prefill_total_steps": 4,
        "draft_native_rounds": 99,
        "draft_total_rounds": 100,
        "verify_native_rounds": 99,
        "verify_total_rounds": 100,
        "decline_counters": {},
    }
    rec.update(overrides)
    return rec


def test_r3_p0_1_grouped_router_compiles_on_metal_3_1_with_constant_gate_scales():
    from mtplx.kernels import moe_grouped_verify as mgv

    captured = []
    orig = mx.fast.metal_kernel

    def cap(*a, **kw):
        captured.append((
            kw.get("name", a[0] if a else "k"),
            kw.get("input_names", a[1] if len(a) > 1 else []),
            kw.get("output_names", a[2] if len(a) > 2 else []),
            kw.get("header", ""),
            kw.get("source", a[3] if len(a) > 3 else ""),
        ))
        return orig(*a, **kw)

    mx.fast.metal_kernel = cap
    try:
        for fn in (mgv._route_logits_kernel, mgv._route_logits_shared_kernel):
            if hasattr(fn, "cache_clear"):
                fn.cache_clear()
        for dt in (mx.float16, mx.bfloat16):
            mgv._route_logits_kernel(2048, 256, 4, 8, 64, True, 8, 64, dt)
            mgv._route_logits_kernel(2048, 256, 4, 8, 64, False, 8, 64, dt)
            mgv._route_logits_shared_kernel(2048, 256, 512, 4, 8, 64, 8, 64, 8, 64, dt)
    finally:
        mx.fast.metal_kernel = orig

    assert len(captured) == 6
    for i, (name, ins, outs, hdr, src) in enumerate(captured):
        assert "[&]" not in src
        t_str = "half" if i < 3 else "bfloat"
        params = []
        for n in ins:
            if n in ("gate_scales", "gate_biases"):
                params.append(f"const constant {t_str}* {n}")
            elif "weight" in n or "weights" in n:
                params.append(f"const device uint* {n}")
            else:
                params.append(f"const device {t_str}* {n}")
        for n in outs:
            params.append(f"device {t_str}* {n}")
        params += [
            "uint3 thread_position_in_grid [[thread_position_in_grid]]",
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
            "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
            "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
            "uint3 threads_per_threadgroup [[threads_per_threadgroup]]",
        ]
        metal_src = f"#include <metal_stdlib>\nusing namespace metal;\n{hdr}\nkernel void k({', '.join(params)}) {{\n{src}\n}}\n"
        proc = subprocess.run(
            ["xcrun", "-sdk", "macosx", "metal", "-std=metal3.1", "-x", "metal", "-fsyntax-only", "-"],
            input=metal_src,
            text=True,
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0, f"{name} failed Metal 3.1: {proc.stderr}"


def test_r3_p0_3_unbound_singleton_stride_and_arange_rejected():
    from mtplx.engine.site import _bound_free_strides

    arr_bound = SimpleNamespace(buffer=1, shape=(2, 32), strides=(32, 1))
    arr_unbound_singleton = SimpleNamespace(buffer=99, shape=(1, 32), strides=(64, 1))
    ir = SimpleNamespace(inputs=[arr_bound, arr_unbound_singleton], outputs=[])
    assert _bound_free_strides(ir, {1}) == set()
    assert _bound_free_strides(ir, {99}) == {64}


def test_r3_p0_4_native_rounds_prefers_stage_counters_and_warmup_keeps_require_draft():
    from mtplx.server import openai as srv

    stats = {
        "generation_mode": "mtp",
        "verify_calls": 245,
        "verify_native_rounds": 245,
        "verify_total_rounds": 245,
        "draft_native_rounds": 240,
        "draft_total_rounds": 240,
        "graphbank": {"compiled_verify": {"native_engine": {"native": 5, "fallback": {}}}},
    }
    nr = srv._native_rounds(stats)
    assert nr["native"] == 245
    assert nr["mlx"] == 0
    assert nr["native_share"] == pytest.approx(1.0)

    # Caller require_draft=True must NOT seal when execution falls back to mode="off" w/ 0 drafts.
    gen_ar_fallback = {
        "stats": {
            "generation_mode": "off",
            "verify_calls": 4,
            "verify_native_rounds": 4,
            "verify_total_rounds": 4,
            "draft_native_rounds": 0,
            "draft_total_rounds": 0,
        }
    }
    sealed, _cnt, _dis = srv._warmup_native_rounds(gen_ar_fallback, require_draft=True)
    assert sealed is False


def test_r3_p0_5_cross_drafter_sites_and_capped_unproven_short_window_void():
    st = _load_score_table()

    # Cross-drafter site attribution must NOT exempt the other drafter.
    r_cross1 = st.parse_receipt(
        _base_row(
            decline_counters={"qwen4_draft_non_native": 1},
            sites={"block_draft.round": {"fallback": {"recording": 2}}},
        ),
        "c1.json",
        native_floor_pct=95.0,
        require_uncapped=False,
    )
    assert r_cross1.is_void()

    r_cross2 = st.parse_receipt(
        _base_row(
            decline_counters={"block_draft_propose_compiled": 1},
            sites={"qwen4.round": {"fallback": {"recording": 2}}},
        ),
        "c2.json",
        native_floor_pct=95.0,
        require_uncapped=False,
    )
    assert r_cross2.is_void()

    # Capped ladder row hitting finish_reason="length" WITHOUT positive tail evidence voids.
    r_cap = st.parse_receipt(
        _base_row(
            tier="ladder",
            max_tokens=1024,
            output_tokens=1024,
            finish_reason="length",
            decline_counters={"fixed_m4_short_window": 1},
        ),
        "cap.json",
        native_floor_pct=95.0,
        require_uncapped=False,
    )
    assert r_cap.is_void()


def test_r3_p0_6_nullable_prefill_native_steps_consistent():
    from mtplx.engine.contracts import RuntimeReceipt
    from mtplx.server import openai as srv

    rr = RuntimeReceipt(engine_active=True, prefill_total_steps=5)
    assert rr.prefill_native_steps is None
    assert rr.prefill_native_pct is None

    rr_srv = srv.build_runtime_receipt(stats={"prefill_total_steps": 5})
    assert rr_srv.prefill_native_steps is None
    assert rr_srv.prefill_native_pct is None

    rr_zero = srv.build_runtime_receipt(stats={"prefill_native_steps": 0, "prefill_total_steps": 5})
    assert rr_zero.prefill_native_steps == 0
    assert rr_zero.prefill_native_pct == 0.0


def test_r3_p1_2_mode_change_handoff_does_not_restore_power_journal():
    from mtplx import overdrive as od

    gov = od.OverdriveGovernor(mode=od.OVERDRIVE_MODE_BALANCED, pin_max_fans=False)
    restored = []
    gov._power_mode.restore = lambda: restored.append("restored")  # type: ignore[method-assign]
    gov._hw_mutated = False
    gov._started = True
    gov.stop(reason="mode_change", preserve_max_fans=True)
    assert restored == []


def test_r3_p1_4_strict_companion_rejects_descendant_prerelease_and_wrong_model(tmp_path: Path):
    st = _load_score_table()
    for bad_tag in ("v2.13.3-1167-gc1fcdb2ac", "v2.13.3rc1"):
        row = st.parse_receipt(
            _base_row(
                run_id="base-36",
                group="qwen3.6-35b|lossless|product",
                role="prior_main",
                model="qwen3.6-35b",
                release_tag=bad_tag,
            ),
            "r.json",
            native_floor_pct=95.0,
            require_uncapped=False,
        )
        assert not st._is_v2_13_3_baseline_row(row), bad_tag

    ok_row = st.parse_receipt(
        _base_row(
            run_id="base-36",
            group="qwen3.6-35b|lossless|product",
            role="prior_main",
            model="qwen3.6-35b",
            release_tag="v2.13.3",
        ),
        "ok.json",
        native_floor_pct=95.0,
        require_uncapped=False,
    )
    assert st._is_v2_13_3_baseline_row(ok_row)

    gemma_disguised = st.parse_receipt(
        _base_row(
            run_id="base-gemma",
            group="qwen3_6-release-companion",
            role="prior_main",
            model="gemma-4-27b",
            release_tag="v2.13.3",
        ),
        "g.json",
        native_floor_pct=95.0,
        require_uncapped=False,
    )
    assert not st._is_qwen36_family_row(gemma_disguised)


def test_r3_p1_7_no_private_overnight_paths_in_tracked_w1d_test():
    text = (ROOT / "tests" / "test_w1d_binding_and_cli_parity.py").read_text(encoding="utf-8")
    assert "/Users/" "youssof/" not in text
    assert "v3-overnight-plan-20261207" not in text
