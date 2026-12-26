"""Pure-CPU regression tests for V3 LUT4 kernels, score-table receipts, and overdrive guards.

Covers P0-1, P0-2, P0-3, P0-4, P0-5, P0-6, P1-1, P1-2, P1-3, P1-4, P1-5, and P1-7.
Zero GPU / Metal execution, zero live thermalforge calls, zero private outputs/ paths,
and zero skipped tests.
"""

from __future__ import annotations

import importlib.util
import json
import os
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from mtplx import overdrive as overdrive_mod
from mtplx import thermal
from mtplx.engine import site as site_mod
from mtplx.engine.contracts import RuntimeReceipt
from mtplx.engine.ir import ArrayIR, BufferIR, ProgramIR, StepIR
from mtplx.kernels import gdn_recurrence_wide as wide_mod
from mtplx.kernels import prefill_moe_tiles as pmt
from mtplx.models import qwen4_exp as q4
from mtplx.server import openai as srv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_server_openai import _fake_state  # noqa: E402
import test_w2d_lut4_lm_kernels as w2d_tests  # noqa: E402

_G1_COPY = "g1_copybfloat16bfloat16"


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
    script_path = ROOT / "scripts" / "score_table.py"
    spec = importlib.util.spec_from_file_location("mtplx_score_table_v3_r2", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _step(
    name: str,
    bindings: list[tuple[int, int, int, str]],
    *,
    inline: list[tuple[int, bytes]] | None = None,
) -> StepIR:
    return StepIR(
        kernel=1,
        kernel_name=name,
        bindings=list(bindings),
        inline=list(inline or ()),
        dispatch=("threads", (4, 1, 1), (4, 1, 1)),
        barrier_before=False,
    )


def _make_ir(
    steps: list[StepIR],
    *,
    inputs: list[ArrayIR] | None = None,
    outputs: list[ArrayIR] | None = None,
) -> ProgramIR:
    buffers = [
        BufferIR(id=0, role="input", nbytes=256, index=0),
        BufferIR(id=1, role="input", nbytes=256, index=1),
        BufferIR(id=2, role="temp", nbytes=256),
        BufferIR(id=3, role="temp", nbytes=256),
        BufferIR(id=4, role="temp", nbytes=256),
    ]
    in_arrs = (
        inputs
        if inputs is not None
        else [
            ArrayIR(buffer=0, offset=0, shape=(1, 16), strides=(16, 1), dtype="bfloat16"),
            ArrayIR(buffer=1, offset=0, shape=(1, 16), strides=(16, 1), dtype="bfloat16"),
        ]
    )
    return ProgramIR(
        name="verify",
        buffers=buffers,
        steps=steps,
        inputs=in_arrs,
        outputs=list(outputs or ()),
    )


def _full_receipt(**overrides: Any) -> dict[str, Any]:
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
        "draft_native_rounds": 99,
        "draft_total_rounds": 100,
        "verify_native_rounds": 99,
        "verify_total_rounds": 100,
        "decline_counters": {},
    }
    rec.update(overrides)
    return rec


def _pack_gemm_params(k_val: int, *, m_val: int = 1, n_val: int = 64) -> bytes:
    """Pack a 72-byte GEMMParams struct (8 int32, 3 int64 batch strides, 3 int32, 4B pad)."""
    return struct.pack(
        "<8i3q3i4x",
        m_val,
        n_val,
        k_val,
        k_val,
        n_val,
        n_val,
        1,
        1,
        0,
        0,
        0,
        0,
        max(1, k_val // 32),
        1,
    )


# ---------------------------------------------------------------------------
# P0-1: LUT4 prefill dummy biases declared const constant compile offline
# ---------------------------------------------------------------------------


def test_r2_p0_1_lut4_prefill_constant_dummy_biases_compile_nax_and_simd() -> None:
    simd_src = w2d_tests._promote_dummy_biases_to_constant(
        pmt.prefill_moe_tiles_simd_standalone_metal(
            dtype=mx.bfloat16,
            scale_dtype=mx.float16,
            group_size=32,
            bits=4,
            kd=2048,
            nd=1024,
            ed=256,
            mapped=True,
            paired=True,
            lut4=True,
        ),
        "bfloat",
    )
    assert "const constant bfloat* biases [[buffer(3)]]" in simd_src
    assert "const constant bfloat* biases_u [[buffer(6)]]" in simd_src
    w2d_tests._compile_metal_offline(simd_src, std="metal3.1", label="r2_p0_1_simd_const")

    nax_src = w2d_tests._promote_dummy_biases_to_constant(
        pmt.prefill_moe_tiles_nax_standalone_metal(
            dtype=mx.float16,
            scale_dtype=mx.float16,
            group_size=32,
            bits=4,
            kd=2048,
            nd=1024,
            ed=256,
            mapped=True,
            paired=True,
            lut4=True,
            tiling=pmt.Plan(2, 2, 2, True, 32),
        ),
        "half",
    )
    assert "const constant half* biases [[buffer(3)]]" in nax_src
    assert "const constant half* biases_u [[buffer(6)]]" in nax_src
    w2d_tests._compile_metal_offline(nax_src, std="metal4.0", label="r2_p0_1_nax_const")

    # Negative check: stripping the if constexpr (!LUT4) guard must fail xcrun metal.
    take = "pack.b[c] = (up ? biases_u : biases) + n * (KD / GS);"
    guarded = f"if constexpr (!LUT4) {{\n            {take}\n        }}"
    assert guarded in simd_src
    with pytest.raises(AssertionError, match=r"cannot initialize.*const device|address space"):
        w2d_tests._compile_metal_offline(
            simd_src.replace(guarded, take, 1),
            std="metal3.1",
            label="r2_p0_1_simd_const_negative",
        )


# ---------------------------------------------------------------------------
# P0-2: Unfused Lut4SwitchLinear down_proj uses sorted pair row_map
# ---------------------------------------------------------------------------


def test_r2_p0_2_lut4_switch_linear_pair_shaped_and_token_broadcast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    k_dim = 64
    n_dim = 64
    assert k_dim % pmt.BK == 0 and n_dim % pmt.BN == 0
    layer = q4.Lut4SwitchLinear(
        input_dims=k_dim,
        output_dims=n_dim,
        num_experts=2,
        group_size=32,
        hadamard_block=0,
        lut4_weight=mx.zeros((2, n_dim, k_dim // 8), dtype=mx.uint32),
        scales=mx.ones((2, n_dim, k_dim // 32), dtype=mx.float16),
    )

    seen_row_maps: list[list[int]] = []

    def _cpu_down_stub(
        tokens,
        w,
        scales,
        biases,
        indices,
        *,
        group_size,
        bits,
        mode,
        row_map=None,
        signs=None,
        hadamard_block=0,
        sign_mode="pre",
    ):
        assert mode == "lut4_lm" and bits == 4 and biases is None
        assert row_map is not None
        seen_row_maps.append([int(v) for v in np.asarray(row_map).tolist()])
        out_2d = q4._lut4_indexed_mm_ref(
            tokens.reshape(-1, k_dim),
            w,
            scales,
            indices.reshape(-1),
            group_size=group_size,
            signs=signs,
            hadamard_block=hadamard_block,
            sign_mode=sign_mode,
            row_map=row_map,
        )
        return out_2d.reshape(int(indices.size), 1, n_dim)

    monkeypatch.setattr(q4, "_is_gpu_metal_context", lambda: True)
    monkeypatch.setattr(pmt, "down", _cpu_down_stub)

    # Exact counterexample: 1 token, 2 experts, zero activation + unit activation.
    # Nibble 0 = 0.12841796875, scale = 1.0, 64 * 0.12841796875 = 8.21875.
    x_pair = mx.stack(
        [mx.zeros((k_dim,), dtype=mx.float16), mx.ones((k_dim,), dtype=mx.float16)],
        axis=0,
    ).reshape(1, 1, 2, 1, k_dim)
    idx_fwd = mx.array([[[0, 1]]], dtype=mx.uint32)
    out_fwd = layer(x_pair, idx_fwd, sorted_indices=False)
    mx.eval(out_fwd)
    assert seen_row_maps[-1] == [0, 1]
    got_fwd = np.asarray(out_fwd.astype(mx.float32)).reshape(2, n_dim)[:, 0].tolist()
    assert got_fwd == pytest.approx([0.0, 8.21875], abs=1e-4)

    # Reversed expert assignment [1, 0]: sorted order must be [1, 0], unsort keeps [0.0, 8.21875].
    idx_rev = mx.array([[[1, 0]]], dtype=mx.uint32)
    out_rev = layer(x_pair, idx_rev, sorted_indices=False)
    mx.eval(out_rev)
    assert seen_row_maps[-1] == [1, 0]
    got_rev = np.asarray(out_rev.astype(mx.float32)).reshape(2, n_dim)[:, 0].tolist()
    assert got_rev == pytest.approx([0.0, 8.21875], abs=1e-4)

    # Token-shaped input (1 token row shared across 2 experts, e.g. gate/up_proj) keeps order // top_k.
    x_tok = mx.ones((1, 1, 1, 1, k_dim), dtype=mx.float16)
    out_tok = layer(x_tok, idx_fwd, sorted_indices=False)
    mx.eval(out_tok)
    assert seen_row_maps[-1] == [0, 0]
    got_tok = np.asarray(out_tok.astype(mx.float32)).reshape(2, n_dim)[:, 0].tolist()
    assert got_tok == pytest.approx([8.21875, 8.21875], abs=1e-4)


# ---------------------------------------------------------------------------
# P0-3: ReplaySite equal-length operand check & packed GEMMParams guard
# ---------------------------------------------------------------------------


def test_r2_p0_3_equal_length_operand_diff_and_gemm_params_k_rejected() -> None:
    in_a = [
        ArrayIR(buffer=0, offset=0, shape=(1, 16), strides=(32, 1), dtype="bfloat16"),
        ArrayIR(buffer=1, offset=0, shape=(1, 16), strides=(16, 1), dtype="bfloat16"),
    ]
    in_b = [
        ArrayIR(buffer=0, offset=0, shape=(1, 16), strides=(64, 1), dtype="bfloat16"),
        ArrayIR(buffer=1, offset=0, shape=(1, 16), strides=(16, 1), dtype="bfloat16"),
    ]

    # Probe 1: Equal launch count, input 0 -> input 1 alongside extent-1 stride 32 -> 64.
    for with_inline_diff in (False, True):
        inl_a = [(2, b"\x20\x00\x00\x00")] if with_inline_diff else []
        inl_b = [(2, b"\x40\x00\x00\x00")] if with_inline_diff else []
        ir_a = _make_ir([_step("k_op", [(0, 0, 0, "r"), (1, 4, 0, "w")], inline=inl_a)], inputs=in_a)
        ir_b = _make_ir([_step("k_op", [(0, 1, 0, "r"), (1, 4, 0, "w")], inline=inl_b)], inputs=in_b)
        for settle in (False, True):
            rs = site_mod.ReplaySite("qwen4.verify.r2_eq", settle_copies=settle)
            entry = site_mod._Entry("eq_diff_in")
            entry.ir = ir_a
            verdict = rs._one_program(entry, ir_b)  # never one program: held and recorded again, refused if it goes on
            assert verdict == "newer", f"settle={settle} inline={with_inline_diff} -> {verdict}"
            assert entry.checks_left == site_mod._REPEAT_CHECKS
            assert rs.counters["stability_not_comparable"] == 0

    # Probe 2: 72-byte GEMMParams.K changing 32 -> 64 alongside singleton stride 32 -> 64 + copy.
    gp_32 = _pack_gemm_params(32)
    gp_64 = _pack_gemm_params(64)
    assert len(gp_32) == 72 and len(gp_64) == 72
    for kname in ("steel_gemm_fused_nax_nn_bf16", "opaque_gemm_kernel"):
        ir_short = _make_ir(
            [_step(kname, [(0, 0, 0, "r"), (1, 4, 0, "w")], inline=[(2, gp_32)])],
            inputs=in_a,
        )
        ir_long = _make_ir(
            [
                _step(_G1_COPY, [(0, 0, 0, "r"), (1, 2, 0, "w")]),
                _step(kname, [(0, 2, 0, "r"), (1, 4, 0, "w")], inline=[(2, gp_64)]),
            ],
            inputs=in_b,
        )
        assert site_mod.copies_only(ir_short, ir_long) is False
        rs = site_mod.ReplaySite("qwen4.verify.r2_gp", settle_copies=True)
        entry = site_mod._Entry("gp_k")
        entry.ir = ir_short
        assert rs._one_program(entry, ir_long) not in ("same", "shorter_settled")
        assert rs.counters["copies_settled"] == 0

        # Also equal launch count with GEMMParams.K 32 -> 64 on settle_copies=True.
        ir_eq_64 = _make_ir(
            [_step(kname, [(0, 0, 0, "r"), (1, 4, 0, "w")], inline=[(2, gp_64)])],
            inputs=in_b,
        )
        rs_eq = site_mod.ReplaySite("qwen4.verify.r2_gp_eq", settle_copies=True)
        e_eq = site_mod._Entry("gp_k_eq")
        e_eq.ir = ir_short
        assert rs_eq._one_program(e_eq, ir_eq_64) == "newer"
        assert rs_eq.counters["copies_settled"] == 0

    # Unrelated singleton input 0 changes stride 32 -> 64, but kernel only reads input 1.
    ir_unrel_a = _make_ir(
        [_step("k_op", [(0, 1, 0, "r"), (1, 4, 0, "w")], inline=[(2, struct.pack("<i", 32))])],
        inputs=in_a,
    )
    ir_unrel_b = _make_ir(
        [
            _step(_G1_COPY, [(0, 1, 0, "r"), (1, 2, 0, "w")]),
            _step("k_op", [(0, 2, 0, "r"), (1, 4, 0, "w")], inline=[(2, struct.pack("<i", 64))]),
        ],
        inputs=in_b,
    )
    assert site_mod.copies_only(ir_unrel_a, ir_unrel_b) is False

    # Valid exact full 2D int64 stride array on bound input 0 is accepted.
    ir_arr_a = _make_ir(
        [_step("k_op", [(0, 0, 0, "r"), (1, 4, 0, "w")], inline=[(2, struct.pack("<2q", 32, 1))])],
        inputs=in_a,
    )
    ir_arr_b = _make_ir(
        [
            _step(_G1_COPY, [(0, 0, 0, "r"), (1, 2, 0, "w")]),
            _step("k_op", [(0, 2, 0, "r"), (1, 4, 0, "w")], inline=[(2, struct.pack("<2q", 64, 1))]),
        ],
        inputs=in_b,
    )
    assert site_mod.copies_only(ir_arr_a, ir_arr_b) is True


# ---------------------------------------------------------------------------
# P0-4: Per-stage denominators in _native_rounds & draft+verify warmup sealing
# ---------------------------------------------------------------------------


def test_r2_p0_4_native_rounds_denominators_and_speculative_warmup_sealing() -> None:
    # ab_base_reas4k_c1 shape: draft 480/480, verify 492/492 -> 1.0 with 0 fake not_offered!
    nr_full = srv._native_rounds(
        {
            "generation_mode": "mtp",
            "verify_calls": 492,
            "draft_native_rounds": 480,
            "draft_total_rounds": 480,
            "verify_native_rounds": 492,
            "verify_total_rounds": 492,
            "decline_counters": {},
            "graphbank": {"compiled_verify": {"native_engine": {"native": 492, "fallback": {}}}},
        }
    )
    assert nr_full is not None
    assert nr_full["rounds"] == 492
    assert nr_full["native"] == 492
    assert nr_full["mlx"] == 0
    assert nr_full["native_share"] == 1.0
    assert nr_full["mlx_reasons"] == {}

    # Partial draft miss with smaller draft denominator: exact draft_share, 0 fake not_offered.
    nr_partial = srv._native_rounds(
        {
            "generation_mode": "mtp",
            "verify_calls": 492,
            "draft_native_rounds": 475,
            "draft_total_rounds": 480,
            "verify_native_rounds": 492,
            "verify_total_rounds": 492,
            "decline_counters": {"qwen4_draft_non_native": 5},
            "graphbank": {"compiled_verify": {"native_engine": {"native": 492, "fallback": {}}}},
        }
    )
    assert nr_partial is not None
    assert nr_partial["native_share"] == round(475 / 480, 4)
    assert nr_partial["native_share"] < 1.0
    assert nr_partial["mlx"] == 5
    assert nr_partial["mlx_reasons"] == {"qwen4_draft_non_native": 5}

    # Speculative MTP with verify=4/4 and draft=0/0 (unobserved draft) MUST NOT return 100%!
    for spec_mode in ("mtp", "block-drafter"):
        nr_unobs = srv._native_rounds(
            {
                "generation_mode": spec_mode,
                "verify_calls": 4,
                "draft_native_rounds": 0,
                "draft_total_rounds": 0,
                "verify_native_rounds": 4,
                "verify_total_rounds": 4,
                "graphbank": {"compiled_verify": {"native_engine": {"native": 4, "fallback": {}}}},
            }
        )
        assert nr_unobs is not None
        assert nr_unobs["native_share"] is None
        assert nr_unobs["native"] == 0

    # Pure AR with verify=4/4 and draft=0/0 DOES return 100%.
    nr_ar = srv._native_rounds(
        {
            "generation_mode": "ar",
            "verify_calls": 4,
            "draft_native_rounds": 0,
            "draft_total_rounds": 0,
            "verify_native_rounds": 4,
            "verify_total_rounds": 4,
            "graphbank": {"compiled_verify": {"native_engine": {"native": 4, "fallback": {}}}},
        }
    )
    assert nr_ar is not None
    assert nr_ar["native_share"] == 1.0
    assert nr_ar["native"] == 4

    # Warmup on MTP with 4 native verifications and 0 observed drafts MUST NOT seal!
    seen_budgets: list[int] = []

    def _verify_only_mtp(budget: int, _idx: int) -> dict[str, Any]:
        seen_budgets.append(budget)
        return {
            "tok_s": 120.0,
            "stats": {
                "generation_mode": "mtp",
                "verify_calls": 4,
                "verify_native_rounds": 4,
                "verify_total_rounds": 4,
                "draft_native_rounds": 0,
                "draft_total_rounds": 0,
                "graphbank": {"compiled_verify": {"native_engine": {"native": 4, "fallback": {}}}},
            },
        }

    _, sealed_vo, cnt_vo, attempts_vo = srv._run_sealed_warmup(
        _verify_only_mtp, context_tokens=2560
    )
    assert seen_budgets == [16, 24]
    assert (sealed_vo, cnt_vo, attempts_vo) == (False, 0, 2)

    # Warmup seals on attempt 2 once BOTH draft_native >= 1 and verify_native >= 1.
    def _both_on_second(budget: int, idx: int) -> dict[str, Any]:
        return {
            "tok_s": 140.0,
            "stats": {
                "generation_mode": "mtp",
                "verify_calls": 4,
                "verify_native_rounds": 4,
                "verify_total_rounds": 4,
                "draft_native_rounds": 0 if idx == 0 else 2,
                "draft_total_rounds": 4,
                "graphbank": {"compiled_verify": {"native_engine": {"native": 4, "fallback": {}}}},
            },
        }

    _, sealed_ok, cnt_ok, attempts_ok = srv._run_sealed_warmup(
        _both_on_second, context_tokens=2560
    )
    assert (sealed_ok, cnt_ok, attempts_ok) == (True, 2, 2)

    # Pure AR warmup seals on verify_native >= 1 alone.
    _, sealed_ar, cnt_ar, attempts_ar = srv._run_sealed_warmup(
        lambda _b, _i: {
            "tok_s": 90.0,
            "stats": {
                "generation_mode": "ar",
                "verify_calls": 4,
                "verify_native_rounds": 4,
                "verify_total_rounds": 4,
                "draft_native_rounds": 0,
                "draft_total_rounds": 0,
                "graphbank": {"compiled_verify": {"native_engine": {"native": 4, "fallback": {}}}},
            },
        },
        context_tokens=2560,
    )
    assert (sealed_ar, cnt_ar, attempts_ar) == (True, 4, 1)


# ---------------------------------------------------------------------------
# P0-5: Positive attribution required for score_table decline exemptions
# ---------------------------------------------------------------------------


def test_r2_p0_5_score_table_requires_positive_attribution_for_exemptions() -> None:
    st = _load_score_table()

    # (a) Uncapped turn with fixed_m4_short_window=1 and NO positive tail proof -> VOID.
    r_a = st.parse_receipt(
        _full_receipt(max_tokens=None, decline_counters={"fixed_m4_short_window": 1}),
        "a.json",
        native_floor_pct=95.0,
        require_uncapped=True,
    )
    assert r_a.is_void()
    assert r_a.unexpected_declines == {"fixed_m4_short_window": 1}

    # Explicit short_window_is_tail=True on uncapped turn -> PASS (unless width > 1).
    r_a_ok = st.parse_receipt(
        _full_receipt(
            max_tokens=None,
            short_window_is_tail=True,
            decline_counters={"fixed_m4_short_window": 1},
        ),
        "a_ok.json",
        native_floor_pct=95.0,
        require_uncapped=True,
    )
    assert not r_a_ok.is_void(), r_a_ok.void_reasons
    assert r_a_ok.unexpected_declines == {}

    # (b) Generic unattributed recording=1 + qwen4_draft_non_native=1 -> VOID.
    r_b = st.parse_receipt(
        _full_receipt(decline_counters={"recording": 1, "qwen4_draft_non_native": 1}),
        "b.json",
        native_floor_pct=95.0,
        require_uncapped=True,
    )
    assert r_b.is_void()
    assert r_b.unexpected_declines == {"qwen4_draft_non_native": 1}

    # Explicit draft_site_lifecycle covers qwen4_draft_non_native -> PASS.
    r_b_ok = st.parse_receipt(
        _full_receipt(
            decline_counters={"recording": 1, "qwen4_draft_non_native": 1},
            draft_site_lifecycle={"recording": 1},
        ),
        "b_ok.json",
        native_floor_pct=95.0,
        require_uncapped=True,
    )
    assert not r_b_ok.is_void(), r_b_ok.void_reasons

    # (c) Generic verifying=1 + block_draft_propose_compiled=1 with NO propose-site proof -> VOID.
    r_c = st.parse_receipt(
        _full_receipt(decline_counters={"verifying": 1, "block_draft_propose_compiled": 1}),
        "c.json",
        native_floor_pct=95.0,
        require_uncapped=True,
    )
    assert r_c.is_void()
    assert r_c.unexpected_declines == {"block_draft_propose_compiled": 1}

    # Cross-site verify_site_lifecycle cannot justify block_draft_propose_compiled -> VOID.
    r_c_cross = st.parse_receipt(
        _full_receipt(
            decline_counters={"block_draft_propose_compiled": 1},
            compiled_verify_admission={"block_drafter": {"verify_site_lifecycle": {"verifying": 1}}},
        ),
        "c_cross.json",
        native_floor_pct=95.0,
        require_uncapped=True,
    )
    assert r_c_cross.is_void()
    assert r_c_cross.unexpected_declines == {"block_draft_propose_compiled": 1}

    # Real W1-FIX s3a_base_m4 shape with explicit propose + verify stage lifecycles -> PASS.
    r_base_m4 = st.parse_receipt(
        _full_receipt(
            mode="smode_std",
            draft_native_rounds=215,
            draft_total_rounds=218,
            verify_native_rounds=215,
            verify_total_rounds=218,
            decline_counters={"block_draft_propose_compiled": 3, "block_draft_verify_compiled": 3},
            compiled_verify_admission={
                "block_drafter": {
                    "propose_site_lifecycle": {"key_new": 1, "recording": 1, "verifying": 1},
                    "verify_site_lifecycle": {"key_new": 1, "recording": 1, "verifying": 1},
                }
            },
        ),
        "base_m4.json",
        native_floor_pct=95.0,
        require_uncapped=True,
    )
    assert not r_base_m4.is_void(), r_base_m4.void_reasons
    assert r_base_m4.unexpected_declines == {}
    assert r_base_m4.compile_lifecycle_counters == {
        "block_draft_propose_compiled": 3,
        "block_draft_verify_compiled": 3,
    }


# ---------------------------------------------------------------------------
# P0-6: Typed RuntimeReceipt & scorer preserve unavailable null prefill
# ---------------------------------------------------------------------------


def test_r2_p0_6_typed_receipt_and_scorer_preserve_null_prefill() -> None:
    rr = RuntimeReceipt(engine_active=True, prefill_native_steps=None, prefill_total_steps=5)
    assert rr.prefill_native_steps is None
    assert rr.prefill_native_pct is None
    assert rr.to_dict()["prefill_native_steps"] is None
    assert rr.to_dict()["prefill_native_pct"] is None

    state = _fake_state()
    built = srv.build_runtime_receipt(
        state,
        stats={
            "prefill_native_steps": None,
            "prefill_total_steps": 5,
            "prefill_native_pct": None,
            "draft_native_rounds": 10,
            "draft_total_rounds": 10,
            "verify_native_rounds": 10,
            "verify_total_rounds": 10,
        },
    )
    assert built.prefill_native_steps is None
    assert built.prefill_native_pct is None
    assert built.to_dict()["prefill_native_steps"] is None

    # Explicit integer prefill_native_steps=0 with prefill_total_steps=5 stays 0 (0.0%) in
    # build_runtime_receipt, while score_table handles legacy (0, 2, None) receipts.
    built_zero_int = srv.build_runtime_receipt(
        state,
        stats={
            "prefill_native_steps": 0,
            "prefill_total_steps": 5,
            "prefill_native_pct": None,
            "draft_native_rounds": 10,
            "draft_total_rounds": 10,
            "verify_native_rounds": 10,
            "verify_total_rounds": 10,
        },
    )
    assert built_zero_int.prefill_native_steps == 0
    assert built_zero_int.prefill_native_pct == 0.0

    st = _load_score_table()
    pre_legacy, _, _, _, errs_legacy = st.compute_stage_native_pct(
        {
            "prefill_native_steps": 0,
            "prefill_total_steps": 2,
            "prefill_native_pct": None,
        }
    )
    assert pre_legacy is None
    assert errs_legacy == []

    # Explicit observed zero (0, 5, 0.0) stays 0.0%.
    pre_obs_zero, _, _, _, errs_zero = st.compute_stage_native_pct(
        {
            "prefill_native_steps": 0,
            "prefill_total_steps": 5,
            "prefill_native_pct": 0.0,
        }
    )
    assert pre_obs_zero == 0.0
    assert errs_zero == []


# ---------------------------------------------------------------------------
# P1-1: Losing cancel / error stream finalizers skip counters & bus publish
# ---------------------------------------------------------------------------


def test_r2_p1_1_losing_cancel_and_error_finalizers_do_not_publish_or_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_path = tmp_path / "req.jsonl"
    monkeypatch.setenv("MTPLX_REQUEST_LOG_JSONL", str(log_path))
    monkeypatch.setattr(
        srv._POWER_TELEMETRY_CACHE,
        "snapshot",
        lambda *, trigger=True: {"power_source": "ac", "battery_pct": 100},
    )
    state = _fake_state()
    state.last_request_at = 123.0
    state.requests_cancelled = 0
    events: list[dict[str, Any]] = []
    monkeypatch.setattr(state.dashboard.bus, "publish", lambda ev: events.append(dict(ev)))

    rid = "chatcmpl-r2-p1-1-held-ok"
    srv._STREAM_ROWS.open(rid)
    assert (
        srv._record_request_metrics(
            state,
            {"request_id": rid, "stream_error": False, "server_attempts": 1, "completion_tokens": 12},
        )
        is True
    )
    prev_last_at = state.last_request_at

    # Two competing cancellation calls after completion is held -> 0 cancels, 0 bus events.
    for _ in range(2):
        srv._record_stream_cancellation_metric(
            state,
            response_id=rid,
            session_id="s1",
            prompt_tokens=64,
            streamed_completion_tokens=12,
            stream_started_s=time.perf_counter() - 0.1,
            reason="client_disconnect",
            request_observability={},
            client_disconnected=True,
            mlx_finalize_scope="test",
        )
    assert state.requests_cancelled == 0
    assert events == []
    assert state.last_request_at == prev_last_at

    # Competing error call after completion is held -> 0 error events.
    srv._record_stream_error_metric(
        state,
        response_id=rid,
        session_id="s1",
        prompt_tokens=64,
        streamed_completion_tokens=12,
        stream_started_s=time.perf_counter() - 0.1,
        error=RuntimeError("late failure"),
        request_observability={},
    )
    assert events == []
    assert state.last_request_at == prev_last_at

    srv._release_stream_row(state, rid, {})
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["request_id"] == rid
    assert rows[0]["stream_error"] is False

    # Winning cancellation increments exactly once; duplicate second call is ignored.
    cid = "chatcmpl-r2-p1-1-cancel-wins"
    for _ in range(2):
        srv._record_stream_cancellation_metric(
            state,
            response_id=cid,
            session_id="s1",
            prompt_tokens=32,
            streamed_completion_tokens=3,
            stream_started_s=time.perf_counter() - 0.1,
            reason="client_disconnect",
            request_observability={},
            client_disconnected=True,
            mlx_finalize_scope="test",
        )
    assert state.requests_cancelled == 1
    assert [ev["kind"] for ev in events] == ["cancelled"]


# ---------------------------------------------------------------------------
# P1-2: POST /v1/mtplx/thermal/fan_mode balanced -> overdrive transitions to max
# ---------------------------------------------------------------------------


def test_r2_p1_2_fan_mode_overdrive_transitions_balanced_governor_to_max(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(thermal, "set_thermal_profile_verified", lambda profile, **_kw: {"ok": True})
    monkeypatch.setattr(thermal, "restore_thermal_profile_verified", lambda **_kw: {"ok": True})
    monkeypatch.setattr(thermal, "fan_summary", lambda: {"ok": True})

    class _BalancedGov:
        def __init__(self) -> None:
            self.mode = overdrive_mod.OVERDRIVE_MODE_BALANCED
            self.supported = True
            self.pin_max_fans = False
            self.stopped: list[dict[str, Any]] = []

        def set_pin_max_fans(self, val: bool) -> bool:
            self.pin_max_fans = bool(val)
            return True

        def stop(self, **kw: Any) -> None:
            self.stopped.append(dict(kw))

    class _FailMaxGov:
        def __init__(
            self, *, mode: str, pin_max_fans: bool = False, log: Any = None, **_kw: Any
        ) -> None:
            self.mode = mode
            self.pin_max_fans = pin_max_fans
            self.reason = "max_start_failed"

        def start(self) -> bool:
            return False

        def stop(self, **_kw: Any) -> None:
            pass

    class _OkMaxGov:
        def __init__(
            self, *, mode: str, pin_max_fans: bool = False, log: Any = None, **_kw: Any
        ) -> None:
            self.mode = mode
            self.pin_max_fans = pin_max_fans
            self.supported = True
            self._started = False

        def start(self) -> bool:
            self._started = True
            return True

        def stop(self, **_kw: Any) -> None:
            self._started = False

    state = _fake_state()
    bal = _BalancedGov()
    state.fan_mode = "default"
    state.args.fan_mode = "default"
    state.overdrive = bal
    state.overdrive_mode = "balanced"
    state.args.overdrive = "balanced"
    client = TestClient(srv.create_app(state))

    # Failed replacement start fails closed and leaves balanced governor running.
    monkeypatch.setattr(overdrive_mod, "OverdriveGovernor", _FailMaxGov)
    r_fail = client.post("/v1/mtplx/thermal/fan_mode", json={"mode": "overdrive"})
    assert r_fail.status_code == 200
    assert r_fail.json()["verified"] is False
    assert state.overdrive is bal
    assert state.overdrive.mode == "balanced"
    assert state.args.overdrive == "balanced"
    assert bal.stopped == []

    # Requesting plain "max" while balanced still pins max fans without switching governor mode.
    r_pin = client.post("/v1/mtplx/thermal/fan_mode", json={"mode": "max"})
    assert r_pin.status_code == 200
    assert r_pin.json()["verified"] is True
    assert r_pin.json()["current_mode"] == "max"
    assert bal.pin_max_fans is True
    assert state.overdrive.mode == "balanced"

    # Successful transition stops balanced governor and switches concrete mode to max.
    monkeypatch.setattr(overdrive_mod, "OverdriveGovernor", _OkMaxGov)
    r_ok = client.post("/v1/mtplx/thermal/fan_mode", json={"mode": "overdrive"})
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["verified"] is True
    assert body["current_mode"] == "overdrive"
    assert state.overdrive is not bal
    assert state.overdrive.mode == "max"
    assert state.overdrive._started is True
    assert state.overdrive_mode == "max"
    assert state.args.overdrive == "max"
    assert state.fan_mode == "overdrive"
    assert bal.stopped == [{"reason": "mode_change", "preserve_max_fans": True}]

    # A set_mode stub that returns True while staying balanced must ALSO fail closed.
    class _StuckBalancedGov(_BalancedGov):
        def set_mode(self, _mode: str, *, pin_max_fans: bool = False) -> bool:
            self.pin_max_fans = pin_max_fans
            return True

    stuck = _StuckBalancedGov()
    state.overdrive = stuck
    state.overdrive_mode = "balanced"
    state.args.overdrive = "balanced"
    state.fan_mode = "default"
    r_stuck = client.post("/v1/mtplx/thermal/fan_mode", json={"mode": "overdrive"})
    assert r_stuck.status_code == 200
    assert r_stuck.json()["verified"] is False
    assert state.args.overdrive == "balanced"


# ---------------------------------------------------------------------------
# P1-3: OpenCode title emits zero GDN calls & explicit delta advances cursor
# ---------------------------------------------------------------------------


def test_r2_p1_3_opencode_title_zero_gdn_and_cursor_advances(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_path = tmp_path / "req.jsonl"
    monkeypatch.setenv("MTPLX_REQUEST_LOG_JSONL", str(log_path))
    monkeypatch.setattr(
        srv._POWER_TELEMETRY_CACHE,
        "snapshot",
        lambda *, trigger=True: {"power_source": "ac", "battery_pct": 100},
    )
    counter = {"calls": 24, "checks": 2, "check_failures": 0, "fallbacks": 0, "unchecked_calls": 22}
    monkeypatch.setattr(wide_mod, "stats", lambda: dict(counter))

    state = _fake_state()
    req_title = srv.ChatCompletionRequest(
        model="qwen4",
        messages=[{"role": "user", "content": "Fix parser edge case"}],
        stream=False,
    )

    # Concurrent title before generation completes must log 0 AND not advance cursor.
    srv._opencode_title_response(
        state,
        req_title,
        model="qwen4",
        response_id="title-concurrent",
        created=1,
        request_max_tokens=16,
    )
    assert getattr(state, "_last_gdn_wide_recurrence_stats", None) is None

    # Completed generation with explicit per-request delta advances cursor to 24.
    assert (
        srv._record_request_metrics(
            state,
            {
                "request_id": "gen-explicit",
                "new_prefill_tokens": 1024,
                "prefill_routes": {"gdn_wide_recurrence": dict(counter)},
            },
        )
        is True
    )
    assert getattr(state, "_last_gdn_wide_recurrence_stats")["calls"] == 24

    # Title after completed generation logs 0.
    srv._opencode_title_response(
        state,
        req_title,
        model="qwen4",
        response_id="title-after",
        created=2,
        request_max_tokens=16,
    )

    # Subsequent row without explicit prefill_routes also gets delta 0 (not 24!).
    assert srv._record_request_metrics(state, {"request_id": "row-after", "new_prefill_tokens": 0}) is True

    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4
    assert rows[0]["opencode_title_fast_path"] is True
    assert rows[0]["new_prefill_tokens"] == 0
    assert rows[0]["prefill_routes"]["gdn_wide_recurrence"]["calls"] == 0
    assert rows[1]["request_id"] == "gen-explicit"
    assert rows[1]["prefill_routes"]["gdn_wide_recurrence"]["calls"] == 24
    assert rows[2]["opencode_title_fast_path"] is True
    assert rows[2]["prefill_routes"]["gdn_wide_recurrence"]["calls"] == 0
    assert rows[3]["request_id"] == "row-after"
    assert rows[3]["prefill_routes"]["gdn_wide_recurrence"]["calls"] == 0


# ---------------------------------------------------------------------------
# P1-4: --strict automatically requires qwen3_6 companion on v2.13.3
# ---------------------------------------------------------------------------


def test_r2_p1_4_strict_enforces_qwen36_v2_13_3_release_companion(tmp_path: Path) -> None:
    st = _load_score_table()
    q4_rows = [
        _full_receipt(run_id="q4-v3", role="prior_v3", decode_tok_s=155.0, wall_s=115.0),
        _full_receipt(
            run_id="q4-cand",
            role="candidate",
            prior_main="unsupported_family",
            decode_tok_s=185.0,
            wall_s=95.0,
        ),
    ]

    # Bare --strict fails without companion.
    solo = tmp_path / "solo.json"
    solo.write_text(json.dumps(q4_rows), encoding="utf-8")
    out_solo = tmp_path / "solo_out.json"
    assert (
        st.main(["--raw-dir", str(solo), "--out", str(tmp_path / "s.md"), "--json-out", str(out_solo), "--strict"])
        == 1
    )
    cand_row = next(r for r in json.loads(out_solo.read_text())["rows"] if r["run_id"] == "q4-cand")
    assert "missing_release_companion_baseline" in cand_row["void_reasons"]

    # Explicit opt-out flag allows single-family dev check.
    assert (
        st.main(
            [
                "--raw-dir",
                str(solo),
                "--out",
                str(tmp_path / "s_opt.md"),
                "--strict",
                "--allow-no-release-companion",
            ]
        )
        == 0
    )

    # Unrelated Gemma companion on v2.13.3 is rejected.
    gemma = tmp_path / "gemma.json"
    gemma.write_text(
        json.dumps(
            q4_rows
            + [
                _full_receipt(
                    run_id="gemma-main",
                    group="gemma4-27b|lossless|product",
                    model="gemma4-27b",
                    release_tag="v2.13.3",
                    role="prior_main",
                    decode_tok_s=200.0,
                    wall_s=90.0,
                ),
                _full_receipt(
                    run_id="gemma-v3",
                    group="gemma4-27b|lossless|product",
                    model="gemma4-27b",
                    role="prior_v3",
                    decode_tok_s=205.0,
                    wall_s=88.0,
                ),
                _full_receipt(
                    run_id="gemma-cand",
                    group="gemma4-27b|lossless|product",
                    model="gemma4-27b",
                    role="candidate",
                    decode_tok_s=210.0,
                    wall_s=85.0,
                ),
            ]
        ),
        encoding="utf-8",
    )
    assert st.main(["--raw-dir", str(gemma), "--out", str(tmp_path / "g.md"), "--strict"]) == 1

    # Qwen 3.6 companion on wrong release tag (v2.12.0) or missing release tag is rejected.
    for bad_tag_label, extra in (("wrong", {"release_tag": "v2.12.0"}), ("missing", {})):
        bad_q36 = tmp_path / f"q36_{bad_tag_label}.json"
        bad_q36.write_text(
            json.dumps(
                q4_rows
                + [
                    _full_receipt(
                        run_id="q36-main",
                        group="qwen3.6-35b|lossless|product",
                        model="qwen3.6-35b",
                        role="prior_main",
                        decode_tok_s=240.0,
                        wall_s=80.0,
                        **extra,
                    ),
                    _full_receipt(
                        run_id="q36-v3",
                        group="qwen3.6-35b|lossless|product",
                        model="qwen3.6-35b",
                        role="prior_v3",
                        decode_tok_s=245.0,
                        wall_s=78.0,
                    ),
                    _full_receipt(
                        run_id="q36-cand",
                        group="qwen3.6-35b|lossless|product",
                        model="qwen3.6-35b",
                        role="candidate",
                        decode_tok_s=255.0,
                        wall_s=75.0,
                    ),
                ]
            ),
            encoding="utf-8",
        )
        assert st.main(["--raw-dir", str(bad_q36), "--out", str(tmp_path / f"{bad_tag_label}.md"), "--strict"]) == 1

    # Qwen 3.6 companion on v2.13.3 passes --strict.
    good_q36 = tmp_path / "q36_ok.json"
    good_q36.write_text(
        json.dumps(
            q4_rows
            + [
                _full_receipt(
                    run_id="q36-main",
                    group="qwen3.6-35b|lossless|product",
                    model="qwen3.6-35b",
                    release_tag="v2.13.3",
                    role="prior_main",
                    decode_tok_s=240.0,
                    wall_s=80.0,
                ),
                _full_receipt(
                    run_id="q36-v3",
                    group="qwen3.6-35b|lossless|product",
                    model="qwen3.6-35b",
                    role="prior_v3",
                    decode_tok_s=245.0,
                    wall_s=78.0,
                ),
                _full_receipt(
                    run_id="q36-cand",
                    group="qwen3.6-35b|lossless|product",
                    model="qwen3.6-35b",
                    role="candidate",
                    decode_tok_s=255.0,
                    wall_s=75.0,
                ),
            ]
        ),
        encoding="utf-8",
    )
    assert st.main(["--raw-dir", str(good_q36), "--out", str(tmp_path / "ok.md"), "--strict"]) == 0


# ---------------------------------------------------------------------------
# P1-5: Deterministic CRC32 fixture seed + git_sha & tolerance_contract stamp
# ---------------------------------------------------------------------------


def test_r2_p1_5_deterministic_fixture_seed_and_parity_contract() -> None:
    name = "pure_g32_fp16_signed"
    expected = zlib.crc32(name.encode("utf-8")) % 100_000
    assert w2d_tests._fixture_seed(name) == expected

    # Confirm invariance across distinct PYTHONHASHSEED interpreters.
    seeds = []
    for hseed in ("1", "424242"):
        env = dict(os.environ, PYTHONHASHSEED=hseed)
        out = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import zlib; print(zlib.crc32(b'pure_g32_fp16_signed') % 100_000)",
            ],
            env=env,
            text=True,
        ).strip()
        seeds.append(int(out))
    assert seeds == [expected, expected]

    src_text = (ROOT / "tests" / "test_w2d_lut4_lm_kernels.py").read_text(encoding="utf-8")
    assert "hash(name)" not in src_text
    assert '"git_sha": _current_git_sha()' in src_text
    assert '"tolerance_contract": dict(_PARITY_TOLERANCE_CONTRACT)' in src_text

    sha = w2d_tests._current_git_sha()
    assert len(sha) == 40 and all(ch in "0123456789abcdef" for ch in sha)
    assert "fp16_ulp" in w2d_tests._PARITY_TOLERANCE_CONTRACT["decode_fp16_max_abs"]
    fp16_ulp = float(np.spacing(np.float16(39.38)))
    assert fp16_ulp == pytest.approx(0.03125)
    assert 0.015625 < max(1e-2, 2.0 * fp16_ulp)


# ---------------------------------------------------------------------------
# P1-7: Tracked tests contain zero private outputs/ paths
# ---------------------------------------------------------------------------


def test_r2_p1_7_tracked_tests_are_self_contained_and_portable() -> None:
    bad_user_prefix = "/Users" + "/"
    bad_campaign_prefix = "v3-overnight-" + "plan-"
    for rel in (
        "tests/test_v3_telemetry_overdrive_and_native_rounds.py",
        "tests/test_w2d_lut4_lm_kernels.py",
        "tests/test_v3_lut4_scorer_and_overdrive_regressions.py",
    ):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert bad_user_prefix not in text, f"hardcoded user path found in {rel}"
        assert bad_campaign_prefix not in text, f"private campaign path found in {rel}"
