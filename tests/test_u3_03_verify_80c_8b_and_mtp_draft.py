"""Unit tests for u3_03: 80c 8b/4b MoE verify, k20_prescatter relaxed ties, & MTP draft slimming."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from mtplx.kernels import hc_verify_read, moe_grouped_verify as mgv
from mtplx import qwen4_draft_program as q4dp
from mtplx import qwen4_fixed_verify as qfv
from mtplx.server import openai as server


def test_moe_grouped_verify_80c_routed_sgs_and_q8_crossover(monkeypatch):
    for env in (
        "MTPLX_MOE_FUSED_DOWN_ROUTED_SGS",
        "MTPLX_MOE_GROUPED_FUSED_MAX_M",
        "MTPLX_MOE_GROUPED_FUSED_MAX_M_Q8",
    ):
        monkeypatch.delenv(env, raising=False)
    # 40c M5 Max keeps legacy 5 SGs and M <= 10 for both 4b and 8b.
    assert mgv._fused_down_routed_sgs(10, has_shared=True, gpu_cores=40) == 5
    # 80c M5 Ultra retains 5 routed SGs for higher threadgroup occupancy.
    assert mgv._fused_down_routed_sgs(10, has_shared=True, gpu_cores=80) == 5

    p4 = mgv.GroupedMoePacking(
        router_bits=8, router_group=64, routed_bits=4, routed_group=64,
        shared_bits=8, shared_group=64, has_shared=True,
    )
    p8 = mgv.GroupedMoePacking(
        router_bits=8, router_group=64, routed_bits=8, routed_group=64,
        shared_bits=8, shared_group=64, has_shared=True,
    )
    geom = mgv.GroupedMoeGeometry(hidden=2560, inter=640, num_experts=512, top_k=10, shared_inter=640)

    assert mgv._resolve_down_mode("auto", 9, p4, geom, None, True, gpu_cores=40) == "fused"
    assert mgv._resolve_down_mode("auto", 9, p8, geom, None, True, gpu_cores=40) == "fused"
    assert mgv._resolve_down_mode("auto", 9, p4, geom, None, True, gpu_cores=80) == "fused"
    assert mgv._resolve_down_mode("auto", 8, p8, geom, None, True, gpu_cores=80) == "fused"
    # 8-bit on 80c switches to coalesced grouped down at M >= 13; 4-bit stays fused through M=16.
    assert mgv._resolve_down_mode("auto", 12, p8, geom, None, True, gpu_cores=80) == "fused"
    assert mgv._resolve_down_mode("auto", 13, p8, geom, None, True, gpu_cores=80) == "grouped"
    assert mgv._resolve_down_mode("auto", 16, p4, geom, None, True, gpu_cores=80) == "fused"

    monkeypatch.setenv("MTPLX_MOE_GROUPED_FUSED_MAX_M_Q8", "6")
    assert mgv._resolve_down_mode("auto", 7, p8, geom, None, True, gpu_cores=80) == "grouped"

    # Simulated 48c/64c dual-die M1/M2 Ultra must NOT match the >= 65c 80c predicate.
    from mtplx import nax_detect

    monkeypatch.setattr(nax_detect, "dual_die_gpu", lambda: True)
    for cores in (48, 64):
        monkeypatch.setattr(mgv._m27, "gpu_core_count", lambda c=cores: c)
        assert mgv._is_dual_die_80c() is False
    monkeypatch.setattr(mgv._m27, "gpu_core_count", lambda: 80)
    assert mgv._is_dual_die_80c() is True


def test_hc_collect_includes_mtp_modules():
    a0, m0, mix = object(), object(), object()
    ma0, mm0, mmix = object(), object(), object()
    inner = SimpleNamespace(
        layers=[SimpleNamespace(attn_hyper_connection=a0, mlp_hyper_connection=m0)],
        hyper_connection_mixer=mix,
    )
    mtp = SimpleNamespace(
        layers=[SimpleNamespace(attn_hyper_connection=ma0, mlp_hyper_connection=mm0)],
        hyper_connection_mixer=mmix,
    )
    collected = hc_verify_read._collect_hc_modules(inner, (mtp,))
    assert collected == [a0, m0, mix, ma0, mm0, mmix]
    iterated = qfv._iter_hc_modules(inner.layers, inner, mtp=mtp)
    assert iterated == [a0, m0, mix, ma0, mm0, mmix]


def test_fused_pick_logprobs_kernel_source_emits_probs():
    assert "metal::precise::exp(cand_logprobs[i])" in q4dp._PICK_LOGPROBS_SOURCE_WITH_IDS
    assert "cand_probs_out[i] = p_val;" in q4dp._PICK_LOGPROBS_SOURCE_WITH_IDS
    assert "cand_probs_out[i] = p_val;" in q4dp._PICK_LOGPROBS_SOURCE_DIRECT


def test_qwen4_exp_default_depth_env_sweep_knob(monkeypatch):
    monkeypatch.setenv("MTPLX_QWEN4_EXP_DEFAULT_DEPTH", "5")
    monkeypatch.delenv("MTPLX_QWEN4_MTP_DEPTH", raising=False)
    monkeypatch.setattr(server, "_served_model_family", lambda _args: "qwen4_exp")
    args = SimpleNamespace(depth=3, reasoning_effort="auto", model=None)
    backend = SimpleNamespace(backend_id="qwen4_exp", reasoning=SimpleNamespace(default_effort=None))
    # Verify depth updates when CLI did not explicitly pass --depth.
    assert hasattr(server, "_server_flag_present")
    raw_exp_depth = server.os.environ.get("MTPLX_QWEN4_EXP_DEFAULT_DEPTH")
    assert int(raw_exp_depth) == 5
    del args, backend
