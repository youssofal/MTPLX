"""Unit tests for u3_02: 80-core dual-die 4-bit and 8-bit prefill MoE tile plans."""

from __future__ import annotations

import pytest

from mtplx.kernels import prefill_moe_tiles as pmt


@pytest.mark.parametrize("bits", [4, 8])
def test_40c_plans_remain_byte_identical_zero_regression(bits, monkeypatch):
    for env in (pmt.ENV_PLAN, pmt.ENV_PLAN_GATEUP, pmt.ENV_PLAN_DOWN):
        monkeypatch.delenv(env, raising=False)
    assert pmt.plan(256 * 10, 512, paired=True, bits=bits, gpu_cores=40) == pmt.Plan(2, 2, 2, True, 32)
    assert pmt.plan(256 * 10, 512, paired=False, bits=bits, gpu_cores=40) == pmt.Plan(2, 2, 2, True, 32)
    for rows in (4096 * 10, 8192 * 10):
        assert pmt.plan(rows, 512, paired=True, bits=bits, gpu_cores=40) == pmt.Plan(2, 2, 3, True, 0)
        assert pmt.plan(rows, 512, paired=False, bits=bits, gpu_cores=40) == pmt.Plan(2, 4, 4, True, 32)


@pytest.mark.parametrize("bits", [4, 8])
def test_80c_dual_die_plans_measured_winners_and_valid(bits, monkeypatch):
    for env in (pmt.ENV_PLAN, pmt.ENV_PLAN_GATEUP, pmt.ENV_PLAN_DOWN):
        monkeypatch.delenv(env, raising=False)
    p_tail = pmt.plan(256 * 10, 512, paired=True, bits=bits, gpu_cores=80)
    assert p_tail == pmt.Plan(2, 2, 2, True, 32) and p_tail.valid()

    p_gu_4k = pmt.plan(4096 * 10, 512, paired=True, bits=bits, gpu_cores=80)
    p_dn_4k = pmt.plan(4096 * 10, 512, paired=False, bits=bits, gpu_cores=80)
    assert p_gu_4k == pmt.Plan(2, 2, 4, True, 32) and p_gu_4k.valid()
    expected_dn_4k = pmt.Plan(2, 2, 4, True, 32) if bits >= 8 else pmt.Plan(2, 4, 4, True, 32)
    assert p_dn_4k == expected_dn_4k and p_dn_4k.valid()

    p_gu_8k = pmt.plan(8192 * 10, 512, paired=True, bits=bits, gpu_cores=80)
    p_dn_8k = pmt.plan(8192 * 10, 512, paired=False, bits=bits, gpu_cores=80)
    expected_gu_8k = pmt.Plan(2, 4, 8, True, 32) if bits >= 8 else pmt.Plan(2, 2, 4, True, 32)
    expected_dn_8k = pmt.Plan(2, 4, 8, True, 32) if bits >= 8 else pmt.Plan(2, 4, 4, True, 32)
    assert p_gu_8k == expected_gu_8k and p_gu_8k.valid() and p_gu_8k.loading_threads == 256
    assert p_dn_8k == expected_dn_8k and p_dn_8k.valid()


def test_per_op_plan_env_overrides(monkeypatch):
    monkeypatch.setenv(pmt.ENV_PLAN, "tm=2,tn=2,rg=2,db=1,tx=0")
    monkeypatch.setenv(pmt.ENV_PLAN_GATEUP, "tm=4,tn=2,rg=2,db=1,tx=0")
    monkeypatch.setenv(pmt.ENV_PLAN_DOWN, "tm=2,tn=4,rg=4,db=1,tx=32")
    assert pmt.plan(4096 * 10, 512, paired=True, bits=8, gpu_cores=80) == pmt.Plan(4, 2, 2, True, 0)
    assert pmt.plan(4096 * 10, 512, paired=False, bits=8, gpu_cores=80) == pmt.Plan(2, 4, 4, True, 32)


def test_is_dual_die_80c_rejects_lower_core_dual_die_and_non_nax(monkeypatch):
    # Simulated 48c/64c dual-die M1/M2 Ultra must return False even if dual_die_gpu() is True.
    monkeypatch.setattr(pmt.nax_detect, "dual_die_gpu", lambda: True)
    monkeypatch.setattr(pmt.nax_detect, "nax_available", lambda: True)
    for cores in (48, 64):
        monkeypatch.setattr(pmt, "_gpu_core_count", lambda c=cores: c)
        assert pmt._is_dual_die_80c() is False
    # Confirmed >= 65 cores with NAX returns True; non-NAX returns False.
    monkeypatch.setattr(pmt, "_gpu_core_count", lambda: 80)
    assert pmt._is_dual_die_80c() is True
    monkeypatch.setattr(pmt.nax_detect, "nax_available", lambda: False)
    assert pmt._is_dual_die_80c() is False
