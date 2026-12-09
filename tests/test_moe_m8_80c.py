# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU offline + GPU parity tests for M5U-MOE-M8-80C (coalesced route-tail shared_down + BN=8 down_fused).

Run pure-CPU checks (zero GPU execution):
    pytest tests/test_moe_m8_80c.py -k cpu

Run full GPU parity suite (once GPU is idle):
    pytest tests/test_moe_m8_80c.py -rs
"""

from __future__ import annotations

import subprocess

import mlx.core as mx
import pytest

from mtplx.kernels import moe_grouped_verify as mgv
from mtplx.kernels import moe_staged_nax as snax
from mtplx.kernels.qwen4_stream_dtype import specialize


def _xcrun_metal(code: str, *, std: str = "metal4.0") -> None:
    proc = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", f"-std={std}", "-O2", "-Wall", "-Werror", "-x", "metal", "-", "-c", "-o", "/dev/null"],
        input=code.encode("utf-8"),
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"xcrun metal -std={std} failed (rc={proc.returncode}):\n"
        f"{proc.stderr.decode('utf-8', 'ignore')[:3000]}"
    )


def _wrap_route_tail_sdown(rows: int, threads: int, hidden: int, si: int, bits: int, gs: int, dtype) -> str:
    snippet, _ = mgv._route_tail_shared_down_snippet(rows, threads, hidden, si, bits, gs)
    body = f"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    {snippet}
    (void)shared_h; (void)shared_w; (void)shared_s; (void)shared_b;
    (void)shared_logits; (void)gate_table; (void)shared_y;
"""
    raw = (
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup>\n"
        "using namespace metal;\n"
        "kernel void check_rt_sdown(\n"
        "    const device bfloat* shared_h [[buffer(0)]],\n"
        "    const device uint32_t* shared_w [[buffer(1)]],\n"
        "    const device bfloat* shared_s [[buffer(2)]],\n"
        "    const device bfloat* shared_b [[buffer(3)]],\n"
        "    const device bfloat* shared_logits [[buffer(4)]],\n"
        "    const device bfloat* gate_table [[buffer(5)]],\n"
        "    device bfloat* shared_y [[buffer(6)]],\n"
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],\n"
        "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {\n"
        + body
        + "\n}\n"
    )
    return specialize(raw, dtype)


class TestMoeM880CCPU:
    def test_cpu_route_tail_sdown_grid_and_coalescing(self):
        # 35B: H=2048, si=512, b=8, g=64, 256 threads (8 SGs) -> lpc=32 -> 256 TGs (fills 80c 3.2x!)
        snip_35b, tgs_35b = mgv._route_tail_shared_down_snippet(8, 256, 2048, 512, 8, 64)
        assert tgs_35b == 256
        assert "simd_sum(" in snip_35b
        assert "device uint4*" in snip_35b
        # Flash-Next: H=2560, si=640, b=4, g=64, 256 threads -> lpc=16 -> 160 TGs (2.0 waves on 80c!)
        snip_fn, tgs_fn = mgv._route_tail_shared_down_snippet(8, 256, 2560, 640, 4, 64)
        assert tgs_fn == 160
        assert "simd_shuffle_down(sh_res[j], 8)" in snip_fn
        # Fallback: odd small si=64 -> lpc=8
        _, tgs_sm = mgv._route_tail_shared_down_snippet(4, 256, 2048, 64, 4, 64)
        assert tgs_sm == 64

    def test_cpu_dnf_bn_and_sched_policy(self, monkeypatch):
        monkeypatch.delenv(snax.ENV_MOE_STAGED_NAX_DNF_BN, raising=False)
        monkeypatch.delenv(snax.ENV_MOE_STAGED_NAX_DNF_SCHED, raising=False)
        monkeypatch.delenv(snax.ENV_MOE_STAGED_NAX_FUSED_DOWN_MAX_ROWS, raising=False)
        # 40c single-die M5 Max stays on BN=16 default.
        assert snax.resolve_down_fused_bn(2048, 8, gpu_cores=40, dual_die=False) == 16
        assert snax.resolve_down_fused_bn(2560, 8, gpu_cores=40, dual_die=False) == 16
        # 80c dual-die M5 Ultra picks BN=8 (256 TGs on 35B, 320 TGs on Flash-Next) for M <= 8.
        assert snax.resolve_down_fused_bn(2048, 8, gpu_cores=80, dual_die=True) == 8
        assert snax.resolve_down_fused_bn(2560, 8, gpu_cores=80, dual_die=True) == 8
        assert snax.resolve_down_fused_bn(2048, 6, gpu_cores=80, dual_die=False) == 8
        assert snax.resolve_down_fused_bn(2048, 12, gpu_cores=80, dual_die=True) == 16
        # Env overrides for strict A/B testing.
        monkeypatch.setenv(snax.ENV_MOE_STAGED_NAX_DNF_BN, "16")
        assert snax.resolve_down_fused_bn(2048, 8, gpu_cores=80, dual_die=True) == 16
        monkeypatch.setenv(snax.ENV_MOE_STAGED_NAX_DNF_BN, "8")
        assert snax.resolve_down_fused_bn(2048, 8, gpu_cores=40, dual_die=False) == 8
        assert snax.resolve_down_fused_bn(2048, 8, bn=16, gpu_cores=80, dual_die=True) == 16
        # Schedule toggle.
        assert snax.resolve_down_fused_use_slot(64) is True
        assert snax.resolve_down_fused_use_slot(64, bn=8, gpu_cores=80, dual_die=True) is False
        assert snax.resolve_down_fused_use_slot(64, bn=8, gpu_cores=40, dual_die=False) is True
        assert snax.resolve_down_fused_use_slot(64, bn=16, gpu_cores=80, dual_die=True) is True
        monkeypatch.setenv(snax.ENV_MOE_STAGED_NAX_DNF_SCHED, "static")
        assert snax.resolve_down_fused_use_slot(64) is False
        monkeypatch.setenv(snax.ENV_MOE_STAGED_NAX_DNF_SCHED, "dynamic")
        assert snax.resolve_down_fused_use_slot(64) is True
        assert snax.resolve_down_fused_use_slot(160) is False
        # Fused down max rows toggle.
        assert snax.fused_down_max_rows() == 8
        monkeypatch.setenv(snax.ENV_MOE_STAGED_NAX_FUSED_DOWN_MAX_ROWS, "0")
        assert snax.fused_down_max_rows() == 0

    def test_cpu_dnf_bn8_sram_cut(self):
        # 35B M=8, K=8 affine: BN=16 uses 12,360 B (incl. 8 KiB NAX staging); BN=8 drops to 2,120 B!
        sram_16 = snax.tg_memory_bytes("down_fused", metal4=True, rows=8, mode="affine", top_k=8, bn=16)
        sram_8_dyn = snax.tg_memory_bytes("down_fused", metal4=True, rows=8, mode="affine", top_k=8, bn=8, use_slot=True)
        sram_8_sta = snax.tg_memory_bytes("down_fused", metal4=True, rows=8, mode="affine", top_k=8, bn=8, use_slot=False)
        assert sram_16 == 12360
        assert sram_8_dyn == 2120
        assert sram_8_sta == 1092
        assert sram_8_dyn < sram_16 // 5

    @pytest.mark.parametrize("std", ["metal3.2", "metal4.0"])
    @pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
    @pytest.mark.parametrize("rows,h,si,bits", [(6, 2048, 512, 8), (8, 2048, 512, 8), (8, 2560, 640, 4), (12, 2048, 512, 8)])
    def test_cpu_offline_compile_route_tail_sdown(self, std, dtype, rows, h, si, bits):
        _xcrun_metal(_wrap_route_tail_sdown(rows, 256, h, si, bits, 64, dtype), std=std)

    @pytest.mark.parametrize("std", ["metal3.2", "metal4.0"])
    @pytest.mark.parametrize("bn", [8, 16])
    @pytest.mark.parametrize("sched", ["dynamic", "static"])
    @pytest.mark.parametrize("mode,gs", [("affine", 64), ("lut4_lm", 32)])
    def test_cpu_offline_compile_dnf_variants(self, std, bn, sched, mode, gs):
        for h, inter, tk in ((2048, 512, 8), (2560, 640, 10)):
            code = snax.standalone_down_fused_metal(
                8,
                h,
                inter,
                tk,
                mode=mode,
                bits=4,
                group_size=gs,
                h_dtype=mx.float16 if mode == "lut4_lm" else mx.bfloat16,
                out_dtype=mx.bfloat16,
                bn=bn,
                sched=sched,
            )
            _xcrun_metal(code, std=std)
            if bn == 8:
                assert "MTPLX_DNF_USE_NAX (MTPLX_HAS_METAL4_MPP && (0))" in code


class TestMoeM880CGPU:
    @pytest.mark.parametrize("rows", [6, 8])
    @pytest.mark.parametrize("bn", [8, 16])
    @pytest.mark.parametrize("sched", ["dynamic", "static"])
    def test_gpu_dnf_bn8_matches_bn16_and_deterministic(self, rows, bn, sched):
        h, inter, tk, e = 2048, 512, 8, 32
        key = mx.random.key(900 + rows)
        h_g = mx.random.normal((rows * tk, inter), key=key).astype(mx.bfloat16)
        wf = mx.random.normal((e, h, inter), key=mx.random.key(901)).astype(mx.bfloat16) * 0.05
        w, sc, bi = mx.quantize(wf, group_size=64, bits=4, mode="affine")
        eids = mx.arange(rows * tk, dtype=mx.uint32).reshape(rows, tk) % e
        scores = mx.softmax(mx.random.normal((rows, tk), key=mx.random.key(902)), axis=-1).astype(mx.bfloat16)
        groups = mgv.group_expert_pairs(eids, num_experts=e)
        shared_y = (mx.random.normal((rows, h), key=mx.random.key(903)) * 0.1).astype(mx.bfloat16)
        ref = snax.moe_staged_nax_down_fused(
            h_g, w, sc, bi, groups.unique_experts, groups.pair_offsets, groups.pair_indices,
            groups.num_unique, scores, shared_y=shared_y, rows=rows, top_k=tk, hidden=h,
            mode="affine", bits=4, group_size=64, out_dtype=mx.bfloat16, bn=16, sched="dynamic",
        )
        got1 = snax.moe_staged_nax_down_fused(
            h_g, w, sc, bi, groups.unique_experts, groups.pair_offsets, groups.pair_indices,
            groups.num_unique, scores, shared_y=shared_y, rows=rows, top_k=tk, hidden=h,
            mode="affine", bits=4, group_size=64, out_dtype=mx.bfloat16, bn=bn, sched=sched,
        )
        got2 = snax.moe_staged_nax_down_fused(
            h_g, w, sc, bi, groups.unique_experts, groups.pair_offsets, groups.pair_indices,
            groups.num_unique, scores, shared_y=shared_y, rows=rows, top_k=tk, hidden=h,
            mode="affine", bits=4, group_size=64, out_dtype=mx.bfloat16, bn=bn, sched=sched,
        )
        mx.eval(ref, got1, got2)
        assert mx.array_equal(mx.view(got1, mx.uint16), mx.view(got2, mx.uint16))
        diff = float(mx.max(mx.abs(got1.astype(mx.float32) - ref.astype(mx.float32))).item())
        assert diff <= 0.05, f"rows={rows} bn={bn} sched={sched} max_abs={diff}"
