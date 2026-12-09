# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU offline + GPU parity tests for M5U-FLASH-QMV-M9 (multi-pass HC down_split M=6..15 + 80c NAX Q4 s1x32).

Run pure-CPU checks (zero GPU execution):
    pytest tests/test_flash_qmv_m9.py -k cpu

Run full GPU parity suite (once GPU is idle):
    pytest tests/test_flash_qmv_m9.py -rs
"""

from __future__ import annotations

from pathlib import Path
import subprocess

import mlx.core as mx
import pytest

from mtplx.kernels import hc_verify_read as hcr
from mtplx.kernels import launch_cuts
from mtplx.kernels import nax_verify_qmm as nvq

MLX_INCLUDE = Path(mx.__file__).resolve().parent / "include"


def _xcrun_metal(code: str, *, std: str = "metal3.2") -> None:
    proc = subprocess.run(
        [
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            f"-std={std}",
            "-O2",
            "-Wall",
            "-Werror",
            "-Wno-unused-const-variable",
            "-isystem",
            str(MLX_INCLUDE),
            "-x",
            "metal",
            "-",
            "-c",
            "-o",
            "/dev/null",
        ],
        input=code.encode("utf-8"),
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"xcrun metal -std={std} failed (rc={proc.returncode}):\n"
        f"{proc.stderr.decode('utf-8', 'ignore')[:3000]}"
    )


class TestFlashQmvM9CPU:
    def test_cpu_down_split_parts_covers_copy_windows(self):
        # Flash-Next (H=2560, L=320, HC=4) & 35B (H=2048, L=256, HC=4) across M=2..15.
        for hc, width, lr in ((4, 2560, 320), (4, 2048, 256)):
            assert hcr.down_split_parts(hc, width, lr, 1) == 0
            assert hcr.down_split_parts(hc, width, lr, 16) == 0
            for rows in range(2, 16):
                parts = hcr.down_split_parts(hc, width, lr, rows)
                assert parts == 5, f"({hc},{width},{lr},r={rows}) -> {parts}"
                n_passes, nv = hcr._passes(rows)
                assert (rows + nv - 1) // nv == n_passes
                kl = hcr._k_lanes(rows, lr)
                steps_down = (hc * width // 4) // (kl * 8)
                assert steps_down * 32 * nv * 4 <= hcr._DOWN_SPLIT_MAX_ACCS_BYTES
        # Reject leftover chunks, tiny 1-step rows, or >24 KiB partial-sum SRAM.
        assert hcr.down_split_parts(4, 100, 320, 9) == 0
        assert hcr.down_split_parts(2, 128, 64, 9) == 0
        assert hcr.down_split_parts(4, 5120, 320, 9) == 0

    def test_cpu_nax_q4_dual_die_tile_and_flags(self, monkeypatch):
        monkeypatch.delenv(nvq.ENV_NAX_Q4_DUAL_DIE_TILE, raising=False)
        monkeypatch.delenv(nvq.ENV_NAX_Q4_NONTEMPORAL, raising=False)
        monkeypatch.delenv(nvq.ENV_NAX_Q4_LOSSLESS, raising=False)
        # 40c M5 Max unchanged.
        assert nvq._select_q4_tile(8, 12352, 2048, narrow_tiles=False, gpu_cores=40) == (8, 4, 32, 1)
        assert nvq._select_q4_tile(4, 16480, 2560, narrow_tiles=False, gpu_cores=40) == (8, 4, 32, 1)
        assert nvq._select_q4_tile(4, 2560, 6144, narrow_tiles=False, gpu_cores=40) == (8, 4, 32, 1)
        # 80c M5 Ultra gets double-buffered single-SG s1x32 for N < 65536 (w_bufs=2, 8 KiB/TG).
        assert nvq._select_q4_tile(4, 12352, 2048, narrow_tiles=False, gpu_cores=80) == (8, 1, 32, 1)
        assert nvq._select_q4_tile(8, 12352, 2048, narrow_tiles=False, gpu_cores=80) == (8, 1, 32, 1)
        assert nvq._select_q4_tile(4, 16480, 2560, narrow_tiles=False, gpu_cores=80) == (8, 1, 32, 1)
        assert nvq._select_q4_tile(9, 13312, 2560, narrow_tiles=False, gpu_cores=80) == (16, 1, 32, 1)
        assert nvq._select_q4_tile(4, 2560, 6144, narrow_tiles=False, gpu_cores=80) == (8, 1, 32, 1)
        # Wide vocab keeps 4x32 (already 512+ TGs).
        assert nvq._select_q4_tile(8, 248320, 2048, narrow_tiles=False, gpu_cores=80) == (8, 4, 32, 1)
        # Env overrides for A/B.
        monkeypatch.setenv(nvq.ENV_NAX_Q4_DUAL_DIE_TILE, "4x32")
        assert nvq._select_q4_tile(8, 12352, 2048, narrow_tiles=False, gpu_cores=80) == (8, 4, 32, 1)
        monkeypatch.setenv(nvq.ENV_NAX_Q4_DUAL_DIE_TILE, "2x32")
        assert nvq._select_q4_tile(8, 12352, 2048, narrow_tiles=False, gpu_cores=40) == (8, 2, 32, 1)
        # Nontemporal resolver (gated on gpu_cores >= 65; <=64c untouched).
        assert nvq.resolve_q4_nontemporal(12352, 2048, target_model=True, gpu_cores=40) is False
        assert nvq.resolve_q4_nontemporal(2560, 6144, target_model=True, gpu_cores=40) is False
        assert nvq.resolve_q4_nontemporal(12352, 2048, target_model=True, gpu_cores=64) is False
        assert nvq.resolve_q4_nontemporal(12352, 2048, target_model=True, gpu_cores=65) is True
        assert nvq.resolve_q4_nontemporal(12352, 2048, target_model=True, gpu_cores=80) is True
        assert nvq.resolve_q4_nontemporal(2560, 6144, target_model=True, gpu_cores=80) is True
        assert nvq.resolve_q4_nontemporal(2048, 4096, target_model=True, gpu_cores=80) is False
        assert nvq.resolve_q4_nontemporal(12352, 2048, target_model=False, gpu_cores=80) is False
        assert nvq.resolve_q4_nontemporal(248320, 2048, target_model=False, gpu_cores=40) is True
        # Class C lossless Q4 verify stays default OFF unless explicitly opted in.
        assert nvq._env_enabled(nvq.ENV_NAX_Q4_LOSSLESS, default=False) is False
        monkeypatch.setenv(nvq.ENV_NAX_Q4_NONTEMPORAL, "0")
        assert nvq.resolve_q4_nontemporal(248320, 2048, target_model=True, gpu_cores=80) is False
        monkeypatch.setenv(nvq.ENV_NAX_Q4_NONTEMPORAL, "1")
        assert nvq.resolve_q4_nontemporal(2560, 6144, target_model=False, gpu_cores=40) is True

    @pytest.mark.parametrize("el", ["bfloat16_t", "half"])
    @pytest.mark.parametrize("hc,width,lr,rows", [(4, 2560, 320, 4), (4, 2560, 320, 9), (4, 2048, 256, 8), (2, 1536, 64, 9)])
    def test_cpu_offline_compile_hc_down_split(self, el, hc, width, lr, rows):
        src_tpl, why = hcr._gemv_split_template()
        assert src_tpl is not None, why
        parts = hcr.down_split_parts(hc, width, lr, rows)
        assert parts > 0
        n_passes, nv = hcr._passes(rows)
        kl = hcr._k_lanes(rows, lr)
        rps = 32 // kl
        down_tgs = (lr + rps - 1) // rps
        steps_down = (hc * width // 4) // (kl * 8)
        hdr = (
            "#include <metal_stdlib>\n"
            '#include "mlx/backend/metal/kernels/utils.h"\n'
            "using namespace metal;\n"
            + hcr._header(hc, width, lr, 1e-6)
            + hcr._COMMON
            + src_tpl
            + f"constant constexpr int ROWS = {rows};\n"
            + f"constant constexpr int NV = {nv};\n"
            + f"constant constexpr uint PASSES = {n_passes}u;\n"
            + f"constant constexpr int KL_DOWN = {kl};\n"
            + f"constant constexpr uint DOWN_TGS = {down_tgs}u;\n"
            + f"constant constexpr uint DOWN_BLOCKS = {(lr + 3) // 4}u;\n"
            + f"constant constexpr uint INJECT_BLOCKS = {(hc + 3) // 4}u;\n"
            + "constant constexpr bool INJECT = true;\n"
            + f"constant constexpr int SPLIT_PARTS = {parts};\n"
            + f"constant constexpr int SPLIT_ACCS = {steps_down * 32 * nv};\n"
        )
        code = (
            hdr
            + "\ntemplate <typename T>\n[[kernel]] void check_hc_ds(\n"
            + "    const device T* normed [[buffer(0)]],\n"
            + "    const device T* w_down [[buffer(1)]],\n"
            + "    const device T* w_inject [[buffer(2)]],\n"
            + "    const device T* sigmoid [[buffer(3)]],\n"
            + "    device T* mix [[buffer(4)]],\n"
            + "    device T* inject [[buffer(5)]],\n"
            + "    device T* down_raw [[buffer(6)]],\n"
            + "    device T* inject_raw [[buffer(7)]],\n"
            + "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],\n"
            + "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
            + "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {\n"
            + hcr._DOWN_SPLIT_SOURCE
            + "\n}\n"
            + f'template [[host_name("check_hc_ds")]] [[kernel]] decltype(check_hc_ds<{el}>) check_hc_ds<{el}>;\n'
        )
        _xcrun_metal(code, std="metal3.2")


class TestFlashQmvM9GPU:
    @pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
    @pytest.mark.parametrize("hc,width,lr", [(4, 2560, 320), (4, 2048, 256), (2, 1536, 64)])
    @pytest.mark.parametrize("rows", [4, 6, 8, 9, 12, 15])
    def test_gpu_hc_down_split_bit_exact_copy_windows(self, dtype, hc, width, lr, rows):
        keys = mx.random.split(mx.random.key(8100 + rows + lr), 3)
        normed = (mx.random.normal((rows, hc * width), key=keys[0]) * 1.5).astype(dtype)
        w_down = (mx.random.normal((lr, hc * width), key=keys[1]) * 0.05).astype(dtype)
        w_inj = (mx.random.normal((hc, hc * width), key=keys[2]) * 0.05).astype(dtype)
        sig = hcr.sigmoid_table(dtype)
        want = hcr.down_projection(normed, w_down, w_inj, sig, hc=hc, eps=1e-6, split=False)
        got = hcr.down_projection(normed, w_down, w_inj, sig, hc=hc, eps=1e-6, split=True)
        mx.eval(want, got)
        assert launch_cuts.bits_equal(want[0], got[0]), f"mix mismatch {dtype} ({hc},{width},{lr}) r={rows}"
        assert launch_cuts.bits_equal(want[1], got[1]), f"inject mismatch {dtype} ({hc},{width},{lr}) r={rows}"

    @pytest.mark.parametrize("m,k,n", [(4, 2048, 12352), (4, 2560, 16480), (9, 2560, 13312), (4, 6144, 2560)])
    def test_gpu_nax_q4_single_sg_parity(self, m, k, n):
        x = (mx.random.normal((m, k), key=mx.random.key(8200 + m)) * 0.5).astype(mx.bfloat16)
        wf = (mx.random.normal((n, k), key=mx.random.key(8201 + n)) * 0.04).astype(mx.bfloat16)
        w, sc, bi = mx.quantize(wf, group_size=64, bits=4, mode="affine")
        ref = mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=64, bits=4)
        got = nvq.nax_q4_matmul(x, w, sc, bi, group_size=64, tile_override=(1, 32, 1), nontemporal_w=True)
        mx.eval(ref, got)
        max_abs = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
        assert max_abs <= 0.08, f"({m},{k},{n}) max_abs={max_abs}"
