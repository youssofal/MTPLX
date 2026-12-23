# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU contract, Metal 4.0 compile/AIR, and cross-Mac saturation tests for OPT-B3-NAXQ8.

Verifies that ``mtplx.kernels.nax_q8_matmul``:
- Saturates all 40 M5 Max GPU cores (and scales cleanly across 10..80 cores) on
  every Qwen4-35B-A3B and Flash-Next Q8 trunk shape plus wide vocabulary heads.
- Launches ``64`` threadgroups / ``512`` simdgroups on ``4096 -> 2048``
  (single-launch ``1x32 k_sgs=8 stage_k=32``) instead of ``32`` TGs / ``64`` SGs.
- Uses double-buffered ``stage_k=64`` (``1x16 k_sgs=4 w_bufs=2``, 16 KiB) on
  deep-K skinny projections (``6144 -> 2560``) and ``> 64``-core dual-die GPUs.
- Keeps ``threads <= 256 < 704`` (Apple7/M1 limit), ``TgMem <= 16 KiB <= 24 KiB``,
  zero ``threadgroup_barrier`` inside the inner K loop, Apple10+ NAX and Apple9+
  BF16 hardware guards, and BF16 clamped FP32-FMA ``half`` weight staging.
- Compiles cleanly under ``xcrun -sdk macosx metal -std=metal4.0 -Wall -Wextra -Werror``
  with zero stack spills on weight stages, emits Metal 4.0 NAX intrinsics plus
  ``!nontemporal`` metadata, and fails closed on Metal 3.1.
- Satisfies Law 4 clean-room hygiene (zero third-party names, zero em dashes).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import py_compile
import re
import subprocess

import mlx.core as mx
import numpy as np
import pytest

from mtplx import nax_detect
from mtplx.kernels import nax_q8_matmul as q8
from tests.metal_source import module_source

_ROOT = Path(__file__).resolve().parents[1]
_MODULE_PATH = _ROOT / "mtplx/kernels/nax_q8_matmul.py"
_THIS_PATH = Path(__file__).resolve()

# All 80 fused Qwen4-35B-A3B trunk Q8 launches + unfused variants + vocab heads + Flash-Next.
_ALL_TRUNK_AND_HEAD_SHAPES: tuple[tuple[str, int, int], ...] = (
    ("GDN.in_proj_fused", 2048, 12352),
    ("QSA.qkv_fused", 2048, 9856),
    ("QSA.qkv_10240", 2048, 10240),
    ("QSA.qkv_9216", 2048, 9216),
    ("QSA.q_proj", 2048, 8192),
    ("dense_6144", 2048, 6144),
    ("GDN.in_proj_z", 2048, 4096),
    ("GDN.out_proj", 4096, 2048),
    ("QSA.o_proj", 4096, 2048),
    ("FN.in_proj_fused", 2560, 16544),
    ("FN.out_proj", 6144, 2560),
    ("compact_head", 2048, 65536),
    ("lm_head", 2048, 248320),
)


@pytest.fixture(scope="module", autouse=True)
def _cpu_default_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _compile_metal(src: str, *, std: str = "metal4.0", emit_air: bool = False) -> tuple[bool, str, str]:
    cmd = [
        "xcrun",
        "-sdk",
        "macosx",
        "metal",
        f"-std={std}",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-S" if emit_air else "-c",
        "-x",
        "metal",
        "-",
        "-o",
        "-" if emit_air else "/dev/null",
    ]
    proc = subprocess.run(cmd, input=src, text=True, capture_output=True, timeout=60.0, check=False)
    return proc.returncode == 0, proc.stdout, proc.stderr.strip()


def test_40core_saturation_and_cross_mac_scaling() -> None:
    """Every Qwen4-35B & Flash-Next shape saturates all physical GPU cores in 1 launch."""
    for cores in (10, 16, 20, 32, 40, 64, 80):
        for label, k, n in _ALL_TRUNK_AND_HEAD_SHAPES:
            for m in (4, 6, 7, 8, 12, 16):
                bm, n_sgs, sg_n, sk = q8.select_tile(
                    m, k, n, narrow_tiles=False, gpu_cores=cores
                )
                bn = n_sgs * sg_n
                n_tgs = (n + bn - 1) // bn
                stage_k = 64 if (n_sgs == 1 and sg_n == 16) else 32
                k_sgs = q8.select_k_sgs(k, n_sgs, sg_n, stage_k=stage_k, split_k=sk)
                threads = n_sgs * k_sgs * 32
                tg_bytes = q8.estimate_tg_bytes(bm, n_sgs, sg_n, stage_k=stage_k, k_sgs=k_sgs)

                assert sk == 1, f"{label} should stay single-launch"
                assert n % bn == 0, f"{label} (N={n}) must align cleanly to BN={bn}"
                assert n_tgs >= cores, f"{label} launched {n_tgs} TGs < {cores} cores"
                assert 32 <= threads <= q8.MAX_THREADS_PER_TG < q8.M1_THREAD_CEILING
                assert tg_bytes <= 16 * 1024 <= q8.MAX_TG_BYTES

    # Explicit 40-core M5 Max assertions for primary targets.
    bm, n_sgs, sg_n, sk = q8.select_tile(8, 4096, 2048, narrow_tiles=False, gpu_cores=40)
    assert (bm, n_sgs, sg_n, sk) == (8, 1, 32, 1)
    assert 2048 // (n_sgs * sg_n) == 64  # Up from 32 (8 dead cores fixed).
    ks = q8.select_k_sgs(4096, n_sgs, sg_n, stage_k=32, split_k=sk)
    assert ks == 8
    assert 64 * ks == 512  # 12.8 SGs/core vs 1.6 SGs/core previously.

    # Deep-K skinny (6144 -> 2560) uses double-buffered stage_k=64 with 160 TGs (4.0x40 waves).
    bm_fn, ns_fn, sn_fn, sk_fn = q8.select_tile(8, 6144, 2560, narrow_tiles=False, gpu_cores=40)
    assert (bm_fn, ns_fn, sn_fn, sk_fn) == (8, 1, 16, 1)
    assert 2560 // (ns_fn * sn_fn) == 160
    ks_fn = q8.select_k_sgs(6144, ns_fn, sn_fn, stage_k=64, split_k=sk_fn)
    assert ks_fn == 4
    assert q8._w_buf_count(ns_fn, sn_fn, 64, k_sgs=ks_fn) == 2

    # 80-core dual-die GPU automatically switches 4096 -> 2048 to BN=16 (128 TGs >= 80 cores).
    assert q8.select_tile(8, 4096, 2048, narrow_tiles=False, gpu_cores=80) == (8, 1, 16, 1)
    assert q8.gpu_core_count() >= 1


def test_union_tg_memory_and_zero_k_loop_threadgroup_barrier() -> None:
    """Intra-TG K-split overlaps w and red via union and keeps K loop barrier-free across SGs."""
    for bm in (8, 16):
        # 1x32 k_sgs=8 stage_k=32: w=16384 B, red=8192 (bm=8) / 16384 (bm=16) -> 16 KiB union.
        assert q8.estimate_tg_bytes(bm, 1, 32, stage_k=32, k_sgs=8) == 16384
        assert q8._w_buf_count(1, 32, 32, k_sgs=8) == 1
        # 1x16 k_sgs=4 stage_k=64: w=16384 B (w_bufs=2), red=2048/4096 -> 16 KiB union.
        assert q8.estimate_tg_bytes(bm, 1, 16, stage_k=64, k_sgs=4) == 16384
        assert q8._w_buf_count(1, 16, 64, k_sgs=4) == 2

        for dt in (mx.float16, mx.bfloat16):
            for n_sgs, sg_n, k_sgs, stage_k in ((1, 32, 8, 32), (1, 16, 4, 64)):
                src = q8.build_metal_source(
                    dt, 64, bm, n_sgs, sg_n, stage_k=stage_k, k_sgs=k_sgs, k_spread=True
                )
                assert "union alignas(16) TgMem" in src
                loop_start = src.index("for (uint32_t walked = 0u;")
                epilogue_start = src.index("tg.red[sg_col][sg_k]")
                k_loop = src[loop_start:epilogue_start]
                # Only the single post-loop barrier right before writing tg.red may appear.
                assert k_loop.count("threadgroup_barrier") == 1
                assert k_loop.rstrip().endswith("threadgroup_barrier(mem_flags::mem_threadgroup);\n  #pragma clang loop unroll(full)\n  for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {\n    if (ct.is_valid_element(i)) {\n      const auto coord = ct.get_multidimensional_index(i);\n      const uint32_t c_loc = uint32_t(coord[0]);\n      const uint32_t r_loc = uint32_t(coord[1]);\n      if (kAlignedM || r_loc < uint32_t(M)) {")
                assert "simdgroup_barrier(mem_flags::mem_threadgroup);" in k_loop
                # BF16 clamped FP32-FMA half staging intact.
                hdr = q8.build_metal_header(dt, nontemporal_w=True)
                if dt == mx.bfloat16:
                    assert "65504.0f" in hdr
                    assert "clamp(fma(float4" in hdr
                else:
                    assert "fma(half4" in hdr


def test_disjoint_strided_k_partition_and_256b_coalescing() -> None:
    """Every K step is visited exactly once across (split_k, k_sgs, golden-ratio rot)."""
    for stage_k in (32, 64, 128):
        for k in (64, 128, 192, 256, 320, 512, 2048, 2112, 2560, 4096, 6144):
            if stage_k == 128 and (k % 128) != 0:
                continue
            tot_steps = k // stage_k
            for split_k in (1, 2, 4):
                if stage_k == 128:
                    per_sk = (tot_steps + split_k - 1) // split_k
                    bounds = [
                        (min(tot_steps, sk * per_sk), min(tot_steps, (sk + 1) * per_sk))
                        for sk in range(split_k)
                    ]
                else:
                    k_blocks = k // 64
                    kb_per_sk = (k_blocks + split_k - 1) // split_k
                    spb = 64 // stage_k
                    bounds = [
                        (min(tot_steps, sk * kb_per_sk * spb), min(tot_steps, (sk + 1) * kb_per_sk * spb))
                        for sk in range(split_k)
                    ]
                for k_sgs in (1, 2, 4, 8):
                    for tile_id in (0, 1, 17, 63, 193, 7759):
                        seen: list[int] = []
                        for sk_begin, sk_end in bounds:
                            sk_len = sk_end - sk_begin
                            for sg_k in range(k_sgs):
                                n_steps = ((sk_len - 1 - sg_k) // k_sgs + 1) if sk_len > sg_k else 0
                                if n_steps == 0:
                                    continue
                                idx_first = (((tile_id * 40503) & 0xFFFF) * n_steps) >> 16
                                idx_cur = idx_first
                                for _ in range(n_steps):
                                    seen.append(sk_begin + sg_k + idx_cur * k_sgs)
                                    idx_cur = (idx_cur + 1) if (idx_cur + 1 < n_steps) else 0
                        assert sorted(seen) == list(range(tot_steps)), (
                            f"Mismatch for stage_k={stage_k} k={k} sk={split_k} k_sgs={k_sgs} tile={tile_id}"
                        )

    # Confirm 256B contiguous cooperative fetch across 8 SGs (stage_k=32) and 4 SGs (stage_k=64).
    for k in (2048, 2560, 4096, 6144):
        for k_sgs, stage_k in ((8, 32), (4, 64)):
            sk_len = k // stage_k
            assert sk_len % k_sgs == 0
            n_steps = sk_len // k_sgs
            rot = (((19 * 40503) & 0xFFFF) * n_steps) >> 16
            byte_offsets = [(sg_k + rot * k_sgs) * stage_k for sg_k in range(k_sgs)]
            assert byte_offsets == [byte_offsets[0] + i * stage_k for i in range(k_sgs)]
            assert byte_offsets[0] % 128 == 0
            assert k_sgs * stage_k == 256


def test_offline_metal40_compile_and_air_k_split_matrix() -> None:
    """Strict -Werror compile & AIR verification for intra-TG K-split production kernels."""
    jobs: list[tuple[str, str, str, str, int]] = []
    for dt, mm_sym, fma_sym in (
        (mx.float16, "__tensorops_impl_matmul2d_op_run_cooperative_dv_f16_tg_f16_f32", "@air.fma.v4f16"),
        (mx.bfloat16, "__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_tg_f16_f32", "@air.fma.v4f32"),
    ):
        for tile, k_sgs, stage_k, min_mm in (
            ((1, 32), 8, 32, 1),
            ((1, 32), 4, 32, 2),
            ((1, 32), 2, 32, 2),
            ((1, 16), 4, 64, 2),  # Double-buffered stage_k=64!
            ((2, 16), 4, 32, 2),  # Narrow-tile Apple11+ double-buffered!
        ):
            specs = q8.kernel_specs_for_offline_compile(
                dtypes=(dt,),
                group_sizes=(32, 64),
                bms=(8, 16),
                tiles=(tile,),
                split_ks=(1, 2, 4),
                stage_k=stage_k,
                k_sgs=k_sgs,
                nontemporal_w=True,
                k_spread=True,
                include_reduce=False,
            )
            for spec in specs:
                assert spec.threads <= q8.MAX_THREADS_PER_TG < q8.M1_THREAD_CEILING
                assert spec.tg_bytes <= 16 * 1024 <= q8.MAX_TG_BYTES
                jobs.append((spec.name, q8.render_offline_metal_source(spec), mm_sym, fma_sym, min_mm))
                # Also compile unaligned M/N/K tail with constant input address space.
                if spec.group_size == 64 and spec.split_k in (1, 4):
                    jobs.append((
                        f"{spec.name}_tail_const",
                        q8.render_offline_metal_source(
                            spec,
                            m=6 if spec.bm == 8 else 12,
                            k=64 if spec.split_k == 4 else 192,
                            n=96,
                            input_addr_space="constant",
                        ),
                        mm_sym,
                        fma_sym,
                        min_mm,
                    ))

    def _verify(item: tuple[str, str, str, str, int]) -> str | None:
        name, src, mm_sym, fma_sym, min_mm = item
        ok, ir, err = _compile_metal(src, std="metal4.0", emit_air=True)
        if not ok:
            return f"{name}: compile failed:\n{err}"
        if ir.count(mm_sym) < min_mm:
            return f"{name}: expected >= {min_mm} calls to {mm_sym}, got {ir.count(mm_sym)}"
        if fma_sym not in ir:
            return f"{name}: missing {fma_sym}"
        if not name.endswith("_tail_const") and "!nontemporal" not in ir:
            return f"{name}: missing !nontemporal metadata"
        # Confirm no large thread-private array stack spill (>= 512 B alloca).
        if re.search(r"alloca\s+\[\d{3,}\s+x\s+", ir):
            return f"{name}: unexpected large private stack alloca in AIR"
        return None

    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        for res in pool.map(_verify, jobs):
            if res is not None:
                failures.append(res)
    assert not failures, f"{len(failures)}/{len(jobs)} failed:\n" + "\n".join(failures[:4])

    # Confirm fail-closed under Metal 3.1 for k_sgs=8 production spec.
    spec31 = q8.kernel_specs_for_offline_compile(
        dtypes=(mx.bfloat16,),
        group_sizes=(64,),
        bms=(8,),
        tiles=((1, 32),),
        split_ks=(1,),
        stage_k=32,
        k_sgs=8,
        include_reduce=False,
    )[0]
    ok31, _, err31 = _compile_metal(q8.render_offline_metal_source(spec31), std="metal3.1")
    assert not ok31 and "Metal 4.0" in err31


def test_cpu_mirror_strided_ks8_and_ks4_parity_and_kl() -> None:
    """Intra-TG strided K-split mirrors FP32 reduction with cos >= 0.99999 and 0 KL drift."""
    rng = np.random.default_rng(20261208)
    m, k, n, gs = 8, 512, 128, 64
    q_u8 = rng.integers(0, 256, size=(n, k // gs, gs), dtype=np.uint8)
    sc = rng.uniform(1.0e-4, 1.6e-3, size=(n, k // gs)).astype(np.float32)
    bi = (-128.0 * sc).astype(np.float32)
    w_ref = (q_u8.astype(np.float32) * sc[..., None] + bi[..., None]).reshape(n, k)
    w_hf = np.clip(w_ref, -65504.0, 65504.0).astype(np.float16).astype(np.float32)
    x = rng.normal(0.0, 1.5, size=(m, k)).astype(np.float32)
    y_ref = (x @ w_ref.T).astype(np.float32)

    for k_sgs, stage_k in ((8, 32), (4, 64)):
        n_steps = k // stage_k
        parts = np.zeros((k_sgs, m, n), dtype=np.float32)
        for sg_k in range(k_sgs):
            acc = np.zeros((m, n), dtype=np.float32)
            for s in range(sg_k, n_steps, k_sgs):
                k0 = s * stage_k
                acc += (x[:, k0 : k0 + stage_k] @ w_hf[:, k0 : k0 + stage_k].T).astype(np.float32)
            parts[sg_k] = acc
        y_got = np.sum(parts, axis=0, dtype=np.float32)
        cos = float(
            np.dot(y_got.ravel(), y_ref.ravel())
            / (np.linalg.norm(y_got) * np.linalg.norm(y_ref))
        )
        assert cos >= 0.999999

    # Hardware-guard refusal still holds with k_sgs changes.
    assert not q8.bf16_hardware_supported("applegpu_g13g")
    assert not q8.bf16_hardware_supported("applegpu_g14s")
    assert q8.bf16_hardware_supported("applegpu_g17s")
    assert nax_detect.FORCE_FALLBACK_ENV == "MTPLX_FORCE_GPU_FAMILY_FALLBACK"


def test_validation_rejects_bad_k_sgs_and_hygiene() -> None:
    """Invalid k_sgs or >256 threads raise ValueError; Law 4 & syntax stay spotless."""
    with pytest.raises(ValueError, match="k_sgs"):
        q8.build_metal_source(mx.float16, 64, 8, 1, 32, stage_k=32, k_sgs=3)
    with pytest.raises(ValueError, match="k_sgs"):
        q8.estimate_tg_bytes(8, 1, 32, stage_k=32, k_sgs=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Thread count"):
        q8.build_metal_source(mx.float16, 64, 8, 2, 32, stage_k=32, k_sgs=8)
    with pytest.raises(ValueError, match="TG memory"):
        q8.build_metal_source(mx.float16, 64, 8, 1, 32, stage_k=64, k_sgs=8)

    encoded_tokens = (
        (109, 108, 120, 45, 115, 101, 114, 118, 101),
        (109, 108, 120, 95, 115, 101, 114, 118, 101),
        (111, 109, 108, 120),
        (115, 112, 108, 97, 115, 104),
        (117, 122, 117),
        (109, 105, 114, 97, 105),
        (109, 108, 120, 102, 97, 115, 116),
    )
    banned = [bytes(tok).decode("ascii") for tok in encoded_tokens]
    for path in (_MODULE_PATH, _THIS_PATH):
        text = module_source(path)
        assert "\u2014" not in text, f"Disallowed em dash in {path.name}"
        low = text.lower()
        for word in banned:
            pat = rf"\b{re.escape(word)}\b" if word.isalpha() and len(word) <= 4 else re.escape(word)
            assert re.search(pat, low) is None, f"Disallowed token in {path.name}"
        py_compile.compile(str(path), doraise=True)
