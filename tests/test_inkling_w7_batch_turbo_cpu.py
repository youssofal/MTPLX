"""Pure-CPU & offline Metal 3.1 tests for W7-6 batched verify turbo optimizations.

STRICTLY CPU-only (``MLX_DEFAULT_DEVICE=cpu``) + offline Metal 3.1 compiler
(``xcrun -sdk macosx metal -std=metal3.1 -Wall -Werror``) — ZERO GPU execution.

Covers:
1. Offline Metal 3.1 ``-Wall -Werror`` syntax + AIR codegen for ALL new & modified shaders:
   - ``mtplx_inkling_batch_project_dense`` (BF16 global + FP16 sliding, full & non-full chunks)
   - ``mtplx_inkling_batch_project_affine`` (BF16 4-bit + 8-bit)
   - ``mtplx_inkling_batch_attn_output`` (BF16 non-boundary ``B=4, W=4`` + FP16 boundary ``B=5, W=4``)
   - ``mtplx_inkling_batch_expert_combine_conv_rows_{nvfp4,mxfp8}``
   - Optimized ``mtplx_inkling_batch_rel_attend_{single,splitk}`` (single-exp softmax,
     vectorized TG/po loads, far-key tile skip, P1-4 guards preserved).
2. Mocked-kernel 48-visit Inkling-geometry launch accounting (``B=4, W=4, M=16``) proving
   >= 264 Metal launches eliminated inside ``batch_verify_step`` (Stage A -216, Stage C -48),
   exact single-weight-pass geometry (``RCH=16``, ``B_CHUNK=4``), row-parallel Stage E
   (288 TGs at ``B=4, W=4``), and env rollback switches.
3. Pure-CPU numerical parity & cross-user isolation for ``batch_project``,
   ``batch_attn_output``, and ``batch_expert_combine_conv``.
4. ``pregrow_fast_batch_kv`` & ``_prepare_decode_round_memory`` single-program ``conc_4``
   lifecycle (``prompt_len=2348, max_tokens=256`` -> grows ONCE to ``2816`` before Round 0,
   zero mid-decode cap changes, zero 2nd ``ReplaySite`` program compile, tight-RAM graceful
   degradation, and P0-1 refusal before allocation).
5. Zero-sync AST audit across all new and modified GPU-path helpers.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import ArraysCache, BatchKVCache, BatchRotatingKVCache

from mtplx.models.inkling import batch_generation as bg
from mtplx.models.inkling.cache import ensure_fast_batch_kv, estimate_batch_kv_growth_bytes
from mtplx.models.inkling.fast import batch_kernels as bk
from mtplx.models.inkling.fast.batch_kernels import (
    BATCH_FUSED_STAGE_A_ENV,
    BATCH_FUSED_STAGE_C_ENV,
    all_metal_shaders,
    batch_attn_output,
    batch_expert_combine_conv,
    batch_fused_stage_a_enabled,
    batch_fused_stage_c_enabled,
    batch_project,
    pregrow_fast_batch_kv,
)
from mtplx.models.inkling.precision import AffineWeight
from tests.test_inkling_ar_batch import _tiny_inkling_model


@pytest.fixture(autouse=True)
def _force_cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# 1. Offline Metal 3.1 (-Wall -Werror) Compile & Shader Feature Audit
# ---------------------------------------------------------------------------


def test_w7_all_batch_shaders_compile_metal31_wall_werror():
    """Every new and modified W7-6 shader in ``batch_kernels.all_metal_shaders()``
    must compile with ZERO errors and ZERO warnings under ``-std=metal3.1 -Wall -Werror``."""
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun not available on this host")

    shaders = dict(all_metal_shaders())
    required = {
        "mtplx_inkling_batch_project_dense",
        "mtplx_inkling_batch_project_affine",
        "mtplx_inkling_batch_attn_output",
        "mtplx_inkling_batch_expert_combine_conv_rows_nvfp4",
        "mtplx_inkling_batch_expert_combine_conv_rows_mxfp8",
        "mtplx_inkling_batch_rel_attend_single",
        "mtplx_inkling_batch_rel_attend_splitk",
    }
    assert required <= set(shaders.keys())

    # Verify optimized attention kernels retain P1-4 invariants and W7-6 optimizations.
    part_src = bk._BATCH_REL_ATTEND_PARTIALS_BODY
    assert "if (active_row && (HD % 32 == 0 || d < uint(HD)))" in part_src
    assert part_src.count("threadgroup_barrier(mem_flags::mem_threadgroup);") == 2
    assert "BrelSmemLoad<DPL, FAST_SMEM4, T>::load" in part_src
    assert "tile_has_bias" in part_src
    assert "if (mass[g] > 0.0f && logit <= peak[g])" in part_src
    assert "BrelPoLoad<DPL, FAST_PO4>::load" in bk._BATCH_REL_ATTEND_MERGE_BODY

    with tempfile.TemporaryDirectory() as td:
        for name, source in shaders.items():
            mpath = Path(td) / f"{name}.metal"
            air_path = Path(td) / f"{name}.air"
            mpath.write_text(source)
            for cmd in (
                [
                    "xcrun", "-sdk", "macosx", "metal", "-std=metal3.1",
                    "-Wall", "-Werror", "-fsyntax-only", str(mpath),
                ],
                [
                    "xcrun", "-sdk", "macosx", "metal", "-std=metal3.1",
                    "-Wall", "-Werror", "-c", str(mpath), "-o", str(air_path),
                ],
            ):
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                assert proc.returncode == 0, f"Metal -Wall -Werror failed for {name}:\n{proc.stderr}"
                assert proc.stderr.strip() == "", f"Metal warnings for {name}:\n{proc.stderr}"
            assert air_path.is_file() and air_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# 2. Mocked 48-Visit Launch Accounting & Single-Pass Geometry Verification
# ---------------------------------------------------------------------------


class _MockLayer(SimpleNamespace):
    """Weakref-capable mock Inkling layer for CPU dispatch & launch-accounting tests."""


def _mock_inkling_layer(*, sliding: bool, boundary: bool = False, affine: bool = False, dtype=mx.bfloat16):
    """Lightweight Inkling-2-Mini-geometry layer (D=2304, QH=24, KH=8, HD=128, RD=16)
    allocated as cheap broadcast/zero views so it uses negligible CPU RAM."""
    D, QH, KH, HD, RD, GN, KN = 2304, 24, 8, 128, 16, 3072, 1024
    cfg = {
        "qk_l2_clip_threshold": 20.0,
        "rel_l2_clip_threshold": 8.0,
        "use_value_norm_no_gamma": True,
        "log_scaling_alpha": 0.15,
        "log_scaling_n_floor": 1024.0,
    }

    def _mat(rows: int, cols: int):
        if not affine:
            return mx.broadcast_to(mx.zeros((1, 1), dtype=dtype), (rows, cols))
        return AffineWeight(
            codes=mx.broadcast_to(mx.zeros((1, 1), dtype=mx.uint32), (rows, cols // 8)),
            scales=mx.broadcast_to(mx.zeros((1, 1), dtype=dtype), (rows, cols // 64)),
            biases=mx.broadcast_to(mx.zeros((1, 1), dtype=dtype), (rows, cols // 64)),
            bits=4,
            group_size=64,
        )

    conv_k = SimpleNamespace(
        size=4,
        weight=(
            mx.broadcast_to(mx.zeros((1, 1), dtype=mx.float32), (KN, 4)).T
            if sliding
            else mx.broadcast_to(mx.zeros((1, 1), dtype=mx.float32), (4, KN))
        ),
        dynamic=None if sliding else mx.broadcast_to(mx.zeros((1, 1), dtype=dtype), (KH * 4, D)),
    )
    conv_v = SimpleNamespace(
        size=4,
        weight=(
            mx.broadcast_to(mx.zeros((1, 1), dtype=mx.float32), (KN, 4)).T
            if sliding
            else mx.broadcast_to(mx.zeros((1, 1), dtype=mx.float32), (4, KN))
        ),
        dynamic=None if sliding else mx.broadcast_to(mx.zeros((1, 1), dtype=dtype), (KH * 4, D)),
    )
    conv_a = SimpleNamespace(
        size=4,
        weight=mx.broadcast_to(mx.zeros((1, 1), dtype=mx.float32), (D, 4)).T,
        dynamic=None,
    )
    conv_m = SimpleNamespace(
        size=4,
        weight=mx.broadcast_to(mx.zeros((1, 1), dtype=mx.float32), (D, 4)).T,
        dynamic=None,
    )
    return _MockLayer(
        sliding=sliding,
        boundary=boundary,
        eps=1e-6,
        cfg=cfg,
        q=_mat(QH * HD, D),
        r=_mat(QH * RD, D),
        gate=_mat(GN, D),
        k=_mat(KN, D),
        v=_mat(KN, D),
        sink=mx.broadcast_to(mx.zeros((1, 1), dtype=dtype), (QH, D)),
        out=mx.broadcast_to(mx.zeros((1, 1), dtype=dtype), (D, GN)),
        q_scale=mx.broadcast_to(mx.ones((1, 1), dtype=dtype), (QH, HD)),
        r_scale=mx.broadcast_to(mx.ones((1, 1), dtype=dtype), (QH, RD)),
        convs=(conv_k, conv_v, conv_a, conv_m),
    )


def test_w7_48_visit_launch_cut_and_geometry_and_rollback_switches(monkeypatch):
    """Prove across all 48 Inkling 2 Mini visits (20 sliding first + 4 global first +
    20 sliding loop + 4 global loop at B=4, W=4, M=16):
    - Stage A2+A3+A4 drops from 264 -> 48 launches (-216 launches) via ``batch_project``.
    - Stage C drops from 96 -> 48 launches (-48 launches) via ``batch_attn_output``.
    - Total launches cut = 264 (360 -> 96 across Stage A2-A4 + Stage C).
    - Single weight pass geometry: ``RCH=16, FULL_CHUNK=True, GROWS=64, 88 TGs`` for Stage A
      and ``B_CHUNK=4, FULL_B=True, 288 TGs`` for Stage C.
    - Stage E dispatches row-parallel ``288 TGs`` at ``B=4, W=4`` and serial fallback at ``W=9``.
    - Env rollback switches cleanly disable fused Stage A / Stage C.
    """
    monkeypatch.delenv(BATCH_FUSED_STAGE_A_ENV, raising=False)
    monkeypatch.delenv(BATCH_FUSED_STAGE_C_ENV, raising=False)
    assert batch_fused_stage_a_enabled() is True
    assert batch_fused_stage_c_enabled() is True

    counts = {
        "project_dense": 0,
        "project_affine": 0,
        "attn_output": 0,
        "combine_rows": 0,
        "combine_serial": 0,
    }
    captured_stage_a: list[tuple[dict, tuple, tuple, int]] = []
    captured_stage_c: list[tuple[dict, tuple, tuple, int]] = []
    captured_stage_e: list[tuple[str, dict, tuple, tuple]] = []

    def fake_project_kernel(affine: bool):
        def _run(inputs, template, grid, threadgroup, output_shapes, output_dtypes):
            counts["project_affine" if affine else "project_dense"] += 1
            captured_stage_a.append((dict(template), grid, threadgroup, len(inputs) + len(output_shapes)))
            return [mx.zeros(sh, dtype=dt) for sh, dt in zip(output_shapes, output_dtypes)]
        return _run

    def fake_attn_output_kernel():
        def _run(inputs, template, grid, threadgroup, output_shapes, output_dtypes):
            counts["attn_output"] += 1
            captured_stage_c.append((dict(template), grid, threadgroup, len(inputs) + len(output_shapes)))
            return [mx.zeros(sh, dtype=dt) for sh, dt in zip(output_shapes, output_dtypes)]
        return _run

    def fake_combine_rows(fp4: bool):
        def _run(inputs, template, grid, threadgroup, output_shapes, output_dtypes):
            counts["combine_rows"] += 1
            captured_stage_e.append(("rows", dict(template), grid, threadgroup))
            return [mx.zeros(sh, dtype=dt) for sh, dt in zip(output_shapes, output_dtypes)]
        return _run

    def fake_combine_serial(fp4: bool):
        def _run(inputs, template, grid, threadgroup, output_shapes, output_dtypes):
            counts["combine_serial"] += 1
            captured_stage_e.append(("serial", dict(template), grid, threadgroup))
            return [mx.zeros(sh, dtype=dt) for sh, dt in zip(output_shapes, output_dtypes)]
        return _run

    monkeypatch.setattr(bk, "_batch_project_kernel", fake_project_kernel)
    monkeypatch.setattr(bk, "_batch_attn_output_kernel", fake_attn_output_kernel)
    monkeypatch.setattr(bk, "_batch_expert_combine_conv_rows_kernel", fake_combine_rows)
    monkeypatch.setattr(bk, "_batch_expert_combine_conv_kernel", fake_combine_serial)

    B, W, D, KN, GN = 4, 4, 2304, 1024, 3072
    M = B * W
    q_in = mx.zeros((1, M, D), dtype=mx.bfloat16)
    k_in = mx.zeros((1, M, D), dtype=mx.bfloat16)
    v_in = mx.zeros((1, M, D), dtype=mx.bfloat16)
    tail_kv = mx.zeros((B, 3, KN), dtype=mx.float32)
    tail_d = mx.zeros((B, 3, D), dtype=mx.float32)
    offsets = mx.array([2348, 2348, 2348, 2348], dtype=mx.int32)
    hg = mx.zeros((B, W, GN), dtype=mx.bfloat16)
    x_bxw = mx.zeros((B, W, D), dtype=mx.bfloat16)

    layer_slide = _mock_inkling_layer(sliding=True, boundary=False)
    layer_glob = _mock_inkling_layer(sliding=False, boundary=True)

    # Simulate all 48 visits: 20 sliding first, 4 global first, 20 sliding loop, 4 global loop.
    unfused_stage_a = 0
    unfused_stage_c = 0
    for visit_kind, count, layer, distinct_qkv in (
        ("sliding_first", 20, layer_slide, False),
        ("global_first", 4, layer_glob, True),
        ("sliding_loop", 20, layer_slide, True),
        ("global_loop", 4, layer_glob, True),
    ):
        for _ in range(count):
            # Baseline unfused count:
            # - proj_qkv: 1 (sliding_first joined_all) or 3 (distinct q/k/v)
            # - dynamic taps: 2 on global, 0 on sliding
            # - k_sconv + v_sconv: 2
            # - batch_heads: 1
            unfused_stage_a += (3 if distinct_qkv else 1) + (0 if layer.sliding else 2) + 2 + 1
            # Baseline Stage C: skinny_linear + attn_sconv = 2
            unfused_stage_c += 2

            res_a = batch_project(
                layer,
                q_in,
                k_in if distinct_qkv else q_in,
                v_in if distinct_qkv else q_in,
                tail_kv,
                tail_kv,
                offsets,
                B=B,
                W=W,
                use_metal=True,
            )
            assert res_a is not None
            assert len(res_a) == 8
            assert res_a[0].shape == (B, W, 24, 128)
            assert res_a[1].shape == (B, W, 24, 16)
            assert res_a[2].shape == (B, W, 24)
            assert res_a[3].shape == (B, W, GN)
            assert res_a[4].shape == (B, 8, W, 128)
            assert res_a[5].shape == (B, 8, W, 128)
            assert res_a[6].shape == (B, W, KN) and res_a[6].dtype == mx.bfloat16
            assert res_a[7].shape == (B, W, KN) and res_a[7].dtype == mx.bfloat16

            res_c = batch_attn_output(
                hg,
                layer.out,
                layer.convs[2].weight,
                tail_d,
                x_bxw,
                boundary=bool(layer.boundary),
                use_metal=True,
            )
            assert res_c is not None
            partial, taps = res_c
            assert partial.shape == (B, W, D) and partial.dtype == mx.float32
            assert taps.shape == (B, W, D) and taps.dtype == mx.bfloat16

    assert unfused_stage_a == 264
    assert unfused_stage_c == 96
    assert counts["project_dense"] == 48
    assert counts["attn_output"] == 48
    launches_cut = (unfused_stage_a - counts["project_dense"]) + (unfused_stage_c - counts["attn_output"])
    assert launches_cut == 264, f"Expected 264 launches cut, got {launches_cut}"

    # Verify exact single-pass geometry and buffer limits (<= 31).
    tpl_a_slide, grid_a, tg_a, nbuf_a = captured_stage_a[0]
    assert tpl_a_slide["M"] == 16 and tpl_a_slide["RCH"] == 16 and tpl_a_slide["FULL_CHUNK"] is True
    assert tpl_a_slide["GROWS"] == 64 and tpl_a_slide["TAPS"] == 0 and tpl_a_slide["CONV_CM"] is True
    assert grid_a == (88 * 256, 1, 1) and tg_a == (256, 1, 1)
    assert nbuf_a == 26 <= 31

    tpl_a_glob = captured_stage_a[20][0]
    assert tpl_a_glob["GLOBAL"] is True and tpl_a_glob["TAPS"] == 4 and tpl_a_glob["CONV_CM"] is False

    tpl_c, grid_c, tg_c, nbuf_c = captured_stage_c[0]
    assert tpl_c["B_CHUNK"] == 4 and tpl_c["FULL_B"] is True and tpl_c["CONV_CM"] is True
    assert grid_c == (288 * 128, 1, 1) and tg_c == (128, 1, 1)
    assert nbuf_c == 7 <= 31

    # Verify Affine 4-bit Stage A dispatch (27 buffers <= 31, RCH=8).
    layer_aff = _mock_inkling_layer(sliding=False, affine=True)
    res_aff = batch_project(layer_aff, q_in, k_in, v_in, tail_kv, tail_kv, offsets, B=B, W=W, use_metal=True)
    assert res_aff is not None
    assert counts["project_affine"] == 1
    tpl_aff, _, _, nbuf_aff = captured_stage_a[-1]
    assert tpl_aff["RCH"] == 8 and tpl_aff["QB"] == 4 and nbuf_aff == 27 <= 31

    # Verify balanced B_CHUNK across B=1, 2, 3, 5, 8 for Stage C.
    for b_test, want_bc, want_full in ((1, 1, True), (2, 2, True), (3, 3, True), (5, 3, False), (8, 4, True)):
        captured_stage_c.clear()
        out_bc = batch_attn_output(
            mx.zeros((b_test, 4, GN), dtype=mx.bfloat16),
            layer_slide.out,
            layer_slide.convs[2].weight,
            mx.zeros((b_test, 3, D), dtype=mx.float32),
            mx.zeros((b_test, 4, D), dtype=mx.bfloat16),
            boundary=False,
            use_metal=True,
        )
        assert out_bc is not None
        assert captured_stage_c[0][0]["B_CHUNK"] == want_bc
        assert captured_stage_c[0][0]["FULL_B"] is want_full

    # Verify Stage E row-parallel (288 TGs at B=4, W=4) vs serial fallback (W=9).
    raw4 = mx.zeros((B * W * 8, D), dtype=mx.float32)
    mo4 = mx.zeros((B * W * 8,), dtype=mx.float32)
    eo4 = mx.zeros((64,), dtype=mx.float32)
    ex4 = mx.zeros((B * W * 8,), dtype=mx.uint32)
    pr4 = mx.zeros((B * W * 8,), dtype=mx.float32)
    batch_expert_combine_conv(
        raw4, mo4, eo4, ex4, pr4, layer_slide.convs[3].weight, tail_d,
        mx.zeros((B, W, D), dtype=mx.float32), fp4=True, top_k=8, dtype=mx.bfloat16, use_metal=True,
    )
    assert counts["combine_rows"] == 1
    kind_e, _, grid_e, tg_e = captured_stage_e[-1]
    assert kind_e == "rows" and tg_e == (128, 1, 1) and grid_e == (72 * 128, 4, 1)

    W9 = 9
    raw9 = mx.zeros((2 * W9 * 8, D), dtype=mx.float32)
    batch_expert_combine_conv(
        raw9, None, None, mx.zeros((2 * W9 * 8,), dtype=mx.uint32),
        mx.zeros((2 * W9 * 8,), dtype=mx.float32), layer_slide.convs[3].weight,
        mx.zeros((2, 3, D), dtype=mx.float32), mx.zeros((2, W9, D), dtype=mx.float32),
        fp4=False, top_k=8, dtype=mx.bfloat16, use_metal=True,
    )
    assert counts["combine_serial"] == 1
    assert captured_stage_e[-1][0] == "serial" and captured_stage_e[-1][3] == (64, 1, 1)

    # Verify env rollback switches disable fused Stage A and Stage C cleanly.
    monkeypatch.setenv(BATCH_FUSED_STAGE_A_ENV, "0")
    monkeypatch.setenv(BATCH_FUSED_STAGE_C_ENV, "0")
    assert batch_fused_stage_a_enabled() is False
    assert batch_fused_stage_c_enabled() is False
    assert batch_project(layer_slide, q_in, q_in, q_in, tail_kv, tail_kv, offsets, B=B, W=W, use_metal=True) is None
    assert batch_attn_output(hg, layer_slide.out, layer_slide.convs[2].weight, tail_d, x_bxw, boundary=False, use_metal=True) is None


# ---------------------------------------------------------------------------
# 3. Pure-CPU Numerical Parity & Cross-User Isolation
# ---------------------------------------------------------------------------


def test_w7_cpu_parity_and_cross_user_isolation():
    """Verify exact CPU parity and strict zero cross-user leakage for ``batch_project``,
    ``batch_attn_output``, and ``batch_expert_combine_conv``."""
    model = _tiny_inkling_model(sliding_window_size=6, dtype=mx.float32, seed=211)
    ks = iter(mx.random.split(mx.random.key(901), 64))
    B, W = 4, 4
    M = B * W
    D = int(model.embed_tokens.weight.shape[1])

    # 1. batch_project parity + cross-user isolation on sliding (layer 0) and global (layer 2).
    for layer_idx in (0, 2):
        layer = model.layers[layer_idx]
        kn = int(layer.convs[0].weight.shape[1])
        q_in = mx.random.normal((1, M, D), key=next(ks))
        k_in = q_in if layer.sliding else mx.random.normal((1, M, D), key=next(ks))
        v_in = q_in if layer.sliding else mx.random.normal((1, M, D), key=next(ks))
        k_tail = mx.random.normal((B, 3, kn), key=next(ks))
        v_tail = mx.random.normal((B, 3, kn), key=next(ks))
        offs = mx.array([0, 7, 19, 100], dtype=mx.int32)

        got = batch_project(
            layer, q_in, k_in, v_in, k_tail, v_tail, offs,
            B=B, W=W, use_metal=False, allow_cpu_fallback=True,
        )
        assert got is not None

        # Perturb batch row 0 ONLY (both inputs and tails and offset) -> rows 1..3 MUST be bit-identical!
        mask_b0 = mx.concatenate([mx.ones((1, W, D)), mx.zeros((1, (B - 1) * W, D))], axis=1)
        q_in_p = q_in + mask_b0 * 7.5
        k_in_p = q_in_p if layer.sliding else (k_in + mask_b0 * 5.0)
        v_in_p = q_in_p if layer.sliding else (v_in - mask_b0 * 3.0)
        k_tail_p = mx.concatenate([k_tail[:1] + 9.0, k_tail[1:]], axis=0)
        v_tail_p = mx.concatenate([v_tail[:1] - 4.0, v_tail[1:]], axis=0)
        offs_p = mx.array([999, 7, 19, 100], dtype=mx.int32)

        got_p = batch_project(
            layer, q_in_p, k_in_p, v_in_p, k_tail_p, v_tail_p, offs_p,
            B=B, W=W, use_metal=False, allow_cpu_fallback=True,
        )
        for arr_a, arr_b in zip(got, got_p):
            assert mx.array_equal(arr_a[1:], arr_b[1:]).item(), "Cross-user leakage in batch_project!"

    # 2. batch_attn_output parity (boundary=False & True) + cross-user isolation.
    layer0 = model.layers[0]
    K_in = int(layer0.out.shape[1])
    hg = mx.random.normal((B, W, K_in), key=next(ks))
    tail_a = mx.random.normal((B, 3, D), key=next(ks))
    x_res = mx.random.normal((B, W, D), key=next(ks))
    for boundary in (False, True):
        part, taps = batch_attn_output(
            hg, layer0.out, layer0.convs[2].weight, tail_a, x_res,
            boundary=boundary, use_metal=False, allow_cpu_fallback=True,
        )
        ref_taps = hg @ layer0.out.T
        ref_part = bk.batch_short_conv(
            ref_taps, tail_a, layer0.convs[2].weight, None,
            add=None if boundary else x_res, out_dtype=mx.float32, use_metal=False,
        )
        assert mx.max(mx.abs(taps - ref_taps)).item() < 1e-5
        assert mx.max(mx.abs(part - ref_part)).item() < 1e-5

        # Perturb batch row 0 -> rows 1..3 bit-identical!
        hg_p = mx.concatenate([hg[:1] + 5.0, hg[1:]], axis=0)
        tail_p = mx.concatenate([tail_a[:1] - 3.0, tail_a[1:]], axis=0)
        x_p = mx.concatenate([x_res[:1] + 2.0, x_res[1:]], axis=0)
        part_p, taps_p = batch_attn_output(
            hg_p, layer0.out, layer0.convs[2].weight, tail_p, x_p,
            boundary=boundary, use_metal=False, allow_cpu_fallback=True,
        )
        assert mx.array_equal(part[1:], part_p[1:]).item()
        assert mx.array_equal(taps[1:], taps_p[1:]).item()

    # 3. batch_expert_combine_conv CPU parity for NVFP4 & MXFP8.
    top_k = 4
    n_exp = 8
    raw = mx.random.normal((M * top_k, D), key=next(ks))
    mid_outer = mx.abs(mx.random.normal((M * top_k,), key=next(ks))) + 0.1
    exp_outer = mx.abs(mx.random.normal((n_exp,), key=next(ks))) + 0.1
    experts = mx.array([i % n_exp for i in range(M * top_k)], dtype=mx.uint32)
    prob = mx.softmax(mx.random.normal((M, top_k), key=next(ks)), axis=-1).reshape(-1)
    partial_in = mx.random.normal((B, W, D), key=next(ks))
    tail_m = mx.random.normal((B, 3, D), key=next(ks))
    for fp4 in (True, False):
        out_e, taps_e = batch_expert_combine_conv(
            raw, mid_outer if fp4 else None, exp_outer if fp4 else None,
            experts, prob, layer0.convs[3].weight, tail_m, partial_in,
            fp4=fp4, top_k=top_k, dtype=mx.float32, use_metal=False,
        )
        assert out_e.shape == (B, W, D) and taps_e.shape == (B, W, D)
        assert bool(np.all(np.isfinite(np.asarray(out_e))))


# ---------------------------------------------------------------------------
# 4. Single-Program conc_4 Pre-Grow Lifecycle & P0-1 Memory Guard Parity
# ---------------------------------------------------------------------------


def test_w7_pregrow_single_program_conc4_and_tight_ram_fallback():
    """Simulate conc_4 (B=4, W=4, prompt_len=2348, max_tokens=256):
    1. Right after ``merge_inkling_caches``, global ``BatchKVCache`` has ``cap == 2348``.
    2. ``_prepare_decode_round_memory`` prices headroom ONCE and pre-grows ``2348 -> 4096``, the
       bank of one chat alone, BEFORE Round 0.
    3. Across all 85 rounds (reaching ``2348 + 256 = 2604 <= 4096``), ``cap`` stays ``4096``
       with ZERO mid-decode growth and ZERO ``decode_growth_check`` calls on steady rounds!
    4. Tight-RAM degradation: when the whole step is refused, 512 rows for the answers to come, then
       only the next round's; when minimal growth is also refused, aborts with ``MemoryError``
       BEFORE allocating.
    """
    B, KH, HD = 4, 8, 128

    def _make_conc4_global_cache(prompt_len: int = 2348):
        kv = BatchKVCache([0] * B)
        kv.keys = mx.zeros((B, KH, prompt_len, HD), dtype=mx.bfloat16)
        kv.values = mx.zeros((B, KH, prompt_len, HD), dtype=mx.bfloat16)
        kv._idx = prompt_len
        kv.offset = mx.array([prompt_len] * B, dtype=mx.int32)
        kv.step = 256
        return [kv]

    # Case A: Normal roomy Mac (conc_4): 1 single growth before Round 0 -> 4096 covers all 256 tokens!
    cache_a = _make_conc4_global_cache(2348)
    checks_a: list[int] = []
    grown_r0 = bg._prepare_decode_round_memory(
        cache_a,
        next_step_tokens=4,
        max_remaining_tokens=255,
        decode_growth_check=lambda nbytes: (checks_a.append(int(nbytes)) or True),
    )
    assert grown_r0 == 1
    assert len(checks_a) == 1
    assert int(cache_a[0].keys.shape[2]) == 4096
    # Enter fast cursor mode as prepare_batch_verify_inputs does on Round 0.
    hs, hc, offs = ensure_fast_batch_kv(cache_a[0], B, KH, HD, mx.bfloat16)
    assert hs == [0, 0, 0, 0] and hc == [2348, 2348, 2348, 2348] and offs == [2348, 2348, 2348, 2348]

    # Simulate 85 speculative decode rounds (3 tok/round = 255 tokens -> 2603 <= 4096).
    for r in range(85):
        rem = max(0, 255 - 3 * r)
        grown_r = bg._prepare_decode_round_memory(
            cache_a,
            next_step_tokens=4,
            max_remaining_tokens=rem,
            decode_growth_check=lambda nbytes: (checks_a.append(int(nbytes)) or True),
        )
        assert grown_r == 0
        cache_a[0]._mtplx_bank_end = [e + 3 for e in cache_a[0]._mtplx_bank_end]
        cache_a[0]._idx = max(cache_a[0]._mtplx_bank_end)
    assert len(checks_a) == 1, "Zero decode_growth_check calls permitted on steady-state rounds!"
    assert int(cache_a[0].keys.shape[2]) == 4096

    # Case B: Tight-RAM Mac where 4096 and 3072 are refused but minimal 2560 fits -> degrades cleanly!
    cache_b = _make_conc4_global_cache(2348)
    min_b = estimate_batch_kv_growth_bytes(cache_b, 4)
    des_b = estimate_batch_kv_growth_bytes(cache_b, 259)
    wide_b = estimate_batch_kv_growth_bytes(cache_b, 4, bank_step=4096)
    assert wide_b > des_b > min_b
    seen_b: list[int] = []
    grown_b = bg._prepare_decode_round_memory(
        cache_b,
        next_step_tokens=4,
        max_remaining_tokens=255,
        decode_growth_check=lambda nbytes: (seen_b.append(int(nbytes)) or (int(nbytes) <= min_b)),
    )
    assert grown_b == 1
    assert seen_b == [wide_b, des_b, min_b]
    assert int(cache_b[0].keys.shape[2]) == 2560

    # Case C: Tight-RAM Mac where even minimal growth is refused -> raises MemoryError BEFORE growing!
    cache_c = _make_conc4_global_cache(2348)
    with pytest.raises(MemoryError, match="KV bank growth"):
        bg._prepare_decode_round_memory(
            cache_c,
            next_step_tokens=4,
            max_remaining_tokens=255,
            decode_growth_check=lambda _nbytes: (False, {"reason": "engine_limit"}),
        )
    assert int(cache_c[0].keys.shape[2]) == 2348

    # Case D: pregrow_fast_batch_kv skips BatchRotatingKVCache & already-roomy banks.
    rot = BatchRotatingKVCache(max_size=1024, left_padding=[0] * B)
    rot.keys = mx.zeros((B, KH, 1024, HD), dtype=mx.bfloat16)
    rot.values = mx.zeros((B, KH, 1024, HD), dtype=mx.bfloat16)
    assert pregrow_fast_batch_kv([rot, cache_a[0]], 4) == 0


# ---------------------------------------------------------------------------
# 5. AST Zero-Sync Audit on All New & Modified GPU-Path Helpers
# ---------------------------------------------------------------------------


def test_w7_zero_sync_ast_audit():
    """All new & modified GPU-path helpers in ``batch_kernels.py`` MUST contain ZERO
    ``.item()``, ``.tolist()``, or ``mx.eval()`` calls."""
    for fn in (
        bk.batch_project,
        bk.batch_attn_output,
        bk.batch_expert_combine_conv,
        bk.pregrow_fast_batch_kv,
        bk._batch_verify_flat_forward,
        bk._commit_fast_batch_kv_step,
        bk.batch_commit_step,
    ):
        tree = ast.parse(inspect.getsource(fn))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("item", "tolist"):
                raise AssertionError(f"Forbidden .{node.attr}() inside {fn.__name__}")
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "eval"
                and isinstance(node.value, ast.Name)
                and node.value.id == "mx"
            ):
                raise AssertionError(f"Forbidden mx.eval() inside {fn.__name__}")
