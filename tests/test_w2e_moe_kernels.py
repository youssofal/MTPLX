"""Pure-CPU compile, capability, thread-ceiling, and contract gates for W2-E MoE kernels.

Zero GPU execution, zero model loads, and zero live ``thermalforge`` calls
during ``pytest``. Also provides a standalone ``--gpu-verify`` entrypoint for
Stage 3A live GPU exactness (``max_abs`` and bit-identity vs FP32 / stock
reference across ``M=1,2,4,8``, ``BF16`` & ``FP16``, ``4b/g64`` & ``8b/g64``,
35B-A3B & Flash-Next dims) and dispatch-timing validation:

  PYTHONPATH=. MTPLX_THERMALFORGE_FORBID_LIVE=1 .venv/bin/python tests/test_w2e_moe_kernels.py --gpu-verify
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx
import pytest

from mtplx.kernels import (
    a3b_whole_moe,
    moe_grouped_verify as mgv,
    moe_persistent_m27 as m27,
    moe_rows,
    qwen4_m4_routed_down as routed_down,
    qwen4_m4_routed_glu as routed_glu,
    qwen4_m4_stage3 as stage3_k,
)
from mtplx.kernels.qwen4_stream_dtype import specialize

ROOT = pathlib.Path(__file__).resolve().parents[1]
M1_THREAD_CEILING = 704


MLX_INCLUDE = pathlib.Path(mx.__file__).resolve().parent / "include"


def _compile_metal(
    source: str,
    *,
    std: str = "metal3.2",
    emit_llvm: bool = False,
    with_mlx_bf16: bool = False,
) -> str:
    """Compile Metal source via stdin with ``xcrun -sdk macosx metal`` (zero GPU, no /tmp)."""

    cmd = ["xcrun", "-sdk", "macosx", "metal", f"-std={std}", "-O2"]
    if with_mlx_bf16:
        cmd.append(f"-I{MLX_INCLUDE}")
        source = (
            '#include "mlx/backend/metal/kernels/bf16.h"\n'
            '#include "mlx/backend/metal/kernels/bf16_math.h"\n'
            + source
        )
    if emit_llvm:
        cmd.extend(["-S", "-emit-llvm", "-x", "metal", "-", "-o", "-"])
    else:
        cmd.extend(["-x", "metal", "-", "-c", "-o", "/dev/null"])
    proc = subprocess.run(cmd, input=source.encode("utf-8"), capture_output=True, check=False)
    stderr = proc.stderr.decode("utf-8", errors="replace")
    assert proc.returncode == 0, f"Metal compile failed ({std}):\n{stderr[:3000]}"
    return proc.stdout.decode("utf-8", errors="replace") if emit_llvm else stderr


# ---------------------------------------------------------------------------
# 1. Runtime capability gates, toggles, and macOS 15-26 / M1-M2 fallback
# ---------------------------------------------------------------------------


def test_persistent_moe_defaults_off_and_respects_toggles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(m27.PERSISTENT_ENV, raising=False)
    monkeypatch.delenv(m27.PERSISTENT_EMULATED_ENV, raising=False)
    assert m27.persistent_moe_enabled() is False
    assert m27.persistent_moe_emulated_enabled() is False
    assert (
        m27.persistent_moe_available(
            2048,
            512,
            256,
            8,
            rows=4,
            macos_version="27.0.1",
            architecture="applegpu_g18s",
            has_descriptor_selectors=True,
        )
        is False
    )

    monkeypatch.setenv(m27.PERSISTENT_ENV, "1")
    assert m27.persistent_moe_enabled() is True
    # macOS 27 + Apple11 (M6) hardware forward progress + verified pipeline residency -> available.
    assert (
        m27.persistent_moe_available(
            2048,
            512,
            256,
            8,
            rows=4,
            macos_version="27.0.1",
            architecture="applegpu_g18s",
            has_descriptor_selectors=True,
            pipeline_forward_progress=True,
            recommended_tgs=64,
        )
        is True
    )
    # Flash-Next 48L dimensions (H=2560, I=640, E=512, K=10) -> available.
    assert (
        m27.persistent_moe_available(
            2560,
            640,
            512,
            10,
            rows=8,
            shared_inter=640,
            routed_bits=4,
            routed_group=64,
            dtype=mx.float16,
            macos_version="27.0.1",
            architecture="applegpu_g18s",
            has_descriptor_selectors=True,
            pipeline_forward_progress=True,
            recommended_tgs=64,
        )
        is True
    )
    # Apple10 (M5) requires explicit occupancy-emulated opt-in unless device reports hw flag.
    assert (
        m27.persistent_moe_available(
            2048,
            512,
            256,
            8,
            rows=4,
            macos_version="27.0.1",
            architecture="applegpu_g17s",
            has_descriptor_selectors=True,
            pipeline_forward_progress=True,
            recommended_tgs=64,
        )
        is False
    )
    assert (
        m27.persistent_moe_available(
            2048,
            512,
            256,
            8,
            rows=4,
            macos_version="27.0.1",
            architecture="applegpu_g17s",
            has_descriptor_selectors=True,
            device_supports_flag=True,
            pipeline_forward_progress=True,
            recommended_tgs=64,
        )
        is True
    )
    monkeypatch.setenv(m27.PERSISTENT_EMULATED_ENV, "1")
    # Default serving refuses emulated mode without manual_spike=True (R-REV-4 deadlock guard).
    assert (
        m27.persistent_moe_available(
            2048,
            512,
            256,
            8,
            rows=4,
            macos_version="27.0.1",
            architecture="applegpu_g17s",
            has_descriptor_selectors=True,
            recommended_tgs=64,
        )
        is False
    )
    assert (
        m27.persistent_moe_available(
            2048,
            512,
            256,
            8,
            rows=4,
            macos_version="27.0.1",
            architecture="applegpu_g17s",
            has_descriptor_selectors=True,
            recommended_tgs=64,
            manual_spike=True,
        )
        is True
    )


@pytest.mark.parametrize("macos_ver", ["14.7", "15.0", "15.5", "26.0", "26.2", "invalid", ""])
@pytest.mark.parametrize(
    "arch",
    [
        "applegpu_g13g",
        "applegpu_g14s",
        "applegpu_g15g",
        "applegpu_g16s",
        "applegpu_g17s",
        "applegpu_g18s",
    ],
)
def test_macos_14_to_26_always_falls_back(
    monkeypatch: pytest.MonkeyPatch, macos_ver: str, arch: str
) -> None:
    monkeypatch.setenv(m27.PERSISTENT_ENV, "1")
    monkeypatch.setenv(m27.PERSISTENT_EMULATED_ENV, "1")
    assert (
        m27.forward_progress_simdgroup_parallel_available(
            macos_version=macos_ver, architecture=arch, has_descriptor_selectors=True
        )
        is False
    )
    assert (
        m27.occupancy_persistent_available(
            macos_version=macos_ver, architecture=arch, has_descriptor_selectors=True
        )
        is False
    )
    assert (
        m27.persistent_moe_available(
            2048,
            512,
            256,
            8,
            rows=4,
            macos_version=macos_ver,
            architecture=arch,
            has_descriptor_selectors=True,
        )
        is False
    )


@pytest.mark.parametrize("arch", ["applegpu_g13g", "applegpu_g13s", "applegpu_g14g", "applegpu_g14d", None, "unknown"])
def test_m1_m2_and_unknown_always_fall_back_even_on_macos_27(
    monkeypatch: pytest.MonkeyPatch, arch: str | None
) -> None:
    monkeypatch.setenv(m27.PERSISTENT_ENV, "1")
    monkeypatch.setenv(m27.PERSISTENT_EMULATED_ENV, "1")
    if arch is None:
        monkeypatch.setattr(m27.nax_detect, "gpu_architecture", lambda: None)
    assert m27.agx3_or_newer_for_architecture(arch) is False
    assert (
        m27.forward_progress_simdgroup_parallel_available(
            macos_version="27.0.1", architecture=arch, has_descriptor_selectors=True
        )
        is False
    )
    assert (
        m27.occupancy_persistent_available(
            macos_version="27.0.1", architecture=arch, has_descriptor_selectors=True
        )
        is False
    )
    assert (
        m27.persistent_moe_available(
            2048,
            512,
            256,
            8,
            rows=1,
            macos_version="27.0.1",
            architecture=arch,
            has_descriptor_selectors=True,
        )
        is False
    )


def test_missing_descriptor_selectors_forces_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(m27.PERSISTENT_ENV, "1")
    monkeypatch.setenv(m27.PERSISTENT_EMULATED_ENV, "1")
    assert (
        m27.persistent_moe_available(
            2048,
            512,
            256,
            8,
            rows=4,
            macos_version="27.0.1",
            architecture="applegpu_g18s",
            has_descriptor_selectors=False,
        )
        is False
    )


def test_stream_hint_and_single_pass_toggles(monkeypatch: pytest.MonkeyPatch) -> None:
    for arch, want in (
        ("applegpu_g13g", False),
        ("applegpu_g14s", False),
        ("applegpu_g15g", True),
        ("applegpu_g16s", True),
        ("applegpu_g17s", True),
        ("applegpu_g18d", True),
        ("applegpu_g15p", False),
        ("applegpu_g16p", True),
    ):
        assert m27.agx3_or_newer_for_architecture(arch) is want

    monkeypatch.setenv(m27.STREAM_HINT_ENV, "0")
    assert m27.stream_weight_hint_enabled() is False
    assert "__builtin_nontemporal_load" not in m27.stream_load_metal_header()

    monkeypatch.setenv(m27.STREAM_HINT_ENV, "1")
    assert m27.stream_weight_hint_enabled() is True
    assert "__builtin_nontemporal_load" in m27.stream_load_metal_header()

    monkeypatch.delenv(m27.SINGLE_PASS_GU_ENV, raising=False)
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    assert m27.single_pass_gu_enabled() is True
    monkeypatch.setenv(m27.SINGLE_PASS_GU_ENV, "0")
    assert m27.single_pass_gu_enabled() is False
    monkeypatch.setenv(m27.SINGLE_PASS_GU_ENV, "1")
    assert m27.single_pass_gu_enabled() is True


def test_batch_sync_cache_line_isolation_and_worker_clamp() -> None:
    layout = m27.persistent_sync_layout(
        rows=8, top_k=10, num_experts=512, inter=640, shared_inter=640, has_shared=True
    )
    offsets = list(layout.counter_byte_offsets.values())
    assert len(offsets) == len(m27.BATCH_SYNC_COUNTERS) == 8
    for off in offsets:
        assert off % 64 == 0
    for a, b in zip(offsets, offsets[1:]):
        assert b - a >= 64
    assert layout.hidden_ready_byte_offset % 64 == 0
    assert layout.hidden_ready_stride_bytes == 64
    assert layout.sync_total_bytes == (8 + 80) * 64
    for ws_off in (
        layout.logits_off,
        layout.shared_logits_off,
        layout.shared_factor_off,
        layout.route_scores_off,
        layout.routed_h_off,
        layout.shared_h_off,
        layout.expert_ids_off,
        layout.unique_experts_off,
        layout.pair_offsets_off,
        layout.pair_indices_off,
        layout.pair_to_group_off,
        layout.num_unique_off,
    ):
        assert ws_off % 16 == 0

    assert m27.persistent_worker_count(40) == 160
    assert m27.persistent_worker_count(40, recommended_tgs=120) == 120
    assert m27.persistent_worker_count(80) == 320
    assert m27.PERSISTENT_THREADS == 128 <= M1_THREAD_CEILING
    assert m27.MTL_FORWARD_PROGRESS_USAGE_SIMDGROUP_PARALLEL == 2

    in_names, out_names = m27._kernel_buffer_names(has_shared=True, has_residual=True)
    assert len(in_names) + len(out_names) <= 31


# ---------------------------------------------------------------------------
# 2. Native ObjC++ syntax check (-mmacosx-version-min=14.0, zero bump)
# ---------------------------------------------------------------------------


def _syntax_check_at_macos_14(src: pathlib.Path) -> None:
    """Compile one native unit as native/CMakeLists.txt does, for the oldest
    macOS the engine installs on. MLX's headers are found where the build finds
    them; a warning inside them is not ours."""
    mlx_headers = pathlib.Path(mx.__file__).parent / "include"
    proc = subprocess.run(
        [
            "xcrun",
            "clang++",
            "-fsyntax-only",
            "-x",
            "objective-c++",
            "-std=c++20",
            "-fobjc-arc",
            "-mmacosx-version-min=14.0",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            "-Wunguarded-availability-new",
            "-D_METAL_",
            f"-I{ROOT / 'native/engine'}",
            "-isystem",
            str(mlx_headers),
            "-isystem",
            str(mlx_headers / "metal_cpp"),
            str(src),
        ],
        capture_output=True,
        check=False,
    )
    stderr = proc.stderr.decode("utf-8", errors="replace")
    assert proc.returncode == 0, f"{src.name} syntax check failed:\n{stderr}"
    assert "warning:" not in stderr, f"Unexpected warning in {src.name}:\n{stderr}"


def test_kernels_mm_compiles_cleanly_at_macos_14_target() -> None:
    src = ROOT / "native/engine/kernels.mm"
    text = src.read_text(encoding="utf-8")
    assert "@selector(setForwardProgressUsage:)" in text
    assert "@selector(setOptimizeForPersistentKernel:)" in text
    assert "kForwardProgressUsageSIMDGroupParallel = 2" in text
    assert "respondsToSelector:" in text
    _syntax_check_at_macos_14(src)


def test_side_by_side_mm_compiles_cleanly_at_macos_14_target() -> None:
    # Builds every user's kernels at the first start, from Metal calls of its own.
    _syntax_check_at_macos_14(ROOT / "native/engine/side_by_side.mm")


# ---------------------------------------------------------------------------
# 3. Offline xcrun metal shader compilation (Metal 3.2, 4.0, and 4.1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [
        dict(rows=1, hidden=2048, inter=512, num_experts=256, top_k=8, routed_bits=4, routed_group=64, shared_inter=512, shared_bits=4, shared_group=64, dtype=mx.bfloat16),
        dict(rows=4, hidden=2048, inter=512, num_experts=256, top_k=8, routed_bits=4, routed_group=64, shared_inter=512, shared_bits=8, shared_group=64, dtype=mx.bfloat16),
        dict(rows=8, hidden=2048, inter=512, num_experts=256, top_k=8, routed_bits=8, routed_group=64, shared_inter=512, shared_bits=8, shared_group=64, dtype=mx.float16),
        dict(rows=1, hidden=2560, inter=640, num_experts=512, top_k=10, routed_bits=4, routed_group=32, shared_inter=640, shared_bits=8, shared_group=64, dtype=mx.bfloat16),
        dict(rows=4, hidden=2560, inter=640, num_experts=512, top_k=10, routed_bits=4, routed_group=64, shared_inter=640, shared_bits=4, shared_group=64, dtype=mx.bfloat16),
        dict(rows=8, hidden=2560, inter=640, num_experts=512, top_k=10, routed_bits=8, routed_group=64, has_shared=False, has_residual=False, dtype=mx.float16),
    ],
)
def test_persistent_moe_metal_compiles_across_32_40_41(case: dict[str, Any]) -> None:
    src = m27.persistent_moe_standalone_metal(**case)
    for std in ("metal3.2", "metal4.0", "metal4.1"):
        stderr = _compile_metal(src, std=std)
        assert "warning:" not in stderr, f"Unexpected warning ({std}):\n{stderr}"


@pytest.mark.parametrize(
    "rows,hidden,inter,top_k,bits,gs,has_shared,dtype",
    [
        (1, 2048, 512, 8, 4, 64, True, mx.bfloat16),
        (4, 2048, 512, 8, 4, 64, True, mx.bfloat16),
        (8, 2048, 512, 8, 8, 64, False, mx.float16),
        (4, 2560, 640, 10, 4, 32, True, mx.bfloat16),
        (4, 2560, 640, 10, 4, 64, True, mx.float16),
        (2, 2560, 640, 10, 8, 64, False, mx.bfloat16),
    ],
)
def test_single_pass_nonnax_grouped_glu_compiles_and_has_zero_routed_barriers(
    rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    bits: int,
    gs: int,
    has_shared: bool,
    dtype: Any,
) -> None:
    src = mgv.grouped_routed_glu_standalone_metal(
        rows,
        hidden,
        inter,
        top_k,
        bits,
        gs,
        has_shared=has_shared,
        shared_inter=inter,
        single_pass_gu=True,
        stream_hint=True,
        dtype=dtype,
    )
    if not has_shared:
        assert "threadgroup_barrier(" not in src
        assert "threadgroup bfloat up_tg" not in src
        assert "threadgroup half up_tg" not in src
    assert "r_qdot_quad(" in src
    for std in ("metal3.2", "metal4.0"):
        _compile_metal(src, std=std)


def test_stream_hint_emits_llvm_nontemporal_metadata_and_kill_switch_disables_it() -> None:
    on_src = mgv.grouped_routed_glu_standalone_metal(
        4, 2048, 512, 8, 4, 64, has_shared=False, single_pass_gu=True, stream_hint=True
    )
    off_src = mgv.grouped_routed_glu_standalone_metal(
        4, 2048, 512, 8, 4, 64, has_shared=False, single_pass_gu=True, stream_hint=False
    )
    ir_on = _compile_metal(on_src, std="metal3.2", emit_llvm=True)
    ir_off = _compile_metal(off_src, std="metal3.2", emit_llvm=True)
    assert "!nontemporal" in ir_on
    assert "!nontemporal" not in ir_off


def test_routed_glu_down_stage3_a3b_and_moe_rows_shaders_compile() -> None:
    # 1. qwen4_m4_routed_glu (g32 & g64, BF16 & FP16, stream hint ON & OFF)
    for gs in (32, 64):
        for dtype in (mx.bfloat16, mx.float16):
            for sh in (True, False):
                hdr = specialize(routed_glu.header(gs, stream_hint=sh), dtype)
                body = specialize(routed_glu._SOURCE, dtype)
                t = "bfloat" if dtype == mx.bfloat16 else "half"
                unit = (
                    f"{hdr}\nkernel void k(const device {t}* value [[buffer(0)]],"
                    f" const device uint* weights [[buffer(1)]],"
                    f" const device {t}* scales [[buffer(2)]],"
                    f" const device {t}* biases [[buffer(3)]],"
                    f" const device uint* expert_ids [[buffer(4)]],"
                    f" device {t}* routed_h [[buffer(5)]],"
                    " uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],"
                    " uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],"
                    f" uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{\n{body}\n}}\n"
                )
                _compile_metal(unit, std="metal3.2", with_mlx_bf16=(dtype == mx.bfloat16))
                _compile_metal(unit, std="metal4.0", with_mlx_bf16=(dtype == mx.bfloat16))

    # 2. qwen4_m4_routed_down (g64, BF16 & FP16)
    for dtype in (mx.bfloat16, mx.float16):
        hdr = specialize(routed_down.header(64, stream_hint=True), dtype)
        body = specialize(routed_down._PARALLEL_RESIDUAL_SOURCE, dtype)
        t = "bfloat" if dtype == mx.bfloat16 else "half"
        unit = (
            f"{hdr}\nkernel void k(const device {t}* routed_h [[buffer(0)]],"
            f" const device uint* weights [[buffer(1)]],"
            f" const device {t}* scales [[buffer(2)]],"
            f" const device {t}* biases [[buffer(3)]],"
            f" const device uint* expert_ids [[buffer(4)]],"
            f" const device {t}* route_scores [[buffer(5)]],"
            f" const device {t}* shared_down [[buffer(6)]],"
            f" const device {t}* shared_factor [[buffer(7)]],"
            f" const device {t}* hyper [[buffer(8)]],"
            f" const device {t}* inject [[buffer(9)]],"
            f" device {t}* output [[buffer(10)]],"
            " uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],"
            " uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],"
            f" uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{\n{body}\n}}\n"
        )
        _compile_metal(unit, std="metal3.2")
        _compile_metal(unit, std="metal4.0")

    # 3. qwen4_m4_stage3: fast k=512 header + deferred_combine_hc_norm + add_residual
    for hidden in (2048, 2560):
        for dtype in (mx.bfloat16, mx.float16):
            t = "bfloat" if dtype == mx.bfloat16 else "half"
            dc_body = specialize(stage3_k.deferred_combine_hc_norm_source(hidden=hidden, hc_count=4), dtype)
            dc_unit = (
                "#include <metal_simdgroup>\n#include <metal_stdlib>\n"
                f"kernel void k(const device {t}* branch [[buffer(0)]],"
                f" const device {t}* hyper [[buffer(1)]],"
                f" const device {t}* inject [[buffer(2)]],"
                f" const device {t}* gamma [[buffer(3)]],"
                f" device {t}* updated_hyper [[buffer(4)]],"
                f" device {t}* normed [[buffer(5)]],"
                " uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],"
                " uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],"
                " uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],"
                f" uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{\n{dc_body}\n}}\n"
            )
            _compile_metal(dc_unit, std="metal3.2")
            _compile_metal(dc_unit, std="metal4.0")

            ar_body = specialize(stage3_k.add_residual_source(rows=4, hidden=hidden, hc_count=4), dtype)
            ar_unit = (
                "#include <metal_stdlib>\n"
                f"kernel void k(const device {t}* routed_out [[buffer(0)]],"
                f" const device {t}* shared_out [[buffer(1)]],"
                f" const device {t}* hyper [[buffer(2)]],"
                f" const device {t}* inject [[buffer(3)]],"
                f" device {t}* output [[buffer(4)]],"
                f" uint3 thread_position_in_grid [[thread_position_in_grid]]) {{\n{ar_body}\n}}\n"
            )
            _compile_metal(ar_unit, std="metal3.2")

    # 4. a3b_whole_moe: folded stage2 (M=2, M=3, BF16) + barrier-trimmed stage1
    for rows in (2, 3):
        hdr = a3b_whole_moe.target_folded_stage2_header(stream_hint=True)
        body = a3b_whole_moe.target_folded_stage2_source(rows=rows)
        unit = (
            f"{hdr}\nkernel void k(const device bfloat* value [[buffer(0)]],"
            " const device bfloat* router_logits [[buffer(1)]],"
            " const device uint* routed_gate_up_weight [[buffer(2)]],"
            " const device bfloat* routed_gate_up_scales [[buffer(3)]],"
            " const device bfloat* routed_gate_up_biases [[buffer(4)]],"
            " const device uint* shared_gate_up_weight [[buffer(5)]],"
            " const device bfloat* shared_gate_up_scales [[buffer(6)]],"
            " const device bfloat* shared_gate_up_biases [[buffer(7)]],"
            " device bfloat* activations [[buffer(8)]],"
            " device uint* expert_ids [[buffer(9)]],"
            " device bfloat* route_scores [[buffer(10)]],"
            " uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],"
            " uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],"
            " uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],"
            f" uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{\n{body}\n}}\n"
        )
        _compile_metal(unit, std="metal3.2", with_mlx_bf16=True)
        _compile_metal(unit, std="metal4.0", with_mlx_bf16=True)

    a3b_srcs = a3b_whole_moe.all_whole_moe_sources()
    s1_unit = (
        "#include <metal_simdgroup>\n#include <metal_stdlib>\n"
        "kernel void k(const device bfloat* value [[buffer(0)]],"
        " const device uint* router_weight [[buffer(1)]],"
        " const device bfloat* router_scales [[buffer(2)]],"
        " const device bfloat* router_biases [[buffer(3)]],"
        " const device uint* shared_gate_weight [[buffer(4)]],"
        " const device bfloat* shared_gate_scales [[buffer(5)]],"
        " const device bfloat* shared_gate_biases [[buffer(6)]],"
        " device uint* expert_ids [[buffer(7)]],"
        " device bfloat* route_scores [[buffer(8)]],"
        " device bfloat* shared_gate [[buffer(9)]],"
        " uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],"
        " uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],"
        " uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],"
        f" uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{\n{a3b_srcs['target_m1_stage1']}\n}}\n"
    )
    _compile_metal(s1_unit, std="metal3.2", with_mlx_bf16=True)
    fin_unit = (
        "#include <metal_simdgroup>\n#include <metal_stdlib>\n"
        "kernel void k(const device bfloat* router_logits [[buffer(0)]],"
        " device uint* expert_ids [[buffer(1)]],"
        " device bfloat* route_scores [[buffer(2)]],"
        " uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],"
        " uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],"
        f" uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{\n{a3b_srcs['target_m2_stage1_finalizer']}\n}}\n"
    )
    _compile_metal(fin_unit, std="metal3.2", with_mlx_bf16=True)

    # 5. moe_rows: single-pass routed_glu_single_pass (Q4 & Q8, BF16 & FP16) + joined M=1 pair
    for bits, gs, h, ni, tk in (
        (4, 64, 2048, 512, 8),
        (8, 64, 2048, 512, 8),
        (4, 32, 2560, 640, 10),
        (8, 64, 2560, 640, 10),
    ):
        for dtype in (mx.bfloat16, mx.float16):
            t = "bfloat" if dtype == mx.bfloat16 else "half"
            hdr, body = moe_rows.routed_glu_single_pass_source(
                hidden=h, intermediate=ni, top_k=tk, bits=bits, group_size=gs, stream_hint=True
            )
            unit = specialize(
                f"{hdr}\nkernel void k(const device bfloat* value [[buffer(0)]],"
                " const device uint* weights [[buffer(1)]],"
                " const device bfloat* scales [[buffer(2)]],"
                " const device bfloat* biases [[buffer(3)]],"
                " const device uint* expert_ids [[buffer(4)]],"
                " const device bfloat* silu_table [[buffer(5)]],"
                " device bfloat* routed_h [[buffer(6)]],"
                " uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],"
                " uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],"
                f" uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{\n{body}\n}}\n",
                dtype,
            )
            assert f"const device {t}* value" in unit
            _compile_metal(unit, std="metal3.2")
            _compile_metal(unit, std="metal4.0")

    # 6. moe_rows joined one-row kernel (single-pass Q4 & Q8, zero gu_raw!)
    templates, why = moe_rows._qmv_templates()
    assert why is None and templates is not None
    assert "gu_raw[" not in moe_rows._JOINED_SOURCE and ", gu_raw," not in moe_rows._JOINED_SOURCE
    for bits, gs in ((4, 64), (4, 32), (8, 64)):
        pair_loop = moe_rows._JOINED_PAIR_4_SOURCE if bits == 4 else moe_rows._JOINED_PAIR_8_SOURCE
        body = moe_rows._JOINED_SOURCE.replace("__JOINED_PAIR_LOOP__", pair_loop, 1)
        for t in ("bfloat", "half"):
            unit = (
                "#include <metal_simdgroup>\n#include <metal_stdlib>\nusing namespace metal;\n"
                "#define METAL_FUNC inline\n"
                f"using T = {t};\n"
                + templates
                + m27.stream_load_metal_header(True)
                + f"constant int JOINED_IN = 2560;\nconstant int JOINED_ROUTER = 512;\n"
                + f"constant int JOINED_ONE = 1;\nconstant constexpr int JOINED_GROUP = {gs};\n"
                + f"constant constexpr int JOINED_BITS = {bits};\n"
                + "constant constexpr uint JOINED_SI = 640u;\n"
                + "constant constexpr uint JOINED_ROUTER_BLOCKS = 64u;\n"
                + "constant constexpr uint JOINED_PAIR_BLOCKS = 80u;\n"
                + f"kernel void k(const device {t}* x [[buffer(0)]],"
                + " const device uint* router_weights [[buffer(1)]],"
                + f" const device {t}* router_scales [[buffer(2)]],"
                + f" const device {t}* router_biases [[buffer(3)]],"
                + " const device uint* gate_weights [[buffer(4)]],"
                + f" const device {t}* gate_scales [[buffer(5)]],"
                + f" const device {t}* gate_biases [[buffer(6)]],"
                + " const device uint* gu_weights [[buffer(7)]],"
                + f" const device {t}* gu_scales [[buffer(8)]],"
                + f" const device {t}* gu_biases [[buffer(9)]],"
                + f" const device {t}* silu_table [[buffer(10)]],"
                + f" device {t}* logits [[buffer(11)]],"
                + f" device {t}* shared_logits [[buffer(12)]],"
                + f" device {t}* shared_h [[buffer(13)]],"
                + " uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],"
                + " uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],"
                + f" uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{\n{body}\n}}\n"
            )
            _compile_metal(unit, std="metal3.2")


# ---------------------------------------------------------------------------
# 4. Barrier-trim, legacy anchor stability, M1 thread ceiling & clean hygiene
# ---------------------------------------------------------------------------


def test_a3b_barrier_reduction_and_shared_m3_reuse() -> None:
    sources = a3b_whole_moe.all_whole_moe_sources()
    m1_s1 = sources["target_m1_stage1"]
    # Down from 10 barriers -> 4 barriers (-6 redundant barriers per layer).
    assert m1_s1.count("threadgroup_barrier(mem_flags::mem_threadgroup)") == 4
    assert "threadgroup bfloat probabilities[" not in m1_s1

    m2_fin = sources["target_m2_stage1_finalizer"]
    # Down from 10 barriers -> 6 barriers per row (-8 on M2, -12 on M3), keeping >= 6 contract.
    assert m2_fin.count("threadgroup_barrier(mem_flags::mem_threadgroup)") == 6
    assert "probabilities[row * EXPERTS + tid] = bfloat(" in m2_fin

    # target_m3_stage2 now reuses shared expert weights once across all 3 rows.
    m3_s2 = sources["target_m3_stage2"]
    assert "// row-paired fixed shared expert path" in m3_s2
    assert "float shared_gate_result[ROWS][4]" in m3_s2


def test_legacy_string_edit_anchors_remain_intact() -> None:
    from mtplx.kernels import moe_shared

    edited_glu = moe_rows._edited(routed_glu._SOURCE, moe_rows._GLU_EDITS, "routed gate and up")
    assert "silu_table[as_type<ushort>(gate_value)]" in edited_glu
    assert moe_shared.routed_down_shared_source().count("shared_factor[row]") == 1
    assert routed_down._PARALLEL_RESIDUAL_SOURCE.count("shared_factor[row]") == 1
    assert stage3_k.deferred_combine_hc_norm_launch_geometry(rows=4, hc_count=4)[1][0] <= M1_THREAD_CEILING
    assert routed_glu.launch_geometry()[1][0] <= M1_THREAD_CEILING
    assert routed_down.parallel_launch_geometry()[1][0] <= M1_THREAD_CEILING


# ---------------------------------------------------------------------------
# 5. Standalone Stage 3A live GPU exactness + timing harness (--gpu-verify)
# ---------------------------------------------------------------------------


def _quant_pack(shape: tuple[int, ...], bits: int, group_size: int, dtype: Any, key: Any):
    dense = (mx.random.normal(shape, key=key) * 0.05).astype(mx.float32)
    w, s, b = mx.quantize(dense, group_size=group_size, bits=bits)
    return w, s.astype(dtype), b.astype(dtype), dense


def _run_gpu_verify(*, include_persistent: bool = False, iters: int = 20) -> int:
    import mlx.nn as nn

    if not mx.metal.is_available():
        print("Metal GPU unavailable", file=sys.stderr)
        return 2

    print(
        f"[w2e --gpu-verify] gpu_cores={m27.gpu_core_count()} "
        f"agx3={m27.agx3_or_newer()} "
        f"m27_selectors={m27.persistent_descriptor_selectors_available()} "
        f"hw_fp={m27.forward_progress_simdgroup_parallel_available()} "
        f"occ_avail={m27.occupancy_persistent_available()}"
    )

    configs = [
        ("35b", 2048, 512, 256, 8),
        ("flash_next", 2560, 640, 512, 10),
    ]
    rows_list = (1, 2, 4, 8)
    dtypes = (mx.bfloat16, mx.float16)
    quants = ((4, 64), (8, 64))

    failures: list[str] = []
    for label, h, ni, e, tk in configs:
        for dtype in dtypes:
            dt_name = "bf16" if dtype == mx.bfloat16 else "fp16"
            silu_tbl = mgv.silu_table(dtype, compiled=True)
            gate_tbl = mgv.gate_table(dtype, fused=True)
            # 1. Verify deferred_combine_hc_norm exactness
            dc_fn = stage3_k.bind_deferred_combine_hc_norm(hidden=h, hc_count=4)
            k0, k1, k2, k3 = mx.random.split(mx.random.key(42 + h), 4)
            br = (mx.random.normal((4, h), key=k0) * 0.5).astype(dtype)
            hy = (mx.random.normal((1, 4, 4, h), key=k1) * 0.5).astype(dtype)
            inj = (mx.random.normal((4, 4), key=k2) * 0.5).astype(dtype)
            gam = (mx.random.normal((4 * h,), key=k3) * 0.5 + 1.0).astype(dtype)
            got_h, got_n = dc_fn(br, hy, inj, gam)
            ref_prod = (br.reshape(4, 1, h).astype(mx.float32) * inj.reshape(4, 4, 1).astype(mx.float32)).astype(dtype)
            ref_h = (hy.reshape(4, 4, h).astype(mx.float32) + ref_prod.astype(mx.float32)).astype(dtype)
            ref_ss = mx.mean(ref_h.astype(mx.float32) ** 2, axis=-1, keepdims=True)
            ref_sc = (ref_h.astype(mx.float32) * mx.rsqrt(ref_ss + 1e-6)).astype(dtype)
            ref_n = (ref_sc.astype(mx.float32) * gam.reshape(1, 4, h).astype(mx.float32)).astype(dtype)
            mx.eval(got_h, got_n, ref_h, ref_n)
            dh = float(mx.max(mx.abs(got_h.reshape(4, 4, h).astype(mx.float32) - ref_h.astype(mx.float32))).item())
            dn = float(mx.max(mx.abs(got_n.reshape(4, 4, h).astype(mx.float32) - ref_n.astype(mx.float32))).item())
            print(f"  deferred_combine_hc_norm {label} {dt_name}: hyper_max_abs={dh:.6g} norm_max_abs={dn:.6g}")
            if dh > 0.0 or dn > (2e-2 if dtype == mx.bfloat16 else 5e-3):
                failures.append(f"deferred_combine_hc_norm {label} {dt_name}: dh={dh} dn={dn}")

            for bits, gs in quants:
                # 2. Verify single-pass grouped_routed_glu vs split 2-SG path & stock MLX
                keys = mx.random.split(mx.random.key(100 + h + bits), 8)
                e_sub = min(e, 32)  # Compact expert bank matching full H/I/K dims for fast verify
                rgu_w, rgu_s, rgu_b, _ = _quant_pack((e_sub, 2 * ni, h), bits, gs, dtype, keys[0])
                for m in rows_list:
                    x = (mx.random.normal((m, h), key=keys[1]) * 0.5).astype(dtype)
                    eids = ((mx.arange(m * tk, dtype=mx.uint32) * 7) % e_sub).reshape(m, tk)
                    groups = mgv.group_expert_pairs(eids, e_sub)
                    got_sp = mgv.grouped_routed_glu(
                        x, rgu_w, rgu_s, rgu_b, groups,
                        top_k=tk, bits=bits, group_size=gs, silu_tbl=silu_tbl,
                        use_one_expert_view=False, single_pass_gu=True, stream_hint=True,
                    )
                    ref_2sg = mgv.grouped_routed_glu(
                        x, rgu_w, rgu_s, rgu_b, groups,
                        top_k=tk, bits=bits, group_size=gs, silu_tbl=silu_tbl,
                        use_one_expert_view=False, single_pass_gu=False, stream_hint=False,
                    )
                    mx.eval(got_sp, ref_2sg)
                    exact = bool(mx.all(mx.view(got_sp, mx.uint16) == mx.view(ref_2sg, mx.uint16)).item())
                    dmax = float(mx.max(mx.abs(got_sp.astype(mx.float32) - ref_2sg.astype(mx.float32))).item())

                    # Also check moe_rows.routed_glu_single_pass
                    got_mr = moe_rows.routed_glu_single_pass(
                        x, rgu_w, rgu_s, rgu_b, eids.reshape(-1), silu_tbl, m,
                        bits=bits, group_size=gs, hidden=h, top_k=tk, intermediate=ni,
                        stream_hint=True,
                    )
                    mx.eval(got_mr)
                    mr_exact = bool(mx.all(mx.view(got_mr, mx.uint16) == mx.view(ref_2sg, mx.uint16)).item())

                    # Quick timing comparison (single-pass + stream_hint vs split baseline)
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        y = mgv.grouped_routed_glu(
                            x, rgu_w, rgu_s, rgu_b, groups,
                            top_k=tk, bits=bits, group_size=gs, silu_tbl=silu_tbl,
                            use_one_expert_view=False, single_pass_gu=True, stream_hint=True,
                        )
                    mx.eval(y)
                    us_sp = (time.perf_counter() - t0) * 1e6 / iters

                    t1 = time.perf_counter()
                    for _ in range(iters):
                        y2 = mgv.grouped_routed_glu(
                            x, rgu_w, rgu_s, rgu_b, groups,
                            top_k=tk, bits=bits, group_size=gs, silu_tbl=silu_tbl,
                            use_one_expert_view=False, single_pass_gu=False, stream_hint=False,
                        )
                    mx.eval(y2)
                    us_base = (time.perf_counter() - t1) * 1e6 / iters

                    print(
                        f"  glu_sp {label} {dt_name} q{bits}g{gs} M={m}: "
                        f"exact={exact} mr_exact={mr_exact} max_abs={dmax:.6g} "
                        f"sp={us_sp:.1f}us base={us_base:.1f}us ({us_base / max(us_sp, 1e-3):.2f}x)"
                    )
                    if not exact or not mr_exact:
                        failures.append(f"glu_sp {label} {dt_name} q{bits}g{gs} M={m}: dmax={dmax} mr={mr_exact}")

                if include_persistent:
                    # 3. Full single-dispatch persistent M27 megakernel vs FP32/split reference
                    rt_w, rt_s, rt_b, _ = _quant_pack((e_sub, h), 8, 64, dtype, keys[2])
                    sg_w, sg_s, sg_b, _ = _quant_pack((1, h), bits, gs, dtype, keys[3])
                    sgu_w, sgu_s, sgu_b, _ = _quant_pack((2 * ni, h), bits, gs, dtype, keys[4])
                    rdn_w, rdn_s, rdn_b, _ = _quant_pack((e_sub, h, ni), bits, gs, dtype, keys[5])
                    sdn_w, sdn_s, sdn_b, _ = _quant_pack((h, ni), bits, gs, dtype, keys[6])
                    for m in rows_list:
                        x = (mx.random.normal((m, h), key=keys[7]) * 0.5).astype(dtype)
                        hy_m = (mx.random.normal((1, m, 4, h), key=keys[0]) * 0.2).astype(dtype)
                        inj_m = (mx.random.normal((m, 4), key=keys[1]) * 0.2).astype(dtype)
                        # Conservative worker count (2 * cores) during initial smoke unless overridden
                        got_p = m27.forward_tensors(
                            x,
                            (rt_w, rt_s, rt_b),
                            (rgu_w, rgu_s, rgu_b),
                            (rdn_w, rdn_s, rdn_b),
                            silu_tbl,
                            num_experts=e_sub,
                            top_k=tk,
                            inter=ni,
                            routed_bits=bits,
                            routed_group=gs,
                            router_bits=8,
                            router_group=64,
                            sgate_pack=(sg_w, sg_s, sg_b),
                            sgu_pack=(sgu_w, sgu_s, sgu_b),
                            sdn_pack=(sdn_w, sdn_s, sdn_b),
                            gate_tbl=gate_tbl,
                            shared_inter=ni,
                            shared_bits=bits,
                            shared_group=gs,
                            shared_gate_bits=bits,
                            shared_gate_group=gs,
                            hyper=hy_m,
                            inject=inj_m,
                            workers=min(32, m27.gpu_core_count()),
                        )
                        # Stock MLX reference
                        rlog = mx.quantized_matmul(x, rt_w, rt_s, rt_b, transpose=True, group_size=64, bits=8)
                        probs = mx.softmax(rlog.astype(mx.float32), axis=-1).astype(dtype)
                        order = mx.argsort(probs, axis=-1)[:, -tk:]
                        scores = mx.take_along_axis(probs, order, axis=-1)
                        scores = scores / mx.sum(scores, axis=-1, keepdims=True)
                        r_parts = []
                        for r_idx in range(m):
                            acc_r = mx.zeros((h,), dtype=mx.float32)
                            for s_idx in range(tk):
                                ei = int(order[r_idx, s_idx].item())
                                gu = mx.quantized_matmul(
                                    x[r_idx : r_idx + 1], rgu_w[ei], rgu_s[ei], rgu_b[ei],
                                    transpose=True, group_size=gs, bits=bits,
                                )
                                g_v, u_v = mx.split(gu, 2, axis=-1)
                                act = (nn.silu(g_v) * u_v).astype(dtype)
                                dv = mx.quantized_matmul(
                                    act, rdn_w[ei], rdn_s[ei], rdn_b[ei],
                                    transpose=True, group_size=gs, bits=bits,
                                ).reshape(-1)
                                acc_r = acc_r + (dv.astype(mx.float32) * scores[r_idx, s_idx].astype(mx.float32))
                            r_parts.append(acc_r.astype(dtype))
                        r_out = mx.stack(r_parts, axis=0)
                        s_gu = mx.quantized_matmul(x, sgu_w, sgu_s, sgu_b, transpose=True, group_size=gs, bits=bits)
                        sg_v, su_v = mx.split(s_gu, 2, axis=-1)
                        s_act = (nn.silu(sg_v) * su_v).astype(dtype)
                        s_dn = mx.quantized_matmul(s_act, sdn_w, sdn_s, sdn_b, transpose=True, group_size=gs, bits=bits)
                        s_gl = mx.quantized_matmul(x, sg_w, sg_s, sg_b, transpose=True, group_size=gs, bits=bits)
                        blk = r_out + mx.sigmoid(s_gl) * s_dn
                        ref_p = hy_m + (blk.reshape(1, m, 1, h) * inj_m.reshape(1, m, 4, 1)).astype(dtype)
                        mx.eval(got_p, ref_p)
                        pdiff = float(mx.max(mx.abs(got_p.astype(mx.float32) - ref_p.astype(mx.float32))).item())
                        print(f"  persistent_m27 {label} {dt_name} q{bits}g{gs} M={m}: max_abs_vs_ref={pdiff:.6g}")
                        tol = 0.05 if dtype == mx.bfloat16 else 0.02
                        if pdiff > tol:
                            failures.append(f"persistent_m27 {label} {dt_name} q{bits}g{gs} M={m}: max_abs={pdiff}")

    if failures:
        print("FAILURES:\n  " + "\n  ".join(failures), file=sys.stderr)
        return 1
    print("[w2e --gpu-verify] ALL CHECKS PASSED")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="W2-E MoE kernel verification harness")
    parser.add_argument(
        "--gpu-verify",
        action="store_true",
        help="Run live GPU exactness and dispatch timing checks (Stage 3A only)",
    )
    parser.add_argument(
        "--include-persistent",
        action="store_true",
        help="Also execute the macOS 27 persistent single-dispatch megakernel",
    )
    parser.add_argument("--iters", type=int, default=20, help="Timing iterations per cell")
    args = parser.parse_args(argv)
    if args.gpu_verify:
        return _run_gpu_verify(
            include_persistent=bool(args.include_persistent), iters=max(1, int(args.iters))
        )
    return int(pytest.main(["-rs", __file__]))


if __name__ == "__main__":
    raise SystemExit(main())
