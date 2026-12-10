"""Pure-CPU tests for dual-die prefill tuning and wide-copy decode fixes.

Covers:
1. ``should_skip_prefill_cache_clear`` and ``PrefillWidthSteps.empty_pool``:
   preserves legacy cache clears on 8-128 GiB Macs, skips redundant clears on
   >= 192 GiB Macs with abundant headroom, enforces pool caps, supports
   ``MTPLX_PREFILL_SKIP_CACHE_CLEAR=0/1``, and never consumes extra readings.
2. Dual-die high-RAM prefill chunk promotion (``gpu_core_count() >= 65`` and
   effective RAM >= 192 GiB): promotes ``MTPLX_QWEN4_PREFILL_WIDE_CHUNK`` to
   ``8192`` and ``_auto_default_prefill_chunk_size`` to ``8192`` while keeping
   <= 40-core and < 192 GiB hosts strictly untouched at 4096/2048.
3. Wide-copy decode cliffs (``M=9..16``):
   - ``_fused_conv_norm_rows_applies`` obeys ``MTPLX_GDN_CONV_NORM_MAX_S``
     (default ``6`` to preserve exact shipped Lossless behavior, opt-in ``16``
     for wide-copy A/B ms/rd and KL checks; Class B/C rounding-order lowering
     vs eager conv+silu+l2norm chain).
   - ``hc_verify_read.down_projection`` non-split path caps ``nv <= 5`` and
     spreads passes across ``grid.z`` when ``rows > 5`` and ``hcd >= 4096``
     without altering ``_effective_nv``.
   - ``moe_grouped_verify._vec_lanes_for_rows`` pads odd widths (3, 5, 7, 9,
     11, 13, 15) to 4 lanes with ``v < RROWS`` guards.
"""

from __future__ import annotations

import shutil
import subprocess
from types import SimpleNamespace

import pytest

from mtplx.backends import family_settings as fs
from mtplx.batching.v3_scheduler import device_work_profile_for_chip
from mtplx.server.prefill_safety import (
    PREFILL_SKIP_CACHE_CLEAR_ENV,
    PREFILL_SKIP_CACHE_CLEAR_MAX_CACHE_BYTES,
    PREFILL_SKIP_CACHE_CLEAR_MIN_HEADROOM_BYTES,
    PREFILL_SKIP_CACHE_CLEAR_MIN_RAM_BYTES,
    PrefillWidthSteps,
    should_skip_prefill_cache_clear,
)

GIB = 1024**3


def test_skip_prefill_cache_clear_preserves_small_macs_and_caps() -> None:
    # 8-128 GiB Macs NEVER auto-skip, even with huge headroom.
    for ram_gib in (8, 16, 24, 36, 48, 64, 96, 128):
        assert not should_skip_prefill_cache_clear(
            engine_bytes=10 * GIB,
            limit_bytes=max(1, ram_gib - 8) * GIB,
            cache_bytes=2 * GIB,
            chunk_reserve_bytes=4 * GIB,
            total_ram_bytes=ram_gib * GIB,
            env={},
        )

    # 192-512 GiB Macs auto-skip when headroom >= max(32 GiB, 2*reserve) and cache bounded.
    assert should_skip_prefill_cache_clear(
        engine_bytes=110 * GIB,
        limit_bytes=500 * GIB,
        cache_bytes=8 * GIB,
        chunk_reserve_bytes=10 * GIB,
        total_ram_bytes=512 * GIB,
        env={},
    )
    assert should_skip_prefill_cache_clear(
        engine_bytes=110 * GIB,
        limit_bytes=180 * GIB,
        cache_bytes=4 * GIB,
        chunk_reserve_bytes=10 * GIB,
        total_ram_bytes=192 * GIB,
        env={},
    )

    # Tight headroom (< 32 GiB) forces clear even on 512 GiB host.
    assert not should_skip_prefill_cache_clear(
        engine_bytes=465 * GIB,
        limit_bytes=500 * GIB,
        cache_bytes=8 * GIB,
        chunk_reserve_bytes=4 * GIB,
        total_ram_bytes=512 * GIB,
        env={},
    )

    # Large chunk reserve (2 * reserve > 32 GiB) forces clear when headroom < 2 * reserve.
    assert not should_skip_prefill_cache_clear(
        engine_bytes=455 * GIB,
        limit_bytes=500 * GIB,
        cache_bytes=5 * GIB,
        chunk_reserve_bytes=24 * GIB,
        total_ram_bytes=512 * GIB,
        env={},
    )

    # Retained pool past 64 GiB or limit // 4 forces clear.
    assert not should_skip_prefill_cache_clear(
        engine_bytes=110 * GIB,
        limit_bytes=500 * GIB,
        cache_bytes=PREFILL_SKIP_CACHE_CLEAR_MAX_CACHE_BYTES + 1,
        chunk_reserve_bytes=8 * GIB,
        total_ram_bytes=512 * GIB,
        env={},
    )
    assert not should_skip_prefill_cache_clear(
        engine_bytes=20 * GIB,
        limit_bytes=160 * GIB,
        cache_bytes=41 * GIB,
        chunk_reserve_bytes=4 * GIB,
        total_ram_bytes=192 * GIB,
        env={},
    )

    # Explicit env override wins in both directions for strict A/B.
    assert should_skip_prefill_cache_clear(
        engine_bytes=90 * GIB,
        limit_bytes=96 * GIB,
        cache_bytes=4 * GIB,
        total_ram_bytes=128 * GIB,
        env={PREFILL_SKIP_CACHE_CLEAR_ENV: "1"},
    )
    assert not should_skip_prefill_cache_clear(
        engine_bytes=110 * GIB,
        limit_bytes=500 * GIB,
        cache_bytes=2 * GIB,
        total_ram_bytes=512 * GIB,
        env={PREFILL_SKIP_CACHE_CLEAR_ENV: "0"},
    )
    assert PREFILL_SKIP_CACHE_CLEAR_MIN_RAM_BYTES == 192 * GIB
    assert PREFILL_SKIP_CACHE_CLEAR_MIN_HEADROOM_BYTES == 32 * GIB


def test_width_steps_empty_pool_skips_without_extra_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx.core as mx
    import mtplx.generation as gen

    reads = 0

    def reading():
        nonlocal reads
        reads += 1
        return (110 * GIB, 500 * GIB)

    cleared: list[int] = []
    monkeypatch.delenv(PREFILL_SKIP_CACHE_CLEAR_ENV, raising=False)
    monkeypatch.setattr(gen, "_effective_prefill_ram_bytes", lambda: 512 * GIB)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 6 * GIB)
    monkeypatch.setattr(mx, "clear_cache", lambda: cleared.append(1))

    steps = PrefillWidthSteps(
        granted=8192,
        rungs=[8192, 4096, 2048],
        price=lambda w: (w // 1024) * GIB,
        reading=reading,
    )
    # Without a cached reading, empty_pool stays conservative and clears.
    steps.empty_pool()
    assert reads == 0
    assert steps.receipt["pool_empties"] == 1
    assert steps.receipt["pool_empty_skips"] == 0

    # After width_before_chunk caches the reading, empty_pool skips and never re-reads.
    assert steps.width_before_chunk(0) == 8192
    assert reads == 1
    steps.empty_pool()
    assert reads == 1
    assert steps.receipt["pool_empties"] == 1
    assert steps.receipt["pool_empty_skips"] == 1

    # Explicit =0 forces the clear even on 512 GiB.
    monkeypatch.setenv(PREFILL_SKIP_CACHE_CLEAR_ENV, "0")
    steps.empty_pool()
    assert reads == 1
    assert steps.receipt["pool_empties"] == 2
    assert len(cleared) == 2


def test_dual_die_high_ram_wide_chunk_promotion() -> None:
    assert not fs.is_dual_die_high_ram_host(gpu_cores=40, total_ram_bytes=128 * GIB)
    assert not fs.is_dual_die_high_ram_host(gpu_cores=40, total_ram_bytes=512 * GIB)
    assert not fs.is_dual_die_high_ram_host(gpu_cores=80, total_ram_bytes=128 * GIB)
    assert not fs.is_dual_die_high_ram_host(gpu_cores=64, total_ram_bytes=192 * GIB)
    assert fs.is_dual_die_high_ram_host(gpu_cores=65, total_ram_bytes=192 * GIB)
    assert fs.is_dual_die_high_ram_host(gpu_cores=80, total_ram_bytes=512 * GIB)

    for family in ("qwen4_exp", "qwen4_moe"):
        single_die = fs.fast_lane_env_stamp(family, capabilities=(fs.TENSOR_UNIT_GPU,))
        assert single_die["MTPLX_QWEN4_PREFILL_WIDE_CHUNK"] == "4096"
        dual_die = fs.fast_lane_env_stamp(
            family,
            capabilities=(fs.TENSOR_UNIT_GPU, fs.DUAL_DIE_HIGH_RAM_GPU),
        )
        assert dual_die["MTPLX_QWEN4_PREFILL_WIDE_CHUNK"] == "8192"
        no_nax = fs.fast_lane_env_stamp(family, capabilities=(fs.DUAL_DIE_HIGH_RAM_GPU,))
        assert "MTPLX_QWEN4_PREFILL_WIDE_CHUNK" not in no_nax

    # Dense qwen4 keeps no wide chunk stamp until measured on release weights.
    dense_dual = fs.fast_lane_env_stamp(
        "qwen4",
        capabilities=(fs.TENSOR_UNIT_GPU, fs.DUAL_DIE_HIGH_RAM_GPU),
    )
    assert "MTPLX_QWEN4_PREFILL_WIDE_CHUNK" not in dense_dual

    assert device_work_profile_for_chip("Apple M5 Ultra").max_prefill_chunk_tokens == 8192
    assert device_work_profile_for_chip("Apple M5 Max").max_prefill_chunk_tokens == 4096


def test_auto_default_prefill_chunk_size_dual_die_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx.core as mx
    import mtplx.generation as gen
    import mtplx.kernels.nax_q8_matmul as nax_q8

    monkeypatch.delenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", raising=False)
    monkeypatch.delenv("MTPLX_MEMORY_BUDGET", raising=False)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 100 * GIB)

    # 80c / 192 GiB -> 8192; 80c / 512 GiB -> 16384
    monkeypatch.setattr(nax_q8, "gpu_core_count", lambda: 80)
    monkeypatch.setattr(gen, "_effective_prefill_ram_bytes", lambda: 192 * GIB)
    assert gen._auto_default_prefill_chunk_size(context_tokens=26_000) == 8192
    monkeypatch.setattr(gen, "_effective_prefill_ram_bytes", lambda: 512 * GIB)
    assert gen._auto_default_prefill_chunk_size(context_tokens=26_000) == 16384
    ultra_stamp = fs.fast_lane_env_stamp(
        "qwen4_exp",
        capabilities=(fs.TENSOR_UNIT_GPU, fs.DUAL_DIE_HIGH_RAM_GPU, fs.DUAL_DIE_ULTRA_512G_GPU),
    )
    assert ultra_stamp["MTPLX_QWEN4_PREFILL_WIDE_CHUNK"] == "16384"

    # Force fallback keeps 4096.
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    assert gen._auto_default_prefill_chunk_size(context_tokens=26_000) == 4096
    monkeypatch.delenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", raising=False)

    # 40c / 512 GiB -> 4096; 80c / 128 GiB -> 4096 (or 2048 when tight).
    monkeypatch.setattr(nax_q8, "gpu_core_count", lambda: 40)
    assert gen._auto_default_prefill_chunk_size(context_tokens=26_000) == 4096
    monkeypatch.setattr(nax_q8, "gpu_core_count", lambda: 80)
    monkeypatch.setattr(gen, "_effective_prefill_ram_bytes", lambda: 128 * GIB)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 40 * GIB)
    assert gen._auto_default_prefill_chunk_size(context_tokens=26_000) == 4096

    # Tail coalesce ceiling stays 4096 so 8192 chunks never coalesce past _MAX_ROWS.
    assert gen._TAIL_COALESCE_MAX_ROWS == 4096


def test_moe_vec_lanes_padded_for_odd_widths() -> None:
    from mtplx.kernels import moe_grouped_verify as mgv

    assert mgv._vec_lanes_for_rows(1) == 1
    assert mgv._vec_lanes_for_rows(2) == 2
    for r in range(3, 17):
        vl = mgv._vec_lanes_for_rows(r)
        assert vl == 4, f"expected vl=4 for r={r}, got {vl}"
        rv = (r + vl - 1) // vl
        assert vl * rv >= r
        assert rv <= 4


def test_hc_down_non_split_caps_nv_and_preserves_effective_nv(monkeypatch: pytest.MonkeyPatch) -> None:
    from mtplx.kernels import hc_verify_read as hcr

    # Public _effective_nv contract stays unchanged.
    for r in (6, 8, 9, 13, 15, 16):
        assert hcr._effective_nv(r) == r

    captured: list[tuple[int, tuple[int, int, int]]] = []

    def fake_down_kernel(hc, width, lowrank, eps, rows, inject, nv):
        def _call(*, inputs, template, grid, threadgroup, output_shapes, output_dtypes):
            captured.append((nv, grid))
            return (None, None, None, None)

        return _call

    monkeypatch.setattr(hcr, "_down_kernel", fake_down_kernel)
    normed = SimpleNamespace(shape=(13, 10240), dtype="bf16")
    w_down = SimpleNamespace(shape=(320, 10240))
    w_inject = SimpleNamespace(shape=(4, 10240))
    hcr.down_projection(normed, w_down, w_inject, None, hc=4, eps=1e-6, split=False)
    assert captured == [(5, (128, 81, 3))]

    # Narrow K (hcd < 4096) keeps _effective_nv in 1 pass.
    captured.clear()
    small_normed = SimpleNamespace(shape=(9, 2048), dtype="bf16")
    small_w = SimpleNamespace(shape=(64, 2048))
    hcr.down_projection(small_normed, small_w, None, None, hc=2, eps=1e-6, split=False)
    assert captured == [(9, (128, 16, 1))]


def test_fused_conv_norm_rows_max_s_env_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx.core as mx
    from mtplx.kernels import gdn_conv_norm as gcn
    from mtplx.models import qwen4_exp as q4e

    monkeypatch.delenv("MTPLX_GDN_CONV_NORM_MAX_S", raising=False)
    assert q4e._fused_conv_norm_rows_max_s() == 6
    monkeypatch.setenv("MTPLX_GDN_CONV_NORM_MAX_S", "16")
    assert q4e._fused_conv_norm_rows_max_s() == 16
    monkeypatch.setenv("MTPLX_GDN_CONV_NORM_MAX_S", "0")
    assert q4e._fused_conv_norm_rows_max_s() == 1
    monkeypatch.setenv("MTPLX_GDN_CONV_NORM_MAX_S", "99")
    assert q4e._fused_conv_norm_rows_max_s() == 16
    monkeypatch.setenv("MTPLX_GDN_CONV_NORM_MAX_S", "not-an-int")
    assert q4e._fused_conv_norm_rows_max_s() == 6

    monkeypatch.setenv("MTPLX_FUSED_CONVNORM_VERIFY", "1")
    monkeypatch.delenv("MTPLX_GDN_CONV_NORM_MAX_S", raising=False)
    monkeypatch.setattr(gcn, "gdn_conv_norm_supported", lambda *a: True)
    monkeypatch.setattr(gcn, "device_supports_gdn_conv_norm_rows", lambda dt: True)
    stub = SimpleNamespace(
        training=False,
        conv1d=SimpleNamespace(bias=None, weight=SimpleNamespace(dtype=mx.bfloat16)),
        head_k_dim=128,
        head_v_dim=128,
        conv_dim=10240,
        key_dim=2048,
        conv_kernel_size=4,
    )
    cache = SimpleNamespace(lengths=None)
    applies = q4e.GatedDeltaNet._fused_conv_norm_rows_applies
    for s in (2, 4, 6):
        assert applies(stub, 1, s, None, cache)
    for s in (1, 7, 9, 13, 16, 17):
        assert not applies(stub, 1, s, None, cache)
    monkeypatch.setenv("MTPLX_GDN_CONV_NORM_MAX_S", "16")
    for s in (2, 6, 7, 9, 13, 16):
        assert applies(stub, 1, s, None, cache)
    assert not applies(stub, 1, 17, None, cache)


def test_offline_metal_compile_padded_router_and_down_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert shutil.which("xcrun") is not None, "xcrun required for offline Metal compile"
    import mlx.core as mx
    from mtplx.kernels import hc_verify_read as hcr
    from mtplx.kernels import moe_grouped_verify as mgv

    captured: list[dict[str, object]] = []

    def fake_kernel(
        name,
        input_names,
        output_names,
        source,
        header="",
        ensure_row_contiguous=True,
        atomic_outputs=False,
    ):
        captured.append(
            {
                "name": name,
                "inputs": list(input_names),
                "outputs": list(output_names),
                "source": source,
                "header": header,
            }
        )
        return object()

    attrs = {
        "threadgroup_position_in_grid": "uint3",
        "thread_index_in_simdgroup": "uint",
        "simdgroup_index_in_threadgroup": "uint",
        "thread_position_in_threadgroup": "uint3",
        "threadgroups_per_grid": "uint3",
        "thread_position_in_grid": "uint3",
    }

    def wrap_generated(entry: dict[str, object], msl_t: str) -> str:
        inputs = entry["inputs"]
        outputs = entry["outputs"]
        source = str(entry["source"])
        args = [
            f"const device {'uint' if str(n).endswith('weights') else msl_t}* {n} [[buffer({i})]]"
            for i, n in enumerate(inputs)
        ]
        args.extend(
            f"device {'half' if n == 'x_rot' else msl_t}* {n} [[buffer({len(inputs) + j})]]"
            for j, n in enumerate(outputs)
        )
        for attr, ty in attrs.items():
            if attr in source:
                args.append(f"{ty} {attr} [[{attr}]]")
        return f"{entry['header']}\nkernel void k(\n" + ",\n".join(args) + f"\n) {{\n{source}\n}}\n"

    def compile_msl(source: str, label: str) -> None:
        res = subprocess.run(
            ["xcrun", "-sdk", "macosx", "metal", "-x", "metal", "-std=metal3.1", "-c", "-", "-o", "/dev/null"],
            input=source,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"{label}: {res.stderr}"

    monkeypatch.setattr(mx.fast, "metal_kernel", fake_kernel)
    mgv._route_logits_kernel.cache_clear()
    mgv._route_logits_shared_kernel.cache_clear()
    try:
        for r in (3, 9, 13, 15):
            for dt, msl_t in ((mx.bfloat16, "bfloat"), (mx.float16, "half")):
                idx = len(captured)
                mgv._route_logits_kernel(r, 2560, 512, 8, 64, True, 4, 64, dt)
                entry = captured[idx]
                assert f"RROWS = {r}u" in str(entry["source"])
                assert str(entry["source"]).count("v < RROWS") >= 2
                compile_msl(wrap_generated(entry, msl_t), f"route_logits_r{r}_{msl_t}")
        for r in (3, 13):
            for dt, msl_t in ((mx.bfloat16, "bfloat"), (mx.float16, "half")):
                idx = len(captured)
                mgv._route_logits_shared_kernel(r, 2560, 512, 1024, 8, 64, 4, 64, 4, 64, dt)
                entry = captured[idx]
                assert f"RROWS = {r}u" in str(entry["source"])
                compile_msl(wrap_generated(entry, msl_t), f"route_shared_r{r}_{msl_t}")
    finally:
        mgv._route_logits_kernel.cache_clear()
        mgv._route_logits_shared_kernel.cache_clear()

    gemv_src, reason = hcr._gemv_template()
    assert gemv_src is not None, reason
    prelude = (
        "#include <metal_stdlib>\nusing namespace metal;\n#define METAL_FUNC\n"
        '#define MLX_MTL_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")\n'
        "struct complex64_t { float real; float imag; };\n"
    )
    sig_down = (
        "const device T* normed [[buffer(0)]],\n"
        "const device T* w_down [[buffer(1)]],\n"
        "const device T* w_inject [[buffer(2)]],\n"
        "const device T* sigmoid [[buffer(3)]],\n"
        "device T* mix [[buffer(4)]],\n"
        "device T* inject [[buffer(5)]],\n"
        "device T* down_raw [[buffer(6)]],\n"
        "device T* inject_raw [[buffer(7)]],\n"
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
        "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],\n"
        "uint3 threadgroups_per_grid [[threadgroups_per_grid]]"
    )
    for rows, nv in ((9, 5), (13, 5), (15, 5), (16, 4)):
        kl = hcr._k_lanes(rows, 320)
        for msl_t in ("bfloat", "half"):
            hdr = (
                prelude
                + f"using T = {msl_t};\n"
                + hcr._header(4, 2560, 320, 1e-6)
                + hcr._COMMON
                + gemv_src
                + f"constant constexpr int ROWS = {rows};\n"
                + f"constant constexpr int NV = {nv};\n"
                + f"constant constexpr int KL_DOWN = {kl};\n"
                + f"constant constexpr uint DOWN_BLOCKS = {(320 + 3) // 4}u;\n"
                + "constant constexpr uint INJECT_BLOCKS = 1u;\n"
                + "constant constexpr bool INJECT = true;\n"
            )
            compile_msl(
                f"{hdr}\nkernel void k(\n{sig_down}\n) {{\n{hcr._DOWN_SOURCE}\n}}\n",
                f"hc_down_r{rows}_nv{nv}_{msl_t}",
            )
