"""Pure-CPU unit, contract, mathematical-equivalence, and offline Metal compilation tests
for the fused Inkling prompt loop controller path:

- ``prompt_loop.CONTROLLER_RMS_INV`` & ``prompt_loop.CONTROLLER_RMS_INV_3``
- ``prompt_loop_nax.CONTROLLER_DOWN_NAX`` & ``prompt_loop_nax.CONTROLLER_DOWN_NAX_3``

ZERO GPU execution: every test runs with ``mx.default_device() == mx.cpu`` and compiles Metal
kernels offline via ``xcrun -sdk macosx metal`` (``-std=metal3.1 -Wall -Werror -c`` for
non-NAX kernels and ``-std=metal4.0 -Wall -Werror -c`` with MLX's installed ``tensor_tiles``
header for NAX kernels).
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _cpu_only():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _xcrun_metal_available() -> bool:
    if shutil.which("xcrun") is None:
        return False
    res = subprocess.run(
        ["xcrun", "-sdk", "macosx", "-find", "metal"],
        capture_output=True,
        text=True,
    )
    return res.returncode == 0


def _compile_metal(source: str, *, std: str, include_dir: Path | None = None) -> None:
    """Offline Metal compile with -Wall -Werror (-fsyntax-only AND -c AIR codegen)."""
    with tempfile.NamedTemporaryFile(suffix=".metal", mode="w", delete=False) as handle:
        handle.write(source)
        src_path = Path(handle.name)
    air_path = src_path.with_suffix(".air")
    inc_flags = ["-I", str(include_dir)] if include_dir is not None else []
    base_cmd = ["xcrun", "-sdk", "macosx", "metal", f"-std={std}", "-Wall", "-Werror", *inc_flags]
    try:
        syntax = subprocess.run(
            [*base_cmd, "-fsyntax-only", str(src_path)],
            capture_output=True,
            text=True,
        )
        assert syntax.returncode == 0, f"Metal ({std}) syntax failed:\n{syntax.stderr}"
        assert syntax.stderr.strip() == "", f"Metal ({std}) syntax warnings:\n{syntax.stderr}"

        codegen = subprocess.run(
            [*base_cmd, "-c", str(src_path), "-o", str(air_path)],
            capture_output=True,
            text=True,
        )
        assert codegen.returncode == 0, f"Metal ({std}) AIR codegen failed:\n{codegen.stderr}"
        assert codegen.stderr.strip() == "", f"Metal ({std}) AIR codegen warnings:\n{codegen.stderr}"
        assert air_path.is_file() and air_path.stat().st_size > 0
    finally:
        src_path.unlink(missing_ok=True)
        air_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 1. Offline Metal 3.1 & Metal 4.0 compilation (-Wall -Werror -c)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _xcrun_metal_available(), reason="macOS xcrun metal toolchain unavailable")
@pytest.mark.parametrize("width", [64, 128, 192, 2304, 4096])
def test_metal31_and_metal40_offline_compile_controller_rms_inv(width: int):
    from mtplx.models.inkling.fast import prompt_loop as PL

    tpg = PL._threads(width)
    eps_bits = PL._f32_bits(1e-6)
    mlx_inc = Path(mx.__file__).resolve().parent / "include"

    body = f"""
{PL._RMS}
template <int D, int NS, int SRC, int NM, int MSG, uint EPS, int TPG>
kernel void k_rms_inv(
    const device float* x [[buffer(0)]],
    const device float* msg [[buffer(1)]],
    device float* inv [[buffer(2)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{
{PL.CONTROLLER_RMS_INV}
}}
template <int D, int NS, int NM, uint EPS, int TPG>
kernel void k_rms_inv3(
    const device float* x [[buffer(0)]],
    const device float* msg [[buffer(1)]],
    device float* inv [[buffer(2)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{
{PL.CONTROLLER_RMS_INV_3}
}}
template [[host_name("k_rms_inv_ns1")]] kernel void k_rms_inv<{width}, 1, 0, 4, 3, {eps_bits}u, {tpg}>(
    const device float*, const device float*, device float*, uint3, uint, uint);
template [[host_name("k_rms_inv_ns3")]] kernel void k_rms_inv<{width}, 3, 2, 4, 1, {eps_bits}u, {tpg}>(
    const device float*, const device float*, device float*, uint3, uint, uint);
template [[host_name("k_rms_inv3_ns1")]] kernel void k_rms_inv3<{width}, 1, 4, {eps_bits}u, {tpg}>(
    const device float*, const device float*, device float*, uint3, uint, uint);
template [[host_name("k_rms_inv3_ns3")]] kernel void k_rms_inv3<{width}, 3, 4, {eps_bits}u, {tpg}>(
    const device float*, const device float*, device float*, uint3, uint, uint);
"""
    # Compile cleanly as strict Metal 3.1 (-std=metal3.1 -Wall -Werror -c)
    src_m31 = "#include <metal_stdlib>\nusing namespace metal;\n" + body
    _compile_metal(src_m31, std="metal3.1")

    # Also compile with MLX's actual utils.h under Metal 4.0 (-std=metal4.0 -Wall -Werror -c)
    src_m40 = '#include <metal_stdlib>\n#include "mlx/backend/metal/kernels/utils.h"\n' + body
    _compile_metal(src_m40, std="metal4.0", include_dir=mlx_inc)


@pytest.mark.skipif(not _xcrun_metal_available(), reason="macOS xcrun metal toolchain unavailable")
def test_metal31_and_metal40_offline_compile_existing_prompt_loop_kernels():
    from mtplx.models.inkling.fast import prompt_loop as PL

    mlx_inc = Path(mx.__file__).resolve().parent / "include"
    tpg = PL._threads(2304)
    eps_bits = PL._f32_bits(1e-6)

    # Pure Metal 3.1 check for CONTROLLER_MIX and CONTROLLER_FG_MIX(_3) with half/float
    src_m31 = f"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
template <int D, int NS, int SRC, int NM, int MSG>
kernel void k_mix(
    const device float* forget [[buffer(0)]],
    const device float* gain [[buffer(1)]],
    const device float* x [[buffer(2)]],
    const device float* msg [[buffer(3)]],
    device float* h [[buffer(4)]],
    constant const int* forget_shape [[buffer(5)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]]
) {{
{PL.CONTROLLER_MIX}
}}
template <int D, int NS, int SRC, int NM, int MSG>
kernel void k_fg(
    const device half* state [[buffer(0)]],
    const device half* fw [[buffer(1)]],
    const device half* gw [[buffer(2)]],
    const device float* x [[buffer(3)]],
    const device float* msg [[buffer(4)]],
    device float* h [[buffer(5)]],
    constant const int* state_shape [[buffer(6)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {{
{PL.CONTROLLER_FG_MIX}
}}
template [[host_name("k_mix_inst")]] kernel void k_mix<2304, 1, 0, 4, 3>(
    const device float*, const device float*, const device float*, const device float*,
    device float*, constant const int*, uint3);
template [[host_name("k_fg_inst")]] kernel void k_fg<2304, 1, 0, 4, 3>(
    const device half*, const device half*, const device half*, const device float*,
    const device float*, device float*, constant const int*, uint3, uint3, uint);
"""
    _compile_metal(src_m31, std="metal3.1")

    # Full MLX utils.h Metal 4.0 check for CONTROLLER_INPUTS(_3) and INPUT_NORMS (BF16 & FP16)
    for ot in ("bfloat16_t", "half"):
        src_m40 = f"""
#include <metal_stdlib>
#include "mlx/backend/metal/kernels/utils.h"
{PL._RMS}
template <typename M, int D, int NS, int SRC, int NM, int MSG, uint EPS, int TPG>
kernel void k_inputs(
    const device float* x [[buffer(0)]],
    const device float* msg [[buffer(1)]],
    device M* mixed [[buffer(2)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{
{PL.CONTROLLER_INPUTS}
}}
template <typename M, int D, int NS, int NM, uint EPS, int TPG>
kernel void k_inputs3(
    const device float* x [[buffer(0)]],
    const device float* msg [[buffer(1)]],
    device M* m0 [[buffer(2)]],
    device M* m1 [[buffer(3)]],
    device M* m2 [[buffer(4)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{
{PL.CONTROLLER_INPUTS_3}
}}
template <typename T, int D, int NS, bool PACKED, uint EPS, int TPG>
kernel void k_norms(
    const device float* h0 [[buffer(0)]],
    const device float* h1 [[buffer(1)]],
    const device float* h2 [[buffer(2)]],
    const device T* g0 [[buffer(3)]],
    const device T* g1 [[buffer(4)]],
    const device T* g2 [[buffer(5)]],
    device T* out0 [[buffer(6)]],
    device T* out1 [[buffer(7)]],
    device T* out2 [[buffer(8)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{
{PL.INPUT_NORMS}
}}
template [[host_name("k_inputs_i")]] kernel void k_inputs<{ot}, 2304, 1, 0, 4, 3, {eps_bits}u, {tpg}>(
    const device float*, const device float*, device {ot}*, uint3, uint, uint);
template [[host_name("k_inputs3_i1")]] kernel void k_inputs3<{ot}, 2304, 1, 4, {eps_bits}u, {tpg}>(
    const device float*, const device float*, device {ot}*, device {ot}*, device {ot}*, uint3, uint, uint);
template [[host_name("k_inputs3_i3")]] kernel void k_inputs3<{ot}, 2304, 3, 4, {eps_bits}u, {tpg}>(
    const device float*, const device float*, device {ot}*, device {ot}*, device {ot}*, uint3, uint, uint);
template [[host_name("k_norms_i0")]] kernel void k_norms<{ot}, 2304, 3, false, {eps_bits}u, {tpg}>(
    const device float*, const device float*, const device float*,
    const device {ot}*, const device {ot}*, const device {ot}*,
    device {ot}*, device {ot}*, device {ot}*, uint3, uint, uint);
template [[host_name("k_norms_i1")]] kernel void k_norms<{ot}, 2304, 3, true, {eps_bits}u, {tpg}>(
    const device float*, const device float*, const device float*,
    const device {ot}*, const device {ot}*, const device {ot}*,
    device {ot}*, device {ot}*, device {ot}*, uint3, uint, uint);
"""
        _compile_metal(src_m40, std="metal4.0", include_dir=mlx_inc)


@pytest.mark.skipif(not _xcrun_metal_available(), reason="macOS xcrun metal toolchain unavailable")
@pytest.mark.parametrize("mt", ["bfloat16_t", "half", "float"])
@pytest.mark.parametrize("width", [64, 128, 2304, 4096])
def test_metal40_offline_compile_controller_down_nax_and_down_nax3(mt: str, width: int):
    from mtplx.kernels.library_headers import text
    from mtplx.models.inkling.fast import prompt_loop_nax as PLN

    hdr, why = text("tensor_tiles")
    assert hdr is not None, f"tensor_tiles header missing: {why}"
    mlx_inc = Path(mx.__file__).resolve().parent / "include"

    src = f"""
#include <metal_stdlib>
#include "mlx/backend/metal/kernels/utils.h"
{hdr}
using namespace mlx::steel;
{PLN._DOWN_HEADER}
template <typename MT, int D, int NS, int SRC, int NM, int MSG>
kernel void k_down_nax(
    const device float* x [[buffer(0)]],
    const device float* msg [[buffer(1)]],
    const device float* inv [[buffer(2)]],
    const device MT* dw [[buffer(3)]],
    device MT* state [[buffer(4)]],
    constant const int* x_shape [[buffer(5)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {{
{PLN.CONTROLLER_DOWN_NAX}
}}
template <typename MT, int D, int NS, int NM>
kernel void k_down_nax3(
    const device float* x [[buffer(0)]],
    const device float* msg [[buffer(1)]],
    const device float* inv [[buffer(2)]],
    const device MT* dw0 [[buffer(3)]],
    const device MT* dw1 [[buffer(4)]],
    const device MT* dw2 [[buffer(5)]],
    device MT* s0 [[buffer(6)]],
    device MT* s1 [[buffer(7)]],
    device MT* s2 [[buffer(8)]],
    constant const int* x_shape [[buffer(9)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {{
{PLN.CONTROLLER_DOWN_NAX_3}
}}
template [[host_name("k_down_nax_ns1")]] kernel void k_down_nax<{mt}, {width}, 1, 0, 4, 3>(
    const device float*, const device float*, const device float*, const device {mt}*,
    device {mt}*, constant const int*, uint3, uint);
template [[host_name("k_down_nax_ns3")]] kernel void k_down_nax<{mt}, {width}, 3, 2, 4, 1>(
    const device float*, const device float*, const device float*, const device {mt}*,
    device {mt}*, constant const int*, uint3, uint);
template [[host_name("k_down_nax3_ns1")]] kernel void k_down_nax3<{mt}, {width}, 1, 4>(
    const device float*, const device float*, const device float*,
    const device {mt}*, const device {mt}*, const device {mt}*,
    device {mt}*, device {mt}*, device {mt}*,
    constant const int*, uint3, uint);
template [[host_name("k_down_nax3_ns3")]] kernel void k_down_nax3<{mt}, {width}, 3, 4>(
    const device float*, const device float*, const device float*,
    const device {mt}*, const device {mt}*, const device {mt}*,
    device {mt}*, device {mt}*, device {mt}*,
    constant const int*, uint3, uint);
"""
    _compile_metal(src, std="metal4.0", include_dir=mlx_inc)


# ---------------------------------------------------------------------------
# 2. Source contracts: zero TG / zero barriers in NAX, 1 barrier in RMS-inv
# ---------------------------------------------------------------------------


def test_kernel_source_contracts_zero_barrier_nax_and_single_barrier_rms_inv():
    from mtplx.models.inkling.fast import prompt_loop as PL
    from mtplx.models.inkling.fast import prompt_loop_nax as PLN

    # CONTROLLER_DOWN_NAX(_3) and _DOWN_HEADER must use ZERO threadgroup memory and ZERO barriers
    for src in (PLN._DOWN_HEADER, PLN.CONTROLLER_DOWN_NAX, PLN.CONTROLLER_DOWN_NAX_3):
        assert "threadgroup " not in src
        assert "threadgroup_barrier" not in src
    assert "BaseNAXFrag::get_coord()" in PLN.CONTROLLER_DOWN_NAX
    assert "BaseNAXFrag::get_coord()" in PLN.CONTROLLER_DOWN_NAX_3
    assert "NAXTile<MT, 2, 2>" in PLN._DOWN_HEADER
    assert "NAXTile<float, 2, 2>" in PLN._DOWN_HEADER
    assert "tile_matmad_nax" in PLN._DOWN_HEADER
    assert "static_cast<MT>(1.0f * (v[e] * iv))" in PLN._DOWN_HEADER
    assert "acc.store(st_dst, RANK_NAX)" in PLN.CONTROLLER_DOWN_NAX
    assert "acc.store_rows(st_dst, RANK_NAX, short(live_rows))" in PLN.CONTROLLER_DOWN_NAX
    assert "acc.store(st_dst, RANK_NAX)" in PLN.CONTROLLER_DOWN_NAX_3
    assert "acc.store_rows(st_dst, RANK_NAX, short(live_rows))" in PLN.CONTROLLER_DOWN_NAX_3

    # CONTROLLER_RMS_INV(_3): single barrier per execution path, float4 loads, float2 tiny output,
    # zero mixed buffer writes!
    assert PL.CONTROLLER_RMS_INV.count("threadgroup_barrier") == 1
    assert PL.CONTROLLER_RMS_INV_3.count("threadgroup_barrier") == 2  # 1 in NS==1, 1 in NS==3
    for src in (PL.CONTROLLER_RMS_INV, PL.CONTROLLER_RMS_INV_3):
        assert "mtplx_load4_f32" in src
        assert "mtplx_sq4" in src
        assert "mtplx_rms_finish" in src
        assert "float2(" in src
        assert "mtplx_store4_norm" not in src
    assert "if (NS == 1)" in PL.CONTROLLER_RMS_INV_3


# ---------------------------------------------------------------------------
# 3. Eligibility, rollback switches, and input validation (pure CPU)
# ---------------------------------------------------------------------------


def test_down_nax_eligibility_and_rollback_switches(monkeypatch):
    from mtplx.models.inkling.fast import prompt_loop_nax as PLN

    monkeypatch.delenv(PLN.ENV_SWITCH, raising=False)
    monkeypatch.delenv(PLN.DOWN_ENV_SWITCH, raising=False)

    assert PLN.enabled() is True
    assert PLN.down_enabled() is True
    # CPU device cleanly reports unavailable ("cpu")
    assert PLN.down_available() == (False, "cpu")

    # MTPLX_INKLING_PROMPT_LOOP_DOWN_NAX=0 disables ONLY down_nax while keeping FG_MIX_NAX enabled
    for off in ("0", "off", "false", "no"):
        monkeypatch.setenv(PLN.DOWN_ENV_SWITCH, off)
        assert PLN.enabled() is True
        assert PLN.down_enabled() is False
        assert PLN.down_available() == (False, "disabled")

    # MTPLX_INKLING_PROMPT_LOOP_NAX=0 disables BOTH
    monkeypatch.delenv(PLN.DOWN_ENV_SWITCH, raising=False)
    monkeypatch.setenv(PLN.ENV_SWITCH, "0")
    assert PLN.enabled() is False
    assert PLN.down_enabled() is False
    assert PLN.down_available() == (False, "disabled")

    # Simulate M5 NAX availability to exercise every eligibility gate on CPU
    monkeypatch.delenv(PLN.ENV_SWITCH, raising=False)
    monkeypatch.delenv(PLN.DOWN_ENV_SWITCH, raising=False)
    monkeypatch.setattr(PLN, "available", lambda: (True, None))
    assert PLN.down_available() == (True, None)

    for dt in (mx.bfloat16, mx.float16, mx.float32):
        for width in (64, 128, 192, 2304, 4096):
            for ns in (1, 3):
                x = mx.zeros((40, ns, width), dtype=mx.float32)
                msg = mx.zeros((40, 4, width), dtype=mx.float32)
                dw = mx.zeros((64, 2 * width), dtype=dt)
                assert PLN.down_eligible(x, msg, dw) == (True, None)

    ok_x = mx.zeros((40, 1, 2304), dtype=mx.float32)
    ok_m = mx.zeros((40, 4, 2304), dtype=mx.float32)
    ok_dw = mx.zeros((64, 4608), dtype=mx.bfloat16)

    # Non-array down_w (e.g., quantized wrapper) declined cleanly
    assert PLN.down_eligible(ok_x, ok_m, object()) == (False, "array_type")
    # Bad ndim / shape
    assert PLN.down_eligible(mx.zeros((40, 2304), dtype=mx.float32), ok_m, ok_dw) == (False, "ndim")
    assert PLN.down_eligible(ok_x, mx.zeros((41, 4, 2304), dtype=mx.float32), ok_dw) == (False, "shape")
    # Bad width (not multiple of 64 or > 4096)
    assert PLN.down_eligible(
        mx.zeros((40, 1, 100), dtype=mx.float32),
        mx.zeros((40, 4, 100), dtype=mx.float32),
        mx.zeros((64, 200), dtype=mx.bfloat16),
    ) == (False, "width")
    assert PLN.down_eligible(
        mx.zeros((40, 1, 4160), dtype=mx.float32),
        mx.zeros((40, 4, 4160), dtype=mx.float32),
        mx.zeros((64, 8320), dtype=mx.bfloat16),
    ) == (False, "width")
    # Bad rank / weight shape / dtypes
    assert PLN.down_eligible(ok_x, ok_m, mx.zeros((32, 4608), dtype=mx.bfloat16)) == (False, "rank")
    assert PLN.down_eligible(ok_x, ok_m, mx.zeros((64, 2304), dtype=mx.bfloat16)) == (False, "weight_shape")
    assert PLN.down_eligible(mx.zeros((40, 1, 2304), dtype=mx.bfloat16), ok_m, ok_dw) == (False, "stream_dtype")
    assert PLN.down_eligible(ok_x, mx.zeros((40, 4, 2304), dtype=mx.float16), ok_dw) == (False, "stream_dtype")
    assert PLN.down_eligible(ok_x, ok_m, mx.zeros((64, 4608), dtype=mx.int32)) == (False, "weight_dtype")

    # DOWN_ENV_SWITCH=0 overrides available() immediately
    monkeypatch.setenv(PLN.DOWN_ENV_SWITCH, "0")
    assert PLN.down_eligible(ok_x, ok_m, ok_dw) == (False, "disabled")


def test_rms_inv_and_down_nax_argument_validation(monkeypatch):
    from mtplx.models.inkling.fast import prompt_loop as PL
    from mtplx.models.inkling.fast import prompt_loop_nax as PLN

    monkeypatch.delenv(PLN.ENV_SWITCH, raising=False)
    monkeypatch.delenv(PLN.DOWN_ENV_SWITCH, raising=False)
    monkeypatch.setattr(PLN, "available", lambda: (True, None))

    x_ns1 = mx.zeros((40, 1, 2304), dtype=mx.float32)
    x_ns2 = mx.zeros((40, 2, 2304), dtype=mx.float32)
    msg = mx.zeros((40, 4, 2304), dtype=mx.float32)
    msg_short = mx.zeros((40, 2, 2304), dtype=mx.float32)
    dw = mx.zeros((64, 4608), dtype=mx.bfloat16)
    inv2 = mx.zeros((40, 2), dtype=mx.float32)
    inv6 = mx.zeros((40, 6), dtype=mx.float32)

    with pytest.raises(ValueError, match="out of range for NS=1"):
        PL.controller_rms_inv(x_ns1, 1, msg, 0, 1e-6)
    with pytest.raises(ValueError, match="out of range for NM=4"):
        PL.controller_rms_inv(x_ns1, 0, msg, 4, 1e-6)
    with pytest.raises(ValueError, match="NS in \\(1, 3\\)"):
        PL.controller_rms_inv_3(x_ns2, msg, 1e-6)
    with pytest.raises(ValueError, match="NM >= 3"):
        PL.controller_rms_inv_3(x_ns1, msg_short, 1e-6)

    with pytest.raises(ValueError, match="out of range for NS=1"):
        PLN.controller_down_nax(x_ns1, 1, msg, 0, inv2, dw)
    with pytest.raises(ValueError, match="out of range for NM=4"):
        PLN.controller_down_nax(x_ns1, 0, msg, 4, inv2, dw)
    with pytest.raises(ValueError, match="inv must be float32"):
        PLN.controller_down_nax(x_ns1, 0, msg, 0, mx.zeros((40, 6), dtype=mx.float32), dw)
    with pytest.raises(ValueError, match="inv must be float32"):
        PLN.controller_down_nax(x_ns1, 0, msg, 0, inv2.astype(mx.bfloat16), dw)

    with pytest.raises(ValueError, match="expects 3 down weights"):
        PLN.controller_down_nax_3(x_ns1, msg, inv6, [dw, dw])
    with pytest.raises(ValueError, match="homogeneous down weight dtypes"):
        PLN.controller_down_nax_3(x_ns1, msg, inv6, [dw, dw, dw.astype(mx.float16)])
    with pytest.raises(ValueError, match="NS in \\(1, 3\\)"):
        PLN.controller_down_nax_3(x_ns2, msg, inv6, [dw, dw, dw])
    with pytest.raises(ValueError, match="NM >= 3"):
        PLN.controller_down_nax_3(x_ns1, msg_short, inv6, [dw, dw, dw])
    with pytest.raises(ValueError, match="inv must be float32"):
        PLN.controller_down_nax_3(x_ns1, msg, inv2, [dw, dw, dw])


# ---------------------------------------------------------------------------
# 4. Wiring, launch geometry, and fallback routing (mocked kernel dispatch)
# ---------------------------------------------------------------------------


def test_prompt_loop_routing_nax_default_rollback_and_fallback(monkeypatch):
    from mtplx.models.inkling import model as M
    from mtplx.models.inkling.fast import prompt_loop as PL
    from mtplx.models.inkling.fast import prompt_loop_nax as PLN

    calls: list[tuple[str, dict]] = []

    def fake_kernel_factory(tag: str):
        def _launch(**kw):
            calls.append((tag, kw))
            return [mx.zeros(s, dtype=d) for s, d in zip(kw["output_shapes"], kw["output_dtypes"])]

        return _launch

    monkeypatch.setattr(PL, "_kernel", lambda which: fake_kernel_factory(f"pl.{which}"))
    monkeypatch.setattr(PLN, "_down_nax_kernel", lambda: fake_kernel_factory("nax.down"))
    monkeypatch.setattr(PLN, "_down_nax3_kernel", lambda: fake_kernel_factory("nax.down3"))
    monkeypatch.setattr(PLN, "_fg_mix_nax_kernel", lambda: fake_kernel_factory("nax.fg"))
    monkeypatch.setattr(PLN, "_fg_mix_nax3_kernel", lambda: fake_kernel_factory("nax.fg3"))
    monkeypatch.setattr(
        M,
        "shared_linear",
        lambda x, weights, where, tape=None: (
            calls.append((f"mlx.{where}", {"x_shape": x.shape, "n": len(weights)})),
            [mx.zeros((*x.shape[:-1], w.shape[0]), dtype=x.dtype) for w in weights],
        )[1],
    )

    def make_ctrl(dt=mx.bfloat16):
        return SimpleNamespace(
            down=mx.zeros((64, 4608), dtype=dt),
            forget=mx.zeros((2304, 64), dtype=dt),
            gain=mx.zeros((2304, 64), dtype=dt),
        )

    rows = 2048
    x_ns1 = mx.zeros((rows, 1, 2304), dtype=mx.float32)
    x_ns3 = mx.zeros((rows, 3, 2304), dtype=mx.float32)
    msg = mx.zeros((rows, 4, 2304), dtype=mx.float32)
    ctrls = [make_ctrl() for _ in range(3)]

    # Case A: M5 NAX default ON -> 3 launches for 3 controllers (rms_inv3 + down3 + fg3),
    # ZERO mixed buffer writes, ZERO shared_linear!
    monkeypatch.delenv("MTPLX_INKLING_PROMPT_LOOP_FUSED", raising=False)
    monkeypatch.delenv(PLN.ENV_SWITCH, raising=False)
    monkeypatch.delenv(PLN.DOWN_ENV_SWITCH, raising=False)
    monkeypatch.setattr(PLN, "available", lambda: (True, None))

    for x_in, expected_rms_tgs in ((x_ns1, rows), (x_ns3, rows * 3)):
        calls.clear()
        out3 = PL._controllers_batched(ctrls, x_in, msg, 1e-6)
        assert out3 is not None and len(out3) == 3
        names = [c[0] for c in calls]
        assert names == ["pl.rms_inv3", "nax.down3", "nax.fg3"]
        rms_kw = calls[0][1]
        down_kw = calls[1][1]
        assert rms_kw["output_shapes"] == [(rows, 6)]
        assert rms_kw["output_dtypes"] == [mx.float32]
        assert rms_kw["threadgroup"] == (192, 1, 1)
        assert rms_kw["grid"] == (expected_rms_tgs * 192, 1, 1)
        assert down_kw["output_shapes"] == [(rows, 64)] * 3
        assert down_kw["output_dtypes"] == [mx.bfloat16] * 3
        assert down_kw["threadgroup"] == (PLN.DOWN_THREADS, 1, 1)
        assert down_kw["grid"] == (3 * PLN.DOWN_THREADS, rows // PLN.DOWN_BM, 1)

    # Single controller (MLP) default ON -> rms_inv + down + fg (3 launches, ZERO mixed!)
    calls.clear()
    out1 = PL.controller(ctrls[0], x_ns1, 0, msg, 3, 1e-6)
    assert out1.shape == (rows, 2304) and out1.dtype == mx.float32
    assert [c[0] for c in calls] == ["pl.rms_inv", "nax.down", "nax.fg"]
    assert calls[0][1]["output_shapes"] == [(rows, 2)]
    assert calls[1][1]["output_shapes"] == [(rows, 64)]
    assert calls[1][1]["grid"] == (PLN.DOWN_THREADS, rows // PLN.DOWN_BM, 1)

    # Case B: Rollback MTPLX_INKLING_PROMPT_LOOP_DOWN_NAX=0 -> falls back to inputs(_3) + shared_linear,
    # while still keeping FG_MIX_NAX(_3) active!
    monkeypatch.setenv(PLN.DOWN_ENV_SWITCH, "0")
    calls.clear()
    PL._controllers_batched(ctrls, x_ns1, msg, 1e-6)
    assert [c[0] for c in calls] == [
        "pl.inputs3",
        "mlx.controller_down",
        "mlx.controller_down",
        "mlx.controller_down",
        "nax.fg3",
    ]
    calls.clear()
    PL.controller(ctrls[0], x_ns1, 0, msg, 3, 1e-6)
    assert [c[0] for c in calls] == ["pl.inputs", "mlx.controller_down", "nax.fg"]

    # Case C: Non-NAX GPU (M1-M4: available() -> no_tensor_units) -> clean fallback to simdgroup path
    monkeypatch.delenv(PLN.DOWN_ENV_SWITCH, raising=False)
    monkeypatch.setattr(PLN, "available", lambda: (False, "no_tensor_units"))
    calls.clear()
    PL._controllers_batched(ctrls, x_ns1, msg, 1e-6)
    assert [c[0] for c in calls] == [
        "pl.inputs3",
        "mlx.controller_down",
        "mlx.controller_down",
        "mlx.controller_down",
        "pl.fg_mix3",
    ]
    calls.clear()
    PL.controller(ctrls[0], x_ns1, 0, msg, 3, 1e-6)
    assert [c[0] for c in calls] == ["pl.inputs", "mlx.controller_down", "pl.fg_mix"]

    # Case D: MTPLX_INKLING_PROMPT_LOOP_FUSED=0 -> strict Class-A unfused path (never calls down_nax)
    monkeypatch.setattr(PLN, "available", lambda: (True, None))
    monkeypatch.setenv("MTPLX_INKLING_PROMPT_LOOP_FUSED", "0")
    calls.clear()
    assert PL._controllers_batched(ctrls, x_ns1, msg, 1e-6) is None
    assert calls == []
    PL.controller(ctrls[0], x_ns1, 0, msg, 3, 1e-6)
    assert [c[0] for c in calls] == ["pl.inputs", "mlx.controller_down", "mlx.controller_mix", "pl.mix"]


# ---------------------------------------------------------------------------
# 5. Exact register-layout bijection & mathematical equivalence (pure CPU)
# ---------------------------------------------------------------------------


def _base_nax_get_coord(lane: int) -> tuple[int, int]:
    """Exact replica of mlx::steel::BaseNAXFrag::get_coord() from steel/gemm/nax.h."""
    qid = lane >> 2
    fm = (qid & 4) | ((lane >> 1) & 3)
    fn = ((qid & 2) | (lane & 1)) * 4
    return fn, fm  # (x=col, y=row)


def test_base_nax_frag_get_coord_is_exact_16x16_bijection():
    """Verify every lane's (sc.x, sc.y) with pair_row in {0,1} and e in {0..3} covers all 256
    coordinates of a 16x16 NAX fragment exactly once with 16-byte aligned sc.x."""
    covered: set[tuple[int, int]] = set()
    for lane in range(32):
        fn, fm = _base_nax_get_coord(lane)
        assert fn in (0, 4, 8, 12)
        assert 0 <= fm < 8
        for pr in range(2):
            for e in range(4):
                coord = (pr * 8 + fm, fn + e)
                assert coord not in covered, f"duplicate coord {coord} at lane={lane}"
                covered.add(coord)
    assert len(covered) == 256
    assert covered == {(r, c) for r in range(16) for c in range(16)}


def _sim_rms_inv_row(row_f32: np.ndarray, eps: float) -> np.float32:
    """Exact CPU replica of CONTROLLER_RMS_INV's 128-elem group simd_sum + rsqrt."""
    width = int(row_f32.shape[0])
    ng = (width + 127) // 128
    totals = np.zeros(32, dtype=np.float32)
    for g in range(ng):
        lane_sums = np.zeros(32, dtype=np.float32)
        for lane in range(32):
            col = g * 128 + lane * 4
            acc = np.float32(0.0)
            for i in range(4):
                if col + i < width:
                    v = np.float32(row_f32[col + i])
                    acc = np.float32(acc + np.float32(v * v))
            lane_sums[lane] = acc
        # Pairwise tree sum matching simd_sum across 32 lanes
        s = lane_sums.copy()
        for stride in (1, 2, 4, 8, 16):
            s = (s[0::2] + s[1::2]).astype(np.float32)
        totals[g] = s[0]
    s = totals.copy()
    for stride in (1, 2, 4, 8, 16):
        s = (s[0::2] + s[1::2]).astype(np.float32)
    mean_sq = np.float32(s[0] / np.float32(width))
    return np.float32(1.0 / np.sqrt(np.float64(np.float32(mean_sq + np.float32(eps)))))


def _sim_down_nax_tile(
    x_np: np.ndarray,
    src: int,
    msg_np: np.ndarray,
    msg_idx: int,
    inv_np: np.ndarray,
    dw_mx: mx.array,
) -> mx.array:
    """Exact CPU simulation of CONTROLLER_DOWN_NAX's BaseNAXFrag register loading,
    on-the-fly norm + static_cast<MT>(1.0f * (v * inv)), STEP_K=32 traversal over x then msg,
    and FP32 NAXTile accumulation -> MT output (including live_rows < 32 tail tiles)."""
    rows, _ns, width = x_np.shape
    mt = dw_mx.dtype
    dw_f32 = np.asarray(dw_mx.astype(mx.float32), dtype=np.float32)

    # Reconstruct the exact MT input matrix that CONTROLLER_DOWN_NAX loads via BaseNAXFrag::get_coord()
    a_x_tiles = np.zeros((rows, width), dtype=np.float32)
    a_m_tiles = np.zeros((rows, width), dtype=np.float32)
    n_tiles = (rows + 31) // 32
    for tile_y in range(n_tiles):
        own_row = tile_y * 32
        live_rows = min(32, rows - own_row)
        for lane in range(32):
            px, py = _base_nax_get_coord(lane)
            for k0 in range(0, width, 32):
                for fr in range(2):
                    for fk in range(2):
                        koff = k0 + fk * 16 + px
                        for pr in range(2):
                            lr = fr * 16 + pr * 8 + py
                            if lr < live_rows:
                                gr = own_row + lr
                                iv_x = np.float32(inv_np[gr, 0])
                                iv_m = np.float32(inv_np[gr, 1])
                                vx = np.float32(1.0) * (x_np[gr, src, koff : koff + 4] * iv_x)
                                vm = np.float32(1.0) * (msg_np[gr, msg_idx, koff : koff + 4] * iv_m)
                                # Exact cast to MT then back to FP32 for NAX MMA input
                                a_x_tiles[gr, koff : koff + 4] = np.asarray(
                                    mx.array(vx, dtype=mx.float32).astype(mt).astype(mx.float32)
                                )
                                a_m_tiles[gr, koff : koff + 4] = np.asarray(
                                    mx.array(vm, dtype=mx.float32).astype(mt).astype(mx.float32)
                                )

    # Accumulate in ascending 16-deep fragments (matching tile_matmad_nax over x then msg)
    acc = np.zeros((rows, 64), dtype=np.float32)
    for k0 in range(0, width, 16):
        acc += a_x_tiles[:, k0 : k0 + 16] @ dw_f32[:, k0 : k0 + 16].T
    for k0 in range(0, width, 16):
        acc += a_m_tiles[:, k0 : k0 + 16] @ dw_f32[:, width + k0 : width + k0 + 16].T
    return mx.array(acc, dtype=mx.float32).astype(mt)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32], ids=["bf16", "fp16", "fp32"])
@pytest.mark.parametrize("rows,ns,width", [(33, 1, 128), (40, 3, 256), (63, 1, 64), (64, 3, 128)])
def test_on_the_fly_norm_and_down_nax_matches_model_controller_cpu(dtype, rows: int, ns: int, width: int):
    from mtplx.models.inkling.model import Controller

    ks = mx.random.split(mx.random.key(rows * 31 + ns * 7 + width), 8)
    x = mx.random.normal((rows, ns, width), key=ks[0]) * 2.0
    msg = mx.random.normal((rows, 4, width), key=ks[1]) * 0.7
    dw = (mx.random.normal((64, 2 * width), key=ks[2]) * 0.05).astype(dtype)
    fw = (mx.random.normal((width, 64), key=ks[3]) * 0.15).astype(dtype)
    gw = (mx.random.normal((width, 64), key=ks[4]) * 0.15).astype(dtype)
    mx.eval(x, msg, dw, fw, gw)

    x_np = np.asarray(x, dtype=np.float32)
    msg_np = np.asarray(msg, dtype=np.float32)
    eps = 1e-6

    ctrl = Controller({"c.down_weight": dw, "c.forget_weight": fw, "c.gain_weight": gw}, "c")

    for c_idx in range(3):
        src = 0 if ns == 1 else c_idx
        inv = np.empty((rows, 2), dtype=np.float32)
        for r in range(rows):
            inv[r, 0] = _sim_rms_inv_row(x_np[r, src], eps)
            inv[r, 1] = _sim_rms_inv_row(msg_np[r, c_idx], eps)

        # Verify simulated inv matches MLX rms_norm reciprocal RMS to < 1e-6 rel
        x_norm_ref = mx.fast.rms_norm(x[:, src], None, eps)
        m_norm_ref = mx.fast.rms_norm(msg[:, c_idx], None, eps)
        x_norm_got = x[:, src] * mx.array(inv[:, 0:1])
        m_norm_got = msg[:, c_idx] * mx.array(inv[:, 1:2])
        mx.eval(x_norm_ref, m_norm_ref, x_norm_got, m_norm_got)
        assert float(mx.max(mx.abs(x_norm_got - x_norm_ref)).item()) < 1e-5
        assert float(mx.max(mx.abs(m_norm_got - m_norm_ref)).item()) < 1e-5

        # Verify on-the-fly down projection matches reference mixed @ down_w.T
        state_got = _sim_down_nax_tile(x_np, src, msg_np, c_idx, inv, dw)
        mixed_ref = mx.concatenate([x_norm_ref, m_norm_ref], axis=-1).astype(dtype)
        state_ref = (mixed_ref.astype(mx.float32) @ dw.astype(mx.float32).T).astype(dtype)
        mx.eval(state_got, state_ref)
        assert state_got.shape == (rows, 64) and state_got.dtype == dtype
        max_state_err = float(mx.max(mx.abs(state_got.astype(mx.float32) - state_ref.astype(mx.float32))).item())
        ulp = 2.0**-7 if dtype == mx.bfloat16 else (2.0**-10 if dtype == mx.float16 else 1e-5)
        assert max_state_err <= max(4.0 * ulp, 1e-5), (dtype, rows, ns, width, max_state_err)

        # End-to-end controller output parity against model.Controller
        f_got = state_got.astype(mx.float32) @ fw.astype(mx.float32).T
        g_got = state_got.astype(mx.float32) @ gw.astype(mx.float32).T
        h_got = (1.0 - mx.tanh(f_got)) * x[:, src] + mx.tanh(g_got) * msg[:, c_idx]
        h_ref = ctrl(x[:, src], msg[:, c_idx], eps)
        mx.eval(h_got, h_ref)
        assert h_got.shape == h_ref.shape and h_got.dtype == mx.float32
        max_h_err = float(mx.max(mx.abs(h_got - h_ref)).item())
        mean_h_err = float(mx.mean(mx.abs(h_got - h_ref)).item())
        assert max_h_err <= 2e-2 and mean_h_err <= 1e-4, (dtype, rows, ns, width, max_h_err, mean_h_err)
