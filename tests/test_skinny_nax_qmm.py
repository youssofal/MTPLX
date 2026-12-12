"""CPU contract tests and serialized GPU parity tests for skinny NAX QMM.

``mtplx.kernels.skinny_nax_qmm`` serves affine quantized matmuls in the
``M in 9..48`` band on Apple Silicon tensor-unit (M5+) GPUs, and is wired into
``AffineWeight.product`` in ``mtplx.models.inkling.precision``.

Under ``MLX_DEFAULT_DEVICE=cpu`` (and on non-NAX Macs), GPU parity tests skip
cleanly while every CPU contract, bit-unpacking oracle, fallback/rollback
switch, and offline ``xcrun -sdk macosx metal`` compilation check runs with
zero GPU dispatches.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import tempfile

import mlx.core as mx
import numpy as np
import pytest

from mtplx import nax_detect
from mtplx.kernels import library_headers
from mtplx.kernels import skinny_nax_qmm as qmm
from mtplx.models.inkling.precision import AffineWeight


def _on_gpu_with_nax() -> bool:
    if os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu":
        return False
    if not mx.metal.is_available():
        return False
    try:
        if mx.default_device() != mx.gpu:
            return False
    except Exception:
        return False
    return nax_detect.nax_available() and qmm._nax_header() is not None


needs_nax_gpu = pytest.mark.skipif(
    not _on_gpu_with_nax(),
    reason="requires default Metal GPU device with tensor units (skipped under MLX_DEFAULT_DEVICE=cpu)",
)


class _Spec:
    def __init__(self, shape, dtype) -> None:
        self.shape = tuple(shape)
        self.dtype = dtype

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        total = 1
        for d in self.shape:
            total *= int(d)
        return total

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _Spec(shape, self.dtype)


@pytest.fixture(autouse=True)
def _reset_qmm_state(monkeypatch):
    monkeypatch.setattr(qmm, "_BROKEN_REASON", None)
    monkeypatch.setattr(
        qmm,
        "_STATS",
        {"calls": 0, "fallbacks": 0, "header_failures": 0, "launch_errors": 0},
    )


# ---------------------------------------------------------------------------
# CPU-only contract tests (zero GPU dispatches)
# ---------------------------------------------------------------------------


def test_tile_selection_and_launch_geometry():
    for rows in range(9, 17):
        assert qmm.select_tile_m(rows) == 16
    for rows in range(17, 33):
        assert qmm.select_tile_m(rows) == 32
    for rows in range(33, 49):
        assert qmm.select_tile_m(rows) == 48

    assert qmm.select_tile_k(64) == 64
    assert qmm.select_tile_k(2304) == 64
    assert qmm.select_tile_k(96) == 32
    assert qmm.select_tile_k(160) == 32

    # Aligned M=16, 32, 48 each run in 1 M-tile with ALIGNED_M=True and zero idle SGs.
    for rows, exp_bm, exp_threads in ((16, 16, 64), (32, 32, 128), (48, 48, 192)):
        grid, tg, tpl = qmm._launch_spec(rows, 2304, 2304, mx.bfloat16, 4, 64)
        tmap = dict(tpl)
        assert tmap["BM"] == exp_bm
        assert tmap["BK"] == 64
        assert tmap["ALIGNED_M"] is True
        assert tg == (exp_threads, 1, 1)
        assert grid == ((2304 // 64) * exp_threads, 1, 1)

    # Short 4B prefill shares each 32-column weight tile across the active row groups.
    for rows, bits in ((16, 5), (32, 5), (32, 6)):
        grid, tg, tpl = qmm._launch_spec(rows, 9216, 2560, mx.bfloat16, bits, 64, paired=True)
        assert (dict(tpl)["BM"], dict(tpl)["BK"]) == (rows, 32)
        assert tg == (rows // 16 * 32, 1, 1)
        assert grid == (9216 // 32 * tg[0], 1, 1)

    # Unaligned M=13, 24, 40 run in 1 M-tile with ALIGNED_M=False.
    for rows, exp_bm, exp_threads in ((13, 16, 64), (24, 32, 128), (40, 48, 192)):
        grid, tg, tpl = qmm._launch_spec(rows, 6592, 2304, mx.float16, 8, 64)
        tmap = dict(tpl)
        assert tmap["BM"] == exp_bm
        assert tmap["ALIGNED_M"] is False
        assert tg == (exp_threads, 1, 1)
        assert grid == ((6592 // 64) * exp_threads, 1, 1)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_applies_accepts_all_supported_formats_and_rejects_out_of_band(
    monkeypatch, dtype, bits, group_size
):
    monkeypatch.delenv(qmm.ENV, raising=False)
    monkeypatch.setattr(qmm, "available", lambda: True)

    n, k = 128, 128
    codes = _Spec((n, (k * bits) // 32), mx.uint32)
    scales = _Spec((n, k // group_size), dtype)
    biases = _Spec((n, k // group_size), dtype)

    # Boundary M values in [9, 48] (both 2D and 3D).
    for shape in ((9, k), (16, k), (24, k), (32, k), (48, k), (1, 16, k), (4, 8, k)):
        assert qmm.applies(
            _Spec(shape, dtype), codes, scales, biases, bits=bits, group_size=group_size
        )

    # Out-of-band M values: M <= 8 and M >= 49 decline cleanly.
    for bad_m in (1, 4, 8, 49, 64, 512):
        assert not qmm.applies(
            _Spec((bad_m, k), dtype), codes, scales, biases, bits=bits, group_size=group_size
        )

    # Odd multiple of 32 for K when group_size == 32 (BK=32 path).
    if group_size == 32:
        k_odd = 96
        assert qmm.applies(
            _Spec((16, k_odd), dtype),
            _Spec((n, (k_odd * bits) // 32), mx.uint32),
            _Spec((n, k_odd // 32), dtype),
            _Spec((n, k_odd // 32), dtype),
            bits=bits,
            group_size=32,
        )

    # Unsupported geometry/dtype/mode fail closed.
    x16 = _Spec((16, k), dtype)
    assert not qmm.applies(x16, codes, scales, biases, bits=bits, group_size=group_size, mode="mxfp4")
    assert not qmm.applies(x16, codes, scales, None, bits=bits, group_size=group_size)
    assert not qmm.applies(_Spec((16, k), mx.float32), codes, scales, biases, bits=bits, group_size=group_size)
    assert not qmm.applies(x16, _Spec((96, (k * bits) // 32), mx.uint32), _Spec((96, k // group_size), dtype), _Spec((96, k // group_size), dtype), bits=bits, group_size=group_size)
    assert not qmm.applies(_Spec((k,), dtype), codes, scales, biases, bits=bits, group_size=group_size)


def test_rollback_switch_and_m1_to_m4_rehearsal_disable_kernel(monkeypatch):
    monkeypatch.setattr(qmm, "_on_metal_gpu", lambda: True)
    monkeypatch.setattr(qmm, "_nax_header", lambda: "// stub\n")
    monkeypatch.setattr(nax_detect, "nax_hardware_available", lambda: True)
    monkeypatch.delenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", raising=False)
    monkeypatch.delenv(qmm.ENV, raising=False)
    assert qmm.available() is True

    for off in ("0", "false", "no", "off", " OFF "):
        monkeypatch.setenv(qmm.ENV, off)
        assert qmm.enabled() is False
        assert qmm.available() is False

    monkeypatch.delenv(qmm.ENV, raising=False)
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    assert qmm.available() is False


def test_affine_weight_product_wiring_and_fallback_on_cpu(monkeypatch):
    monkeypatch.setattr(qmm, "_on_metal_gpu", lambda: False)
    with mx.stream(mx.cpu):
        mx.random.seed(17)
        w = (mx.random.normal((128, 128)) * 0.05).astype(mx.bfloat16)
        codes, scales, biases = mx.quantize(w, group_size=64, bits=4)
        mx.eval(codes, scales, biases)
        weight = AffineWeight(codes, scales, biases, bits=4, group_size=64)

        # On CPU (or M1-M4), AffineWeight.product falls back seamlessly to mx.quantized_matmul.
        x16 = (mx.random.normal((1, 16, 128)) * 0.5).astype(mx.bfloat16)
        out_cpu = weight.product(x16)
        ref_cpu = mx.quantized_matmul(x16, codes, scales, biases, bits=4, group_size=64)
        mx.eval(out_cpu, ref_cpu)
        assert np.array_equal(np.array(out_cpu.view(mx.uint16)), np.array(ref_cpu.view(mx.uint16)))

        # Verify AffineWeight.product dispatches skinny_nax_qmm ONLY for 9 <= flat_rows <= 48.
        seen_rows: list[int] = []

        def fake_skinny(x, c, s, b, *, bits, group_size, mode="affine"):
            rows = x.size // int(x.shape[-1])
            seen_rows.append(rows)
            return mx.full((*x.shape[:-1], int(c.shape[0])), 42.0, dtype=x.dtype)

        monkeypatch.setattr(qmm, "skinny_nax_qmm", fake_skinny)

        for m in (1, 8, 49, 64):
            xm = mx.zeros((1, m, 128), dtype=mx.bfloat16)
            y = weight.product(xm)
            mx.eval(y)
            assert y.shape == (1, m, 128)
        assert seen_rows == []

        for shape, exp_rows in (((1, 9, 128), 9), ((1, 16, 128), 16), ((4, 8, 128), 32), ((48, 128), 48)):
            xm = mx.zeros(shape, dtype=mx.bfloat16)
            y = weight.product(xm)
            mx.eval(y)
            assert y.shape == (*shape[:-1], 128)
            assert float(y.reshape(-1)[0].item()) == 42.0
        assert seen_rows == [9, 16, 32, 48]


def test_skinny_nax_qmm_dispatch_contract_and_runtime_error_fallback(monkeypatch):
    monkeypatch.delenv(qmm.ENV, raising=False)
    monkeypatch.setattr(qmm, "available", lambda: True)

    launches = []

    def fake_kernel():
        def run(**kwargs):
            launches.append(kwargs)
            return (_Spec(kwargs["output_shapes"][0], kwargs["output_dtypes"][0]),)

        return run

    monkeypatch.setattr(qmm, "_kernel", fake_kernel)

    x = _Spec((2, 8, 2304), mx.bfloat16)
    codes = _Spec((6592, 2304 * 4 // 32), mx.uint32)
    scales = _Spec((6592, 2304 // 64), mx.bfloat16)
    biases = _Spec((6592, 2304 // 64), mx.bfloat16)

    out = qmm.skinny_nax_qmm(x, codes, scales, biases, bits=4, group_size=64)
    assert out is not None and out.shape == (2, 8, 6592) and out.dtype == mx.bfloat16
    assert qmm.stats()["calls"] == 1
    assert launches[-1]["grid"] == ((6592 // 64) * 64, 1, 1)
    assert launches[-1]["threadgroup"] == (64, 1, 1)
    assert dict(launches[-1]["template"]) == {
        "T": mx.bfloat16,
        "BITS": 4,
        "GS": 64,
        "BM": 16,
        "BK": 64,
        "ALIGNED_M": True,
    }

    # A runtime Metal compile/launch error disables the kernel cleanly and returns None.
    def broken_kernel():
        def run(**_kwargs):
            raise RuntimeError("simulated Metal pipeline failure")

        return run

    monkeypatch.setattr(qmm, "_kernel", broken_kernel)
    assert qmm.skinny_nax_qmm(x, codes, scales, biases, bits=4, group_size=64) is None
    assert qmm.stats()["launch_errors"] == 1
    assert qmm._BROKEN_REASON is not None


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_cpu_bit_unpacking_matches_mlx_dequantize_exactly(dtype, bits, group_size):
    """Pin the exact 4/6/8-bit affine unpacking formulas used in _SOURCE on CPU."""
    with mx.stream(mx.cpu):
        mx.random.seed(100 + bits * 10 + group_size)
        n, k = 64, 128
        dense = (mx.random.normal((n, k)) * 0.25).astype(dtype)
        codes, scales, biases = mx.quantize(dense, group_size=group_size, bits=bits)
        ref = mx.dequantize(codes, scales, biases, group_size=group_size, bits=bits)
        mx.eval(codes, scales, biases, ref)

        raw_bytes = np.array(codes).view(np.uint8)  # [N, K * bits / 8]
        q_unpacked = np.empty((n, k), dtype=np.float32)

        for r in range(n):
            row_b = raw_bytes[r]
            for c in range(0, k, 8):
                off = (c * bits) // 8
                if bits == 4:
                    word = int.from_bytes(row_b[off : off + 4].tobytes(), "little")
                    qs = [(word >> (4 * i)) & 0xF for i in range(8)]
                elif bits == 6:
                    b0, b1, b2, b3, b4, b5 = (int(v) for v in row_b[off : off + 6])
                    qs = [
                        b0 & 0x3F,
                        ((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2),
                        ((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4),
                        (b2 >> 2) & 0x3F,
                        b3 & 0x3F,
                        ((b3 >> 6) & 0x03) | ((b4 & 0x0F) << 2),
                        ((b4 >> 4) & 0x0F) | ((b5 & 0x03) << 4),
                        (b5 >> 2) & 0x3F,
                    ]
                else:
                    qs = [int(v) for v in row_b[off : off + 8]]
                q_unpacked[r, c : c + 8] = qs

        # MLX CPU dequantize computes scales * q + biases in activation dtype; exact
        # bit equality here proves every 4/6/8-bit code extraction is exact.
        q_mx = mx.array(q_unpacked).astype(dtype)
        got = mx.repeat(scales, group_size, axis=1) * q_mx + mx.repeat(biases, group_size, axis=1)
        mx.eval(got)
        assert np.array_equal(np.array(got.view(mx.uint16)), np.array(ref.view(mx.uint16)))


def test_render_offline_metal_source_smoke():
    if qmm._nax_header() is None:
        pytest.skip("installed MLX tensor_tiles headers unavailable")
    src = qmm.render_offline_metal_source(
        dtype_name="bfloat16_t", bits=4, group_size=64, bm=16, bk=64, aligned_m=True
    )
    assert "mtplx_skinny_nax_qmm<bfloat16_t, 4, 64, 16, 64, true>" in src
    assert "NAXTile<float, TM, TN>" in src
    with pytest.raises(ValueError):
        qmm.render_offline_metal_source(dtype_name="float", bits=4, group_size=64, bm=16)


def test_q8_uses_4byte_aligned_uint32_loads_not_uint2():
    """Q8 codes can be 4-byte-aligned uint32 views; _SOURCE must use two uint32 loads, not uint2."""
    assert "const device uint2*" not in qmm._SOURCE
    assert "reinterpret_cast<const device uint2*>" not in qmm._SOURCE
    assert "const uint32_t w0 = src32[0];" in qmm._SOURCE
    assert "const uint32_t w1 = src32[1];" in qmm._SOURCE


def test_offline_metal_compile_all_supported_templates():
    """Verify every supported (dtype, bits, group_size, BM, BK, ALIGNED_M) compiles
    cleanly offline with ``xcrun -sdk macosx metal`` (zero GPU execution)."""
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun not available")
    if qmm._nax_header() is None:
        pytest.skip("installed MLX tensor_tiles headers unavailable")

    include_root = pathlib.Path(mx.__file__).resolve().parent / "include"
    header = qmm._nax_header()
    assert header is not None

    with tempfile.TemporaryDirectory() as td:
        for dtype_name in ("bfloat16_t", "half"):
            lines = [
                "#include <metal_stdlib>",
                '#include "mlx/backend/metal/kernels/utils.h"',
                header,
                "template <typename T, int BITS, int GS, int BM, int BK, bool ALIGNED_M>",
                "[[kernel]] void mtplx_skinny_nax_qmm(",
                "    const device T* x [[buffer(0)]],",
                "    const device uint32_t* w [[buffer(1)]],",
                "    const device T* scales [[buffer(2)]],",
                "    const device T* biases [[buffer(3)]],",
                "    device T* y [[buffer(4)]],",
                "    const constant int* x_shape [[buffer(5)]],",
                "    const constant int* w_shape [[buffer(6)]],",
                "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],",
                "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],",
                "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {",
                qmm._SOURCE,
                "}",
            ]
            for bits in qmm.SUPPORTED_BITS:
                for gs in qmm.SUPPORTED_GROUPS:
                    for bm in (16, 32, 48):
                        for bk in ((64, 32) if gs == 32 else (64,)):
                            for aligned in (True, False):
                                al = "true" if aligned else "false"
                                lines.append(
                                    f'template [[host_name("skinny_{dtype_name}_b{bits}_g{gs}_bm{bm}_bk{bk}_a{int(aligned)}")]] '
                                    f"[[kernel]] void mtplx_skinny_nax_qmm<{dtype_name}, {bits}, {gs}, {bm}, {bk}, {al}>("
                                    f"const device {dtype_name}* x [[buffer(0)]], const device uint32_t* w [[buffer(1)]], "
                                    f"const device {dtype_name}* scales [[buffer(2)]], const device {dtype_name}* biases [[buffer(3)]], "
                                    f"device {dtype_name}* y [[buffer(4)]], const constant int* x_shape [[buffer(5)]], "
                                    f"const constant int* w_shape [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]], "
                                    f"uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);"
                                )
            src_path = pathlib.Path(td) / f"skinny_{dtype_name}.metal"
            air_path = pathlib.Path(td) / f"skinny_{dtype_name}.air"
            src_path.write_text("\n".join(lines) + "\n")
            proc = subprocess.run(
                [
                    "xcrun", "-sdk", "macosx", "metal",
                    "-std=metal4.0",
                    "-I", str(include_root),
                    "-c", str(src_path),
                    "-o", str(air_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"Metal compile failed for {dtype_name}:\n{proc.stderr}"
            assert air_path.is_file() and air_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# Serialized GPU parity tests (run by Coordinator on M5 GPU; skipped on CPU)
# ---------------------------------------------------------------------------


@needs_nax_gpu
@pytest.mark.parametrize("bits,rows", [(5, 16), (5, 32), (6, 32)])
def test_paired_gate_and_up_preserve_both_projection_outputs(bits, rows):
    from mlx import nn

    mx.random.seed(193 + bits + rows)
    x = mx.random.normal((1, rows, 2560)).astype(mx.bfloat16)
    gate, up = (nn.QuantizedLinear(2560, 9216, bias=False, group_size=64, bits=bits) for _ in range(2))
    for layer in (gate, up):
        layer.set_dtype(mx.bfloat16)
    for expected, actual in zip((gate(x), up(x)), qmm._gate_up(x, gate, up), strict=True):
        assert mx.array_equal(expected.view(mx.uint16), actual.view(mx.uint16)).item()


@needs_nax_gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("bits,group_size", [(4, 32), (4, 64), (4, 128), (6, 64), (8, 32), (8, 64), (8, 128)])
@pytest.mark.parametrize("rows", [9, 13, 16, 17, 24, 25, 32, 33, 40, 48])
def test_gpu_parity_across_rows_bits_groups_and_dtypes(monkeypatch, dtype, bits, group_size, rows):
    monkeypatch.delenv(qmm.ENV, raising=False)
    monkeypatch.delenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", raising=False)
    n, k = 128, 256
    mx.random.seed(rows * 17 + bits * 3 + group_size)
    x = (mx.random.normal((rows, k)) * 0.5).astype(dtype)
    w = (mx.random.normal((n, k)) * 0.05).astype(dtype)
    codes, scales, biases = mx.quantize(w, group_size=group_size, bits=bits)
    mx.eval(x, codes, scales, biases)

    got = qmm.skinny_nax_qmm(x, codes, scales, biases, bits=bits, group_size=group_size)
    assert got is not None and qmm.stats()["calls"] == 1
    ref = mx.quantized_matmul(x, codes, scales, biases, transpose=True, bits=bits, group_size=group_size)
    mx.eval(got, ref)

    assert got.shape == ref.shape == (rows, n) and got.dtype == dtype
    diff = mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))
    scale = mx.maximum(mx.abs(ref.astype(mx.float32)), 1.0)
    max_rel = float(mx.max(diff / scale).item())
    # Tight 16-bit rounding tolerance (bfloat16 1-2 ULP ~1.5e-2, float16 ~2e-3).
    tol = 2e-2 if dtype == mx.bfloat16 else 4e-3
    assert max_rel <= tol, (dtype, bits, group_size, rows, max_rel)


@needs_nax_gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_gpu_parity_odd_k32_and_inkling_shapes_via_affine_weight(monkeypatch, dtype):
    monkeypatch.delenv(qmm.ENV, raising=False)
    monkeypatch.delenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", raising=False)

    shapes = [
        # Odd multiple of 32 for K (BK=32 path) with 3D batched input.
        ((2, 8, 96), 128, 4, 32),
        # Real Inkling 2 Mini projection geometries at 16-row and 32-row verify widths.
        ((1, 16, 2304), 2304, 4, 64),
        ((1, 16, 2304), 6592, 8, 64),
        ((4, 8, 2304), 8640, 4, 64),
    ]
    for x_shape, n, bits, group_size in shapes:
        k = x_shape[-1]
        mx.random.seed(n + k + bits)
        x = (mx.random.normal(x_shape) * 0.5).astype(dtype)
        w = (mx.random.normal((n, k)) * 0.03).astype(dtype)
        codes, scales, biases = mx.quantize(w, group_size=group_size, bits=bits)
        mx.eval(x, codes, scales, biases)
        aw = AffineWeight(codes, scales, biases, bits=bits, group_size=group_size)

        before = qmm.stats()["calls"]
        got = aw.product(x)
        assert qmm.stats()["calls"] == before + 1

        monkeypatch.setenv(qmm.ENV, "0")
        ref = aw.product(x)
        monkeypatch.delenv(qmm.ENV, raising=False)
        mx.eval(got, ref)

        assert got.shape == ref.shape == (*x_shape[:-1], n)
        diff = mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))
        scale = mx.maximum(mx.abs(ref.astype(mx.float32)), 1.0)
        tol = 2e-2 if dtype == mx.bfloat16 else 4e-3
        assert float(mx.max(diff / scale).item()) <= tol, (x_shape, n, bits, group_size)
