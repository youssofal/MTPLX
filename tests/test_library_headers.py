"""The one reader of the installed MLX's kernel headers (mtplx/kernels/library_headers.py): the same parts give
the same text, each header once across parts; a package without headers is refused with its reason, counted."""

import subprocess

import pytest

mx = pytest.importorskip("mlx.core")

from mtplx.kernels import library_headers as LH  # noqa: E402
from mtplx.kernels import moe_sorted_gather_nax as nax_gather  # noqa: E402
from mtplx.kernels import prefill_moe_tiles as pmt  # noqa: E402


def test_the_same_parts_give_the_same_text_with_each_header_once():
    one, why = LH.text("tensor_tiles", "tensor_gemm")
    if one is None:  # pragma: no cover - an MLX build without the tensor-unit headers
        pytest.skip(why)
    again, _ = LH.read(("tensor_tiles", "tensor_gemm"), LH._root())
    assert again == one
    # the GEMM loop's header includes the tile header: asking for both carries the tiles once
    assert one.count("struct BaseNAXFrag") == 1
    alone, _ = LH.text("tensor_gemm")
    assert alone.count("struct BaseNAXFrag") == 1 and "gemm_loop(" in alone
    # what every custom kernel already starts with (utils.h and its includes) is left out
    assert "inline uint16_t bfloat16_to_uint16(" not in one


def test_a_package_without_headers_is_refused_and_counted(monkeypatch, tmp_path):
    monkeypatch.setattr(LH, "_root", lambda: tmp_path)
    LH.text.cache_clear()
    before = LH.refusals().get("missing:utils.h", 0)
    try:
        body, why = LH.text("tensor_gemm")
    finally:
        LH.text.cache_clear()
    assert body is None and why == "missing:utils.h"
    assert LH.refusals()["missing:utils.h"] == before + 1
    assert LH.read(("no_such_part",), tmp_path) == (None, "unknown_part:no_such_part")


def test_every_part_reads_on_the_installed_library_and_all_parts_join_once():
    for part in LH.PARTS:
        body, why = LH.text(part)
        if body is None and why.startswith("missing:"):  # pragma: no cover - an MLX build without these headers
            pytest.skip(why)
        assert why is None, why
    joined, why = LH.text(*LH.PARTS)
    assert why is None and joined.count("struct BaseNAXFrag") == 1 and joined.count("struct GEMVKernel") == 1


def test_the_gpu_generation_is_a_number():
    assert isinstance(LH.generation(), int) and LH.generation() >= 0


def _run_metal_offline(
    source: str, *, std: str, absent_remove_addrspace: bool = False
) -> subprocess.CompletedProcess[bytes]:
    cmd = ["xcrun", "-sdk", "macosx", "metal", f"-std={std}"]
    if absent_remove_addrspace:
        cmd += [
            "-fno-modules",
            "-Dremove_addrspace=__mtplx_test_absent_remove_addrspace",
            "-Dremove_addrspace_t=__mtplx_test_absent_remove_addrspace_t",
        ]
        source = "#include <metal_stdlib>\n#undef remove_addrspace_t\n#undef remove_addrspace\n" + source
    cmd += ["-x", "metal", "-c", "-", "-o", "/dev/null"]
    return subprocess.run(cmd, input=source.encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)


def _compile_metal_offline(source: str, *, std: str, absent_remove_addrspace: bool = False, label: str = "") -> None:
    proc = _run_metal_offline(source, std=std, absent_remove_addrspace=absent_remove_addrspace)
    assert proc.returncode == 0, (
        f"xcrun metal ({std}, absent={absent_remove_addrspace}) failed for {label}:\n"
        f"{proc.stderr.decode('utf-8', errors='replace')}"
    )


def _metal_sdk_capabilities() -> tuple[bool, bool]:
    """Return ``(supports_metal32, sdk_has_alias_in_metal31)`` for the host Metal toolchain."""
    assert _run_metal_offline("kernel void k() {}", std="metal3.1").returncode == 0, "Metal 3.1 toolchain unavailable"
    supports_metal32 = _run_metal_offline("kernel void k() {}", std="metal3.2").returncode == 0
    sdk_has_alias_in_31 = (
        _run_metal_offline(
            '#include <metal_stdlib>\n'
            'static_assert(metal::is_same_v<metal::remove_addrspace_t<device int>, int>, "");\n',
            std="metal3.1",
        ).returncode
        == 0
    )
    return supports_metal32, sdk_has_alias_in_31


def test_metal_31_remove_addrspace_compat_injected_once_in_both_inliners():
    simd_body, why = LH.text("simd_tiles")
    assert why is None and simd_body is not None
    joined_body, why = LH.text(*LH.PARTS)
    assert why is None and joined_body is not None

    for body in (simd_body, joined_body, nax_gather._mlx_headers(), pmt._simd_headers()):
        assert body is not None
        assert body.count("__METAL_VERSION__ < 320") == 1
        assert body.count("#undef MTPLX_METAL_REMOVE_ADDRSPACE_T") == 1
        pre_idx = body.find("__METAL_VERSION__ < 320")
        use_idx = body.find("MTPLX_METAL_REMOVE_ADDRSPACE_T<")
        post_idx = body.find("#undef MTPLX_METAL_REMOVE_ADDRSPACE_T")
        assert 0 <= pre_idx < use_idx < post_idx
        assert "namespace metal {\ntemplate <typename T> struct remove_addrspace" not in body

    for part in ("matvec", "elementwise"):
        body, why = LH.text(part)
        assert why is None and body is not None
        assert "__METAL_VERSION__ < 320" not in body


def test_metal_31_compat_synthetic_edge_cases(tmp_path):
    steel_dir = tmp_path / "steel/utils"
    steel_dir.mkdir(parents=True)

    # Header without metal::remove_addrspace_t gets zero compat code.
    plain_ic = steel_dir / "integral_constant.h"
    plain_ic.write_text("#pragma once\nnamespace mlx { struct noop {}; }\n")
    out_plain: list[str] = []
    LH._walk(tmp_path, "steel/utils/integral_constant.h", set(), out_plain)
    assert "__METAL_VERSION__ < 320" not in "\n".join(out_plain)

    # Header with no #include lines rewrites unqualified/global-qualified metal::remove_addrspace_t
    # without touching nested foo::metal::remove_addrspace_t, and deduplicates across repeated includes.
    plain_ic.write_text(
        "using a = metal::remove_addrspace_t<int>;\n"
        "using b = ::metal::remove_addrspace_t<device int>;\n"
        "using c = foo::metal::remove_addrspace_t<int>;\n"
    )
    (tmp_path / "a.h").write_text('#include "steel/utils/integral_constant.h"\n')
    (tmp_path / "b.h").write_text('#include "a.h"\n#include "steel/utils/integral_constant.h"\n')
    (tmp_path / "foo_integral_constant.h").write_text("using x = metal::remove_addrspace_t<int>;\n")

    for walker in (LH._walk, nax_gather._inline):
        out: list[str] = []
        walker(tmp_path, "b.h", set(), out)
        joined = "\n".join(out)
        assert joined.count("__METAL_VERSION__ < 320") == 1
        assert "using a = MTPLX_METAL_REMOVE_ADDRSPACE_T<int>;" in joined
        assert "using b = MTPLX_METAL_REMOVE_ADDRSPACE_T<device int>;" in joined
        assert "using c = foo::metal::remove_addrspace_t<int>;" in joined
        assert joined.rstrip().endswith("#undef MTPLX_METAL_REMOVE_ADDRSPACE_T")

        other: list[str] = []
        walker(tmp_path, "foo_integral_constant.h", set(), other)
        assert "__METAL_VERSION__ < 320" not in "\n".join(other)


def test_metal_31_and_32_offline_compile_both_inliners_and_absent_sdk():
    supports_metal32, sdk_has_alias_in_31 = _metal_sdk_capabilities()
    modes: list[tuple[str, bool]] = [("metal3.1", False)]
    if sdk_has_alias_in_31:
        modes.append(("metal3.1", True))
    if supports_metal32:
        modes.append(("metal3.2", False))

    preamble = pmt._mlx_preamble_text()
    simd_body, why = LH.text("simd_tiles")
    assert why is None and simd_body is not None

    lh_probe_tail = """
#ifdef MTPLX_METAL_REMOVE_ADDRSPACE_T
#error "MTPLX_METAL_REMOVE_ADDRSPACE_T leaked"
#endif
#if __METAL_VERSION__ >= 320
#ifdef MTPLX_METAL31_REMOVE_ADDRSPACE_POLYFILL
#error "compat polyfill must compile out under Metal >= 3.2"
#endif
struct mtplx_metal31_compat {};
#else
static_assert(metal::is_same_v<mtplx_metal31_compat::remove_addrspace_t<int>, int>, "int");
static_assert(metal::is_same_v<mtplx_metal31_compat::remove_addrspace_t<device int>, int>, "device");
static_assert(metal::is_same_v<mtplx_metal31_compat::remove_addrspace_t<const int>, const int>, "const");
static_assert(metal::is_same_v<mtplx_metal31_compat::remove_addrspace_t<const device int>, const int>, "const device");
static_assert(metal::is_same_v<mtplx_metal31_compat::remove_addrspace_t<const constant int>, int>, "const constant");
static_assert(metal::is_same_v<mtplx_metal31_compat::remove_addrspace_t<volatile threadgroup int>, volatile int>, "volatile tg");
static_assert(metal::is_same_v<mtplx_metal31_compat::remove_addrspace_t<const device int*>, const device int*>, "ptr");
#endif
kernel void mtplx_test_integral_const_ops() {
  constexpr auto s = mlx::steel::Int<3>{} + mlx::steel::Int<4>{};
  constexpr auto p = mlx::steel::Int<6>{} * mlx::steel::Int<7>{};
  constexpr auto lt = mlx::steel::Int<3>{} < mlx::steel::Int<4>{};
  static_assert(s.value == 7, "add");
  static_assert(p.value == 42, "mul");
  static_assert(lt.value == true, "lt");
}
"""
    lh_src = f"{preamble}\n{simd_body}\n{lh_probe_tail}"
    repeated_src = (
        f"{preamble}\n{simd_body}\n"
        f"{LH._METAL_31_REMOVE_ADDRSPACE_PRE}\n{LH._METAL_31_REMOVE_ADDRSPACE_POST}\n"
        f"{lh_probe_tail}"
    )

    for std, absent in modes:
        _compile_metal_offline(lh_src, std=std, absent_remove_addrspace=absent, label="library_headers:simd_tiles")
        _compile_metal_offline(repeated_src, std=std, absent_remove_addrspace=absent, label="repeated_compat")

    # On newer SDKs that define metal::remove_addrspace_t even under -std=metal3.1, also verify
    # zero ambiguity and exact parity with the real SDK alias.
    if sdk_has_alias_in_31:
        sdk_parity_tail = """
using namespace metal;
static_assert(is_same_v<remove_addrspace_t<device int>, int>, "unqualified metal lookup");
static_assert(is_same_v<mtplx_metal31_compat::remove_addrspace_t<const device int>, metal::remove_addrspace_t<const device int>>, "const device");
static_assert(is_same_v<mtplx_metal31_compat::remove_addrspace_t<const constant int>, metal::remove_addrspace_t<const constant int>>, "const constant");
static_assert(is_same_v<mtplx_metal31_compat::remove_addrspace_t<volatile threadgroup int>, metal::remove_addrspace_t<volatile threadgroup int>>, "volatile tg");
static_assert(is_same_v<mtplx_metal31_compat::remove_addrspace_t<const device int*>, metal::remove_addrspace_t<const device int*>>, "ptr");
"""
        _compile_metal_offline(
            f"{repeated_src}\n{sdk_parity_tail}",
            std="metal3.1",
            absent_remove_addrspace=False,
            label="sdk_alias_parity",
        )

    # Validate moe_sorted_gather_nax._inline across all 6 FP16 lut4_lm SIMD configs (#770).
    for rg in (2, 3):
        for paired, out_h32 in ((True, False), (True, True), (False, False)):
            kd, nd = (256, 1024) if paired else (512, 256)
            simd_unit = pmt.prefill_moe_tiles_simd_standalone_metal(
                dtype=mx.float16,
                scale_dtype=mx.float16,
                group_size=32,
                bits=4,
                kd=kd,
                nd=nd,
                ed=32,
                mapped=True,
                paired=paired,
                lut4=True,
                rg=rg,
                wn=2,
                out_h32=out_h32,
            )
            for std, absent in modes:
                _compile_metal_offline(
                    simd_unit,
                    std=std,
                    absent_remove_addrspace=absent,
                    label=f"prefill_simd_fp16_lut4_p{int(paired)}_h{int(out_h32)}_rg{rg}",
                )
