"""CPU-only unit, numerical-simulation, and offline Metal 3.1 compiler tests for W7-4
Inkling verify & MoE speedups:

1. ``fast/experts.py`` NVFP4 TG LUT auto-gating by Apple GPU generation (ON for M1/M2
   ``g13``/``g14``, OFF for M3+ ``g15+`` & unknown/CPU, explicit env override) + offline
   Metal 3.1 compilation for both ``LUT=0`` and ``LUT=1``.
2. ``dflash2/fast_verify.py`` ``_TREE_ATTN_OUTPUT_SOURCE`` compile-time ``UNIT_STRIDE``
   specialization + vectorized 8-byte ``vec<T, 4>`` / ``tree_load_x4`` loads + offline
   Metal 3.1 compilation across BF16/FP16/FP32, ``W=4,8,12,16,32``, ``UNIT_STRIDE=True/False``.
3. ``dflash2/fast_verify.py`` ``_TREE_PROJECT_SOURCE`` register-lean ``vec<T16, 4> wt[4]``,
   8-byte TG loads ``tree_load_x4_tg``, and compact ``bn8`` accumulator + offline Metal 3.1
   compilation across BF16/FP16, dense/affine, sliding/global, ``W=4..32``.
4. ``dflash2/fast_verify.py`` Class C tiled matrix-unit long-context global tree attention
   (``mtplx_inkling_tree_rel_attend_partials_c`` + ``mtplx_inkling_tree_rel_attend_merge_c``):
   offline Metal 3.1 compilation (BF16/FP16, ``QB=1,2,3``, ``HAS_GATE=True/False``),
   ReplaySite grid invariance across ``ctx_len`` (0..176K), uninitialized-chunk NaN-poison
   safety, and exact FP64 parity on branching trees with ``depths`` & ``anc_masks``.

Strictly ZERO GPU execution (``MLX_DEFAULT_DEVICE=cpu`` + offline ``xcrun -sdk macosx metal``).
"""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.models.inkling import launch_limits
from mtplx.models.inkling.dflash2 import fast_verify as fv
from mtplx.models.inkling.dflash2.tree import DraftTree
from mtplx.models.inkling.fast import experts as fast_experts
from mtplx.models.inkling.fast import prompt_flash


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _make_tree(tokens: list[int], parents: list[int]) -> DraftTree:
    w = len(tokens)
    depths = [0] * w
    masks = [0] * w
    children: list[list[int]] = [[] for _ in range(w)]
    for i in range(w):
        p = parents[i]
        if i == 0:
            depths[i] = 0
            masks[i] = 1
        else:
            depths[i] = depths[p] + 1
            masks[i] = masks[p] | (1 << i)
            children[p].append(i)
    return DraftTree(
        tokens=np.array(tokens, dtype=np.int32),
        parents=np.array(parents, dtype=np.int32),
        depths=np.array(depths, dtype=np.int32),
        ancestor_masks=np.array(masks, dtype=np.uint32),
        children_of=children,
        node_q_cond=np.full(w, 0.5, dtype=np.float32),
        node_cal_prob=np.full(w, 0.5, dtype=np.float32),
        node_is_copy=np.zeros(w, dtype=bool),
    )


def _compile_metal31(code: str, tag: str, td: Path) -> None:
    src_path = td / f"{tag}.metal"
    air_path = td / f"{tag}.air"
    src_path.write_text(code)
    res = subprocess.run(
        [
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            "-std=metal3.1",
            "-Wall",
            "-Werror",
            "-c",
            str(src_path),
            "-o",
            str(air_path),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Metal 3.1 compile failed for {tag}:\n{res.stderr}"
    assert air_path.exists() and air_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# 1. experts.py: NVFP4 TG LUT Auto-Gating Across M1..M5 + Env Overrides + Metal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arch,expected",
    [
        ("applegpu_g13g", True),   # M1
        ("applegpu_g13s", True),   # M1 Pro
        ("applegpu_g13c", True),   # M1 Max
        ("applegpu_g13d", True),   # M1 Ultra
        ("applegpu_g14g", True),   # M2
        ("applegpu_g14s", True),   # M2 Pro
        ("applegpu_g14c", True),   # M2 Max
        ("applegpu_g14d", True),   # M2 Ultra
        ("applegpu_g15g", False),  # M3
        ("applegpu_g15s", False),  # M3 Pro/Max
        ("applegpu_g16g", False),  # M4
        ("applegpu_g16s", False),  # M4 Max
        ("applegpu_g17g", False),  # M5
        ("applegpu_g17s", False),  # M5 Max
        ("applegpu_g17d", False),  # M5 Ultra
        (None, False),             # CPU / no Metal GPU
        ("", False),               # Unknown empty
        ("unknown_gpu", False),    # Unrecognized architecture
    ],
)
def test_nvfp4_lut_auto_gating_by_gpu_generation(monkeypatch, arch: str | None, expected: bool):
    """_nvfp4_lut_enabled() defaults ON on M1/M2 (g13/g14), OFF on M3+ (g15+) & unknown/CPU."""
    monkeypatch.delenv("MTPLX_INKLING_EXPERT_NVFP4_LUT", raising=False)
    calls = {"n": 0}
    orig_gen = prompt_flash.gpu_generation

    def _fake_gen(architecture=None):
        calls["n"] += 1
        return orig_gen(arch)

    monkeypatch.setattr(prompt_flash, "gpu_generation", _fake_gen)
    fast_experts._nvfp4_lut_enabled.cache_clear()
    try:
        assert fast_experts._nvfp4_lut_enabled() is expected
        # Cached once: repeated calls do not re-query gpu_generation().
        assert fast_experts._nvfp4_lut_enabled() is expected
        assert calls["n"] == 1
    finally:
        fast_experts._nvfp4_lut_enabled.cache_clear()


def test_nvfp4_lut_env_overrides_all_generations(monkeypatch):
    """Explicit MTPLX_INKLING_EXPERT_NVFP4_LUT=1/0 overrides GPU auto-detection."""
    fast_experts._nvfp4_lut_enabled.cache_clear()
    try:
        # Force M5 (g17s -> default False) and verify =1/on/true/yes overrides to True.
        monkeypatch.setattr(prompt_flash, "gpu_generation", lambda: 17)
        fast_experts._nvfp4_lut_enabled.cache_clear()
        monkeypatch.delenv("MTPLX_INKLING_EXPERT_NVFP4_LUT", raising=False)
        assert fast_experts._nvfp4_lut_enabled() is False
        for truthy in ("1", "on", "true", "yes", " 1 "):
            monkeypatch.setenv("MTPLX_INKLING_EXPERT_NVFP4_LUT", truthy)
            assert fast_experts._nvfp4_lut_enabled() is True
        # Empty env falls back to auto-detection.
        monkeypatch.setenv("MTPLX_INKLING_EXPERT_NVFP4_LUT", "   ")
        assert fast_experts._nvfp4_lut_enabled() is False

        # Force M1 (g13g -> default True) and verify =0/off/false/no overrides to False.
        monkeypatch.setattr(prompt_flash, "gpu_generation", lambda: 13)
        fast_experts._nvfp4_lut_enabled.cache_clear()
        monkeypatch.delenv("MTPLX_INKLING_EXPERT_NVFP4_LUT", raising=False)
        assert fast_experts._nvfp4_lut_enabled() is True
        for falsy in ("0", "off", "false", "no", " 0 "):
            monkeypatch.setenv("MTPLX_INKLING_EXPERT_NVFP4_LUT", falsy)
            assert fast_experts._nvfp4_lut_enabled() is False
    finally:
        fast_experts._nvfp4_lut_enabled.cache_clear()


def test_experts_panel_kernels_compile_offline_metal31_lut_on_and_off():
    """Compile experts.PANEL and PANEL_WIDE offline under Metal 3.1 -Wall -Werror for LUT=0 and LUT=1."""
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun not available")

    preamble = "#include <metal_stdlib>\nusing namespace metal;\nusing bfloat16_t = bfloat;\n"
    sig = """kernel void k_main(
        const device uint* plan [[buffer(0)]],
        const device XIN_T* xin [[buffer(1)]],
        const device uint* codes [[buffer(2)]],
        const device uchar* scales [[buffer(3)]],
        device float* raw [[buffer(4)]],
        uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
        uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
        uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
        (void)THREADS;"""

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for product in ("gu", "dn"):
            for wide in (False, True):
                for xh in (False, True):
                    for lut in (0, 1):
                        g = fast_experts.PANEL_GEOMETRY[(product, True)]
                        pairs_at = fast_experts.WIDE_PAIRS_AT if wide else 10
                        defines = {
                            "FP4": 1,
                            "NV": g["NV"],
                            "WPL": g["WPL"],
                            "NBLK": g["NBLK"],
                            "HALF_LAST": int(product == "dn"),
                            "CW": g["CW"],
                            "SW": g["SW"],
                            "SPL": g["SPL"],
                            "K": g["K"],
                            "POW": g["POW"],
                            "XSEL": 2 if product == "gu" else pairs_at,
                            "PLAN_STRIDE": fast_experts.PLAN_STRIDE_WIDE if wide else fast_experts.PLAN_STRIDE,
                            "FOLD": 1,
                            "SFOLD": g["POW"],
                            "XH": int(xh),
                            "LUT": lut,
                        }
                        if wide:
                            defines["PAIRS_AT"] = pairs_at
                        extra = "".join(f"#define {k} {v}\n" for k, v in defines.items())
                        extra += f"#define XIN_T {'half' if xh else 'float'}\n"
                        tmpl = (
                            "constant constexpr int S = 4; constant constexpr int RPS = 2; "
                            "constant constexpr int R = 2; constant constexpr int MC = 4;"
                        )
                        body = fast_experts.PANEL_WIDE if wide else fast_experts.PANEL
                        hdr = fast_experts._header(extra)
                        code = f"{preamble}\n{tmpl}\n{hdr}\n{sig}\n{body}\n}}\n"
                        tag = f"experts_panel_{product}_{'wide' if wide else 'narrow'}_xh{int(xh)}_lut{lut}"
                        _compile_metal31(code, tag, td_path)


# ---------------------------------------------------------------------------
# 2. tree_attn_output: Compile-Time UNIT_STRIDE + Vectorized vec<T, 4> Loads
# ---------------------------------------------------------------------------


def test_tree_attn_output_unit_stride_template_and_offline_metal31(monkeypatch):
    """Verify UNIT_STRIDE is a compile-time template boolean with vectorized vec<T, 4> loads
    and compiles cleanly under Metal 3.1 -Wall -Werror across BF16/FP16/FP32, W=4..32,
    UNIT_STRIDE=True/False."""
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun not available")

    src = fv._TREE_ATTN_OUTPUT_SOURCE
    assert "constexpr bool unit_stride = UNIT_STRIDE;" in src
    assert "const bool unit_stride =" not in src
    assert "vec<T, 4>" in src
    assert "tree_load_x4(" in src
    assert "hg_strides[2]" in src
    assert "wo_strides[1]" in src

    preamble = "#include <metal_stdlib>\nusing namespace metal;\nusing bfloat16_t = bfloat;\n"
    sig = """kernel void k_main(
        const device T* hg [[buffer(0)]], const device T* wo [[buffer(1)]],
        const device float* cw [[buffer(2)]], const device float* tail [[buffer(3)]],
        const device T* x [[buffer(4)]], const device int* hist_idx [[buffer(5)]],
        device float* partial [[buffer(6)]], device float* rows [[buffer(7)]],
        constant const int* wo_shape [[buffer(8)]], constant const int64_t* wo_strides [[buffer(9)]],
        constant const int64_t* hg_strides [[buffer(10)]], constant const int64_t* cw_strides [[buffer(11)]],
        constant const int64_t* tail_strides [[buffer(12)]], constant const int64_t* x_strides [[buffer(13)]],
        constant const int64_t* hist_idx_strides [[buffer(14)]],
        uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
        uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
        uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {"""

    cases = [
        ("bf16", "bfloat16_t", 4, 4, True, False, True, 0),
        ("bf16", "bfloat16_t", 4, 4, False, False, True, 0),
        ("bf16", "bfloat16_t", 8, 8, True, False, True, 0),
        ("bf16", "bfloat16_t", 8, 8, False, True, True, 1),
        ("bf16", "bfloat16_t", 12, 4, True, False, True, 0),
        ("bf16", "bfloat16_t", 12, 4, False, True, False, 0),
        ("bf16", "bfloat16_t", 16, 8, True, False, True, 1),
        ("bf16", "bfloat16_t", 16, 8, False, False, True, 0),
        ("fp16", "half", 4, 4, True, False, False, 0),
        ("fp16", "half", 8, 8, True, True, True, 1),
        ("fp16", "half", 12, 4, False, False, True, 0),
        ("fp16", "half", 16, 8, True, True, True, 0),
        ("f32", "float", 8, 8, True, False, True, 0),
        ("f32", "float", 16, 8, False, True, True, 0),
    ]
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for dtag, tname, w, rch, us, bnd, tail, form in cases:
            tmpl = (
                f"using T = {tname}; constant constexpr int W = {w}; constant constexpr int RCH = {rch}; "
                f"constant constexpr bool BOUNDARY = {'true' if bnd else 'false'}; "
                f"constant constexpr bool HAS_TAIL = {'true' if tail else 'false'}; "
                f"constant constexpr int FORM = {form}; constant constexpr uint DIVISOR = 0x400f5c29u; "
                f"constant constexpr bool UNIT_STRIDE = {'true' if us else 'false'};"
            )
            code = f"{preamble}\n{tmpl}\n{fv._TREE_LOAD_X4_HEADER}\n{sig}\n{src}\n}}\n"
            _compile_metal31(code, f"attn_out_{dtag}_w{w}_r{rch}_us{int(us)}", td_path)

    # Verify mock dispatch passes UNIT_STRIDE=True by default and UNIT_STRIDE=False when asked.
    calls: list[dict] = []

    def _fake_out(**kw):
        calls.append(kw)
        return [mx.zeros(s, dtype=d) for s, d in zip(kw["output_shapes"], kw["output_dtypes"])]

    monkeypatch.setattr(fv, "_gpu_ready", lambda _um: True)
    monkeypatch.setattr(fv, "_tree_attn_output_kernel", lambda: _fake_out)

    w, in_dim, out_dim = 8, 128, 32
    tree = _make_tree(list(range(w)), [-1] + [0] * (w - 1))
    hg = mx.zeros((1, w, in_dim), dtype=mx.bfloat16)
    wo = mx.zeros((out_dim, in_dim), dtype=mx.bfloat16)
    cw = mx.zeros((4, out_dim), dtype=mx.float32)
    tail = mx.zeros((1, 3, out_dim), dtype=mx.float32)
    x = mx.zeros((1, w, out_dim), dtype=mx.bfloat16)

    fv.tree_attn_output_fast(hg, wo, cw, tail, x, tree, boundary=False, use_metal=True)
    assert dict(calls[-1]["template"])["UNIT_STRIDE"] is True

    fv.tree_attn_output_fast(hg, wo, cw, tail, x, tree, boundary=False, unit_stride=False, use_metal=True)
    assert dict(calls[-1]["template"])["UNIT_STRIDE"] is False


# ---------------------------------------------------------------------------
# 3. tree_project: Register-Lean Vectorized Stage A Metal 3.1 Verification
# ---------------------------------------------------------------------------


def test_tree_project_register_lean_contracts_and_offline_metal31():
    """Verify _TREE_PROJECT_SOURCE eliminates float wt[4][4] & [4][RCH] bn8 register bloat,
    uses 8-byte TG loads (tree_load_x4_tg), and compiles cleanly across all widths & formats."""
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun not available")

    src = fv._TREE_PROJECT_SOURCE
    assert "vec<T16, 4> wt[4];" in src
    assert "float wt[4][4];" not in src
    assert "float total[4][RCH];" not in src
    assert "float p[4][RCH];" not in src
    assert "tree_load_x4_tg(" in src
    assert "tree_load_x4_tg(" in fv._TREE_PROJECT_HEADER

    preamble = "#include <metal_stdlib>\nusing namespace metal;\nusing bfloat16_t = bfloat;\n"
    sig = """kernel void k_main(
        const device T16* xin [[buffer(0)]],
        const device WQ* wq [[buffer(1)]], const device WQ* wr [[buffer(2)]],
        const device T16* wsink [[buffer(3)]], const device WQ* wg [[buffer(4)]],
        const device WQ* wk [[buffer(5)]], const device WQ* wv [[buffer(6)]],
        const device T16* wkt [[buffer(7)]], const device T16* wvt [[buffer(8)]],
        const device T16* sb [[buffer(9)]],
        const device SQ* q_scale [[buffer(10)]], const device SR* r_scale [[buffer(11)]],
        const device float* k_conv [[buffer(12)]], const device float* v_conv [[buffer(13)]],
        const device float* k_tail [[buffer(14)]], const device float* v_tail [[buffer(15)]],
        const device int* hist_idx [[buffer(16)]], const device int* depths [[buffer(17)]],
        const device uint* pos [[buffer(18)]],
        device T16* q [[buffer(19)]], device T16* rel [[buffer(20)]],
        device T16* sink [[buffer(21)]], device T16* gate [[buffer(22)]],
        device T16* k_rows [[buffer(23)]], device T16* v_rows [[buffer(24)]],
        device float* k_conv_in [[buffer(25)]], device float* v_conv_in [[buffer(26)]],
        uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
        uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
        uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]) {"""

    variants = [
        ("bf16_w4_stage_win", "bfloat16_t", "bfloat16_t", 4, 1, True, False, 0, 4, 512, 128, True, 16, False, False, False),
        ("bf16_w6_stage_win", "bfloat16_t", "bfloat16_t", 6, 1, True, False, 0, 4, 512, 128, True, 16, False, False, False),
        ("bf16_w8_nostage_glob", "bfloat16_t", "bfloat16_t", 8, 3, False, True, 4, 8, 512, 128, False, 16, False, False, True),
        ("bf16_w12_r4_glob", "bfloat16_t", "bfloat16_t", 12, 3, False, True, 4, 4, 512, 128, False, 16, False, False, True),
        ("bf16_w12_r4_nospread", "bfloat16_t", "bfloat16_t", 12, 3, False, True, 4, 4, 512, 128, False, 16, False, False, False),
        ("bf16_w16_r8_glob", "bfloat16_t", "bfloat16_t", 16, 3, False, True, 4, 8, 512, 128, False, 16, False, False, True),
        ("fp16_w4_stage_win", "half", "half", 4, 1, True, False, 0, 4, 512, 128, True, 16, False, False, False),
        ("fp16_w8_r8_glob", "half", "half", 8, 3, False, True, 4, 8, 256, 64, False, 16, False, False, True),
        ("bf16_w12_aff4", "bfloat16_t", "uint32_t", 12, 3, False, True, 4, 4, 512, 128, False, 4, True, True, True),
        ("fp16_w16_aff8", "half", "uint32_t", 16, 3, False, False, 0, 8, 256, 64, True, 8, True, False, False),
    ]
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for tag, t16, wqt, w, ns, stage, glob, taps, rch, threads, grows, ccm, bits, aff, affsum, tsp in variants:
            tmpl = (
                f"using T16 = {t16}; using SQ = {t16}; using SR = {t16}; using WQ = {wqt}; "
                f"constant constexpr int W = {w}; constant constexpr int NS = {ns}; "
                f"constant constexpr bool STAGE = {'true' if stage else 'false'}; "
                f"constant constexpr bool GLOBAL = {'true' if glob else 'false'}; "
                f"constant constexpr int D = 2304; constant constexpr int QH = 24; "
                f"constant constexpr int HD = 128; constant constexpr int RD = 16; "
                f"constant constexpr int KH = 8; constant constexpr int KN = 1024; "
                f"constant constexpr int GN = 3072; constant constexpr int GROWS = {grows}; "
                f"constant constexpr int TAPS = {taps}; constant constexpr int RCH = {rch}; "
                f"constant constexpr int THREADS = {threads}; constant constexpr bool HAS_TAIL = true; "
                f"constant constexpr int FORM = 0; constant constexpr bool CONV_CM = {'true' if ccm else 'false'}; "
                f"constant constexpr int QB = {bits}; constant constexpr int QG = 64; "
                f"constant constexpr int RB = {bits}; constant constexpr int RG = 64; "
                f"constant constexpr int GB = {bits}; constant constexpr int GG = 64; "
                f"constant constexpr int KB = {bits}; constant constexpr int KG = 64; "
                f"constant constexpr int VB = {bits}; constant constexpr int VG = 64; "
                f"constant constexpr int QSO = 0; constant constexpr int RSO = 0; "
                f"constant constexpr int GSO = 0; constant constexpr int KSO = 0; "
                f"constant constexpr int VSO = 0; "
                f"constant constexpr bool AFFINE = {'true' if aff else 'false'}; "
                f"constant constexpr bool AFFSUM = {'true' if affsum else 'false'}; "
                f"constant constexpr bool TSPREAD = {'true' if tsp else 'false'}; "
                f"constant constexpr bool VNORM = true; "
                f"constant constexpr uint QK_CLIP = 0x41200000u; constant constexpr uint REL_CLIP = 0x41200000u; "
                f"constant constexpr uint CLIP_EPS = 0x358637bdu; constant constexpr uint NORM_EPS = 0x358637bdu; "
                f"constant constexpr uint DIVISOR = 0x400f5c29u; constant constexpr uint LOG_FLOOR = 0x44000000u; "
                f"constant constexpr uint LOG_ALPHA = 0x3dcccccd;"
            )
            code = f"{preamble}\n{tmpl}\n{fv._TREE_PROJECT_HEADER}\n{sig}\n{src}\n}}\n"
            _compile_metal31(code, f"proj_{tag}", td_path)


# ---------------------------------------------------------------------------
# 4. Long-Context Class C Tiled Matrix-Unit Global Tree Attention
# ---------------------------------------------------------------------------


def test_long_global_tiled_shaders_compile_offline_metal31():
    """Compile tree_rel_attend_partials_c and tree_rel_attend_merge_c offline under
    Metal 3.1 -Wall -Werror across BF16/FP16, QB=1,2,3, and HAS_GATE=True/False."""
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun not available")

    sources = fv.fast_verify_long_global_metal_sources()
    assert set(sources.keys()) == {"tree_rel_attend_partials_c", "tree_rel_attend_merge_c"}

    preamble = "#include <metal_stdlib>\nusing namespace metal;\nusing bfloat16_t = bfloat;\n"
    sig_partials = """kernel void k_main(
        const device T* q [[buffer(0)]], const device T* kc [[buffer(1)]],
        const device T* vc [[buffer(2)]], const device T* prof [[buffer(3)]],
        const device int* depths [[buffer(4)]], const device uint* params [[buffer(5)]],
        device float* po [[buffer(6)]], device float* pm [[buffer(7)]],
        device float* pl [[buffer(8)]],
        constant const int* q_shape [[buffer(9)]], constant const int64_t* q_strides [[buffer(10)]],
        constant const int64_t* kc_strides [[buffer(11)]], constant const int64_t* vc_strides [[buffer(12)]],
        constant const int64_t* prof_strides [[buffer(13)]],
        uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
        uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
        uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]) {"""

    sig_merge = """kernel void k_main(
        const device float* po [[buffer(0)]], const device float* pm [[buffer(1)]],
        const device float* pl [[buffer(2)]], const device T* q [[buffer(3)]],
        const device T* kr [[buffer(4)]], const device T* vr [[buffer(5)]],
        const device T* prof [[buffer(6)]], const device T* sink [[buffer(7)]],
        const device T* gate [[buffer(8)]], const device uint* anc_masks [[buffer(9)]],
        const device int* depths [[buffer(10)]], const device uint* params [[buffer(11)]],
        device T* out [[buffer(12)]],
        constant const int* q_shape [[buffer(13)]], constant const int64_t* q_strides [[buffer(14)]],
        constant const int64_t* kr_strides [[buffer(15)]], constant const int64_t* vr_strides [[buffer(16)]],
        constant const int64_t* prof_strides [[buffer(17)]], constant const int64_t* sink_strides [[buffer(18)]],
        constant const int64_t* gate_strides [[buffer(19)]],
        uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
        uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {"""

    hdr_p, body_p = sources["tree_rel_attend_partials_c"]
    hdr_m, body_m = sources["tree_rel_attend_merge_c"]

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for dtag, tname in (("bf16", "bfloat16_t"), ("fp16", "half")):
            for qb in (1, 2, 3):
                tmpl_p = (
                    f"using T = {tname}; constant constexpr int KH = 8; constant constexpr int GROUP = 3; "
                    f"constant constexpr int EXTENT = 1024; constant constexpr int CHUNK = 1024; "
                    f"constant constexpr uint SCALE = 0x3db504f3u; constant constexpr int QB = {qb};"
                )
                code_p = f"{preamble}\n{tmpl_p}\n{hdr_p}\n{sig_partials}\n{body_p}\n}}\n"
                _compile_metal31(code_p, f"partials_c_{dtag}_qb{qb}", td_path)

            for has_gate in (True, False):
                tmpl_m = (
                    f"using T = {tname}; constant constexpr int QH = 24; constant constexpr int KH = 8; "
                    f"constant constexpr int GROUP = 3; constant constexpr int EXTENT = 1024; "
                    f"constant constexpr int CHUNK = 1024; "
                    f"constant constexpr bool HAS_GATE = {'true' if has_gate else 'false'}; "
                    f"constant constexpr uint SCALE = 0x3db504f3u;"
                )
                code_m = f"{preamble}\n{tmpl_m}\n{hdr_m}\n{sig_merge}\n{body_m}\n}}\n"
                _compile_metal31(code_m, f"merge_c_{dtag}_g{int(has_gate)}", td_path)


def test_long_global_tiled_switch_and_grid_invariance_to_ctx_len(monkeypatch):
    """Verify LONG_GLOBAL_TILED env switch, 32K bank threshold, ReplaySite grid invariance
    across ctx_len=0..176K, and exact fallback for sliding / FP32 / explicit n_splits_override."""
    monkeypatch.delenv(fv.LONG_GLOBAL_TILED_ENV, raising=False)
    assert fv.long_global_tiled_enabled() is True
    for off in ("0", "off", "false", "no"):
        monkeypatch.setenv(fv.LONG_GLOBAL_TILED_ENV, off)
        assert fv.long_global_tiled_enabled() is False
    monkeypatch.setenv(fv.LONG_GLOBAL_TILED_ENV, "1")
    assert fv.long_global_tiled_enabled() is True

    calls: list[tuple[str, dict]] = []

    def _fake(tag: str):
        def _run(**kw):
            calls.append((tag, kw))
            return [mx.zeros(s, dtype=d) for s, d in zip(kw["output_shapes"], kw["output_dtypes"])]
        return _run

    monkeypatch.setattr(fv, "_gpu_ready", lambda _um: True)
    monkeypatch.setattr(fv, "_tree_rel_attend_partials_c_kernel", lambda: _fake("partials_c"))
    monkeypatch.setattr(fv, "_tree_rel_attend_merge_c_kernel", lambda: _fake("merge_c"))
    monkeypatch.setattr(fv, "_tree_rel_attend_split_partials_kernel", lambda: _fake("split_partials"))
    monkeypatch.setattr(fv, "_tree_rel_attend_split_merge_kernel", lambda: _fake("split_merge"))
    monkeypatch.setattr(fv, "_tree_rel_attend_single_kernel", lambda: _fake("single"))

    qh, kh, hd, ext = 24, 8, 128, 1024
    # Broadcasted zero KV bank of virtual shape (1, 8, CAP, 128) uses almost zero RAM on CPU!
    kc_176k = mx.broadcast_to(mx.zeros((1, kh, 1, hd), dtype=mx.bfloat16), (1, kh, 176128, hd))
    vc_176k = mx.broadcast_to(mx.zeros((1, kh, 1, hd), dtype=mx.bfloat16), (1, kh, 176128, hd))
    kc_32k = mx.broadcast_to(mx.zeros((1, kh, 1, hd), dtype=mx.float16), (1, kh, 32768, hd))
    vc_32k = mx.broadcast_to(mx.zeros((1, kh, 1, hd), dtype=mx.float16), (1, kh, 32768, hd))
    kc_16k = mx.broadcast_to(mx.zeros((1, kh, 1, hd), dtype=mx.bfloat16), (1, kh, 16384, hd))
    vc_16k = mx.broadcast_to(mx.zeros((1, kh, 1, hd), dtype=mx.bfloat16), (1, kh, 16384, hd))

    # 1. Exact grid invariance across ctx_len = 0, 1, 1024, 32768, 173887, 176128 for W=4, 8, 12, 16!
    for w, exp_qb, exp_groups, exp_qblocks in ((4, 2, 1, 2), (8, 3, 1, 3), (12, 3, 2, 5), (16, 3, 2, 6)):
        tree = _make_tree(list(range(w)), [-1] + [0] * (w - 1))
        q = mx.zeros((1, w, qh, hd), dtype=mx.bfloat16)
        kr = mx.zeros((1, kh, w, hd), dtype=mx.bfloat16)
        vr = mx.zeros((1, kh, w, hd), dtype=mx.bfloat16)
        prof = mx.zeros((1, w, qh, ext), dtype=mx.bfloat16)
        sink = mx.zeros((1, w, qh), dtype=mx.bfloat16)
        gate = mx.zeros((1, w, qh * hd), dtype=mx.bfloat16)
        anc = mx.array(tree.ancestor_masks, dtype=mx.uint32)
        deps = mx.array(tree.depths, dtype=mx.int32)

        seen_sigs: set[tuple] = set()
        for ctx_len in (0, 1, 1024, 32768, 173887, 176128):
            calls.clear()
            params = mx.array([ctx_len, ctx_len, 0, 0, 0], dtype=mx.uint32)
            out = fv.tree_rel_attend_fast(
                q, kc_176k, vc_176k, kr, vr, prof, sink, tree,
                ctx_len=ctx_len, valid_count=ctx_len, newest=0, window=0,
                gate_logits=gate, anc_masks_mx=anc, depths_mx=deps,
                params_mx=params, n_splits_override=0, use_metal=True,
            )
            assert tuple(out.shape) == (1, w, qh * hd) and out.dtype == mx.bfloat16
            assert [c[0] for c in calls] == ["partials_c", "merge_c"]
            p_kw, m_kw = calls[0][1], calls[1][1]
            # params_mx identity preserved (zero host scalars baked for ReplaySite!)
            assert p_kw["inputs"][-1] is params
            assert m_kw["inputs"][-1] is params
            nch = 176128 // 1024  # 172
            assert p_kw["grid"] == (32 * exp_qb * nch, kh, exp_groups)
            assert p_kw["threadgroup"] == (32 * exp_qb, 1, 1)
            assert dict(p_kw["template"])["QB"] == exp_qb
            chains = nch * kh * 8 * exp_qblocks
            assert p_kw["output_shapes"] == [(chains * hd,), (chains,), (chains,)]
            assert m_kw["grid"] == (128 * qh, w, 1)
            assert m_kw["threadgroup"] == (128, 1, 1)
            assert dict(m_kw["template"])["HAS_GATE"] is True
            seen_sigs.add((
                p_kw["grid"], p_kw["threadgroup"], tuple(p_kw["output_shapes"]), tuple(p_kw["template"]),
                m_kw["grid"], m_kw["threadgroup"], tuple(m_kw["output_shapes"]), tuple(m_kw["template"]),
            ))
        # ALL 6 ctx_len values produced the EXACT SAME ReplaySite grid, shapes, and templates!
        assert len(seen_sigs) == 1

    # 2. FP16 at exact 32768 bank capacity routes to partials_c + merge_c (nch=32).
    calls.clear()
    tree8 = _make_tree(list(range(8)), [-1] + [0] * 7)
    q16 = mx.zeros((1, 8, qh, hd), dtype=mx.float16)
    kr16 = mx.zeros((1, kh, 8, hd), dtype=mx.float16)
    vr16 = mx.zeros((1, kh, 8, hd), dtype=mx.float16)
    prof16 = mx.zeros((1, 8, qh, ext), dtype=mx.float16)
    sink16 = mx.zeros((1, 8, qh), dtype=mx.float16)
    fv.tree_rel_attend_fast(
        q16, kc_32k, vc_32k, kr16, vr16, prof16, sink16, tree8,
        ctx_len=32768, valid_count=32768, newest=0, window=0,
        gate_logits=None, use_metal=True,
    )
    assert [c[0] for c in calls] == ["partials_c", "merge_c"]
    assert calls[0][1]["grid"] == (32 * 3 * 32, kh, 1)
    assert dict(calls[1][1]["template"])["HAS_GATE"] is False

    # 3. Bank < 32768 -> stays on split-K!
    calls.clear()
    q8 = mx.zeros((1, 8, qh, hd), dtype=mx.bfloat16)
    kr8 = mx.zeros((1, kh, 8, hd), dtype=mx.bfloat16)
    vr8 = mx.zeros((1, kh, 8, hd), dtype=mx.bfloat16)
    prof8 = mx.zeros((1, 8, qh, ext), dtype=mx.bfloat16)
    sink8 = mx.zeros((1, 8, qh), dtype=mx.bfloat16)
    fv.tree_rel_attend_fast(
        q8, kc_16k, vc_16k, kr8, vr8, prof8, sink8, tree8,
        ctx_len=16384, valid_count=16384, newest=0, window=0, use_metal=True,
    )
    assert [c[0] for c in calls] == ["split_partials", "split_merge"]

    # 4. Sliding window -> NEVER uses tiled C even on >=32K bank!
    calls.clear()
    fv.tree_rel_attend_fast(
        q8, kc_176k, vc_176k, kr8, vr8, prof8, sink8, tree8,
        ctx_len=173887, valid_count=1024, newest=17, window=1024, use_metal=True,
    )
    assert [c[0] for c in calls] == ["split_partials", "split_merge"]

    # 5. Explicit positive n_splits_override=64 or env=0 -> routes to split-K!
    calls.clear()
    fv.tree_rel_attend_fast(
        q8, kc_176k, vc_176k, kr8, vr8, prof8, sink8, tree8,
        ctx_len=173887, valid_count=173887, newest=0, window=0,
        n_splits_override=64, use_metal=True,
    )
    assert [c[0] for c in calls] == ["split_partials", "split_merge"]

    calls.clear()
    monkeypatch.setenv(fv.LONG_GLOBAL_TILED_ENV, "0")
    fv.tree_rel_attend_fast(
        q8, kc_176k, vc_176k, kr8, vr8, prof8, sink8, tree8,
        ctx_len=173887, valid_count=173887, newest=0, window=0, use_metal=True,
    )
    assert [c[0] for c in calls] == ["split_partials", "split_merge"]

    # 6. GroupRefused on tiled C falls back cleanly to split-K!
    monkeypatch.setenv(fv.LONG_GLOBAL_TILED_ENV, "1")
    calls.clear()

    def _refuse_partials_c(**_kw):
        raise launch_limits.GroupRefused("mtplx_inkling_tree_rel_attend_partials_c", 96, 64, "test")

    monkeypatch.setattr(fv, "_tree_rel_attend_partials_c_kernel", lambda: _refuse_partials_c)
    fv.tree_rel_attend_fast(
        q8, kc_176k, vc_176k, kr8, vr8, prof8, sink8, tree8,
        ctx_len=173887, valid_count=173887, newest=0, window=0,
        n_splits_override=0, use_metal=True,
    )
    assert [c[0] for c in calls] == ["split_partials", "split_merge"]
    assert dict(calls[0][1]["template"])["NSPLITS"] == 128


@pytest.mark.parametrize(
    "ctx_len,cap,chunk,extent,sink_boost",
    [
        (0, 256, 64, 32, 0.0),      # Empty committed bank: tree ancestors + sink only!
        (1, 256, 64, 32, 0.0),      # Single committed key in chunk 0; chunks 1..3 NaN-poisoned!
        (64, 256, 64, 32, 0.0),     # Exact 1-chunk boundary!
        (135, 256, 64, 32, 0.0),    # Far chunk (chunk_far=True) + near chunk + partial tail chunk!
        (256, 256, 64, 32, 0.0),    # Full bank capacity!
        (190, 256, 64, 32, 12.0),   # Sink-dominated logits (sink_logit > big branch)!
        (1200, 2048, 1024, 1024, 0.0),  # Exact production CHUNK=1024 & EXTENT=1024 boundary!
    ],
)
def test_long_global_tiled_math_simulation_branching_trees_and_nan_poison(
    ctx_len: int, cap: int, chunk: int, extent: int, sink_boost: float
):
    """Exact CPU simulation of _TREE_REL_ATTEND_PARTIALS_C_SOURCE + _TREE_REL_ATTEND_MERGE_C_SOURCE:
    - Poisons every chunk c >= n_chunks with NaN to prove uninitialized chunks are NEVER read!
    - Verifies exact FP64 softmax parity on multi-depth branching trees with masked siblings,
      per-row depths, relative bias, sink folding, and inline sigmoid(gate).
    - Proves sibling invariance: mutating masked sibling K/V changes unrelated rows by 0.0!
    """
    rng = np.random.default_rng(7000 + ctx_len + cap + chunk + int(sink_boost))
    rows, qh, kh, hd = 8, 6, 2, 16
    group = qh // kh
    # Branching 8-node tree:
    #   0 (d=0) -> 1 (d=1) -> 2 (d=2) -> 3 (d=3)
    #           -> 4 (d=1) -> 5 (d=2) -> 6 (d=3)
    #              1 -> 7 (d=2)
    parents = [-1, 0, 1, 2, 0, 4, 5, 1]
    tree = _make_tree(list(range(rows)), parents)
    depths = tree.depths
    anc_masks = tree.ancestor_masks
    scale = np.float32(hd ** -0.5)

    q = rng.normal(0.0, 0.4, size=(rows, qh, hd)).astype(np.float32)
    kc = rng.normal(0.0, 0.4, size=(kh, cap, hd)).astype(np.float32)
    vc = rng.normal(0.0, 0.4, size=(kh, cap, hd)).astype(np.float32)
    kr = rng.normal(0.0, 0.4, size=(kh, rows, hd)).astype(np.float32)
    vr = rng.normal(0.0, 0.4, size=(kh, rows, hd)).astype(np.float32)
    prof = rng.normal(0.0, 0.25, size=(rows, qh, extent)).astype(np.float32)
    sink = (rng.normal(0.0, 0.5, size=(rows, qh)) + sink_boost).astype(np.float32)
    gate = rng.normal(0.0, 1.5, size=(rows, qh, hd)).astype(np.float32)

    def _sim_tiled(kr_in: np.ndarray, vr_in: np.ndarray) -> np.ndarray:
        nch = max(1, (cap + chunk - 1) // chunk)
        nq = group * rows
        nqpad = 8 * ((nq + 7) // 8)
        # Poison ALL partials with NaN! Any read past n_chunks or padded slot will immediately blow up!
        po = np.full((nch, kh, nqpad, hd), np.nan, dtype=np.float32)
        pm = np.full((nch, kh, nqpad), np.nan, dtype=np.float32)
        pl = np.full((nch, kh, nqpad), np.nan, dtype=np.float32)

        # Phase 1: _TREE_REL_ATTEND_PARTIALS_C_SOURCE
        for c in range(nch):
            lo_pos = c * chunk
            if lo_pos >= ctx_len:
                continue  # early return: leaves po/pm/pl[c] NaN-poisoned!
            hi_pos = min(lo_pos + chunk - 1, ctx_len - 1)
            chunk_far = (ctx_len - hi_pos) >= extent
            for g in range(kh):
                for qq in range(nq):
                    qrow = qq // group
                    qhead = g * group + (qq % group)
                    depth_q = int(depths[qrow])
                    qs = (q[qrow, qhead] * scale).astype(np.float32)
                    m_run = np.float32(-np.inf)
                    l_run = np.float32(0.0)
                    acc_o = np.zeros(hd, dtype=np.float32)
                    for t0 in range(lo_pos, hi_pos + 1, 8):
                        e = np.full(8, -np.inf, dtype=np.float32)
                        v_tile = np.zeros((8, hd), dtype=np.float32)
                        for k_i in range(8):
                            p = t0 + k_i
                            if p <= hi_pos:
                                dot = np.float32(np.dot(kc[g, p], qs))
                                b = np.float32(0.0)
                                if not chunk_far:
                                    dist = (ctx_len - p) + depth_q
                                    if dist < extent:
                                        b = prof[qrow, qhead, dist]
                                e[k_i] = np.float32(dot + b)
                                v_tile[k_i] = vc[g, p]
                        tile_max = np.float32(np.max(e))
                        m_new = np.float32(max(float(m_run), float(tile_max)))
                        if np.isneginf(m_run):
                            alpha = np.float32(0.0)
                        elif np.isneginf(m_new):
                            alpha = np.float32(1.0)
                        else:
                            alpha = np.float32(math.exp(float(np.float32(m_run - m_new))))
                        probs = np.array(
                            [np.float32(0.0) if np.isneginf(ei) else np.float32(math.exp(float(np.float32(ei - m_new)))) for ei in e],
                            dtype=np.float32,
                        )
                        l_run = np.float32(l_run * alpha + np.sum(probs, dtype=np.float32))
                        m_run = m_new
                        acc_o = (acc_o * alpha + probs @ v_tile).astype(np.float32)
                    po[c, g, qq] = acc_o
                    pm[c, g, qq] = m_run
                    pl[c, g, qq] = l_run

        # Phase 2: _TREE_REL_ATTEND_MERGE_C_SOURCE
        n_chunks = ((ctx_len - 1) // chunk + 1) if ctx_len > 0 else 0
        out = np.zeros((rows, qh, hd), dtype=np.float32)
        for h in range(qh):
            g = h // group
            for r in range(rows):
                q2 = group * r + (h % group)
                big = np.float32(-np.inf)
                denom = np.float32(0.0)
                acc = np.zeros(hd, dtype=np.float32)
                if n_chunks > 0:
                    for c in range(n_chunks):
                        big = np.float32(max(float(big), float(pm[c, g, q2])))
                    for c in range(n_chunks):
                        mc = pm[c, g, q2]
                        w = np.float32(0.0) if np.isneginf(mc) else np.float32(math.exp(float(np.float32(mc - big))))
                        denom = np.float32(denom + pl[c, g, q2] * w)
                        acc = (acc + po[c, g, q2] * w).astype(np.float32)

                qs = (q[r, h] * scale).astype(np.float32)
                depth_r = int(depths[r])
                rem = int(anc_masks[r])
                while rem:
                    lsb = rem & -rem
                    j = lsb.bit_length() - 1
                    rem ^= lsb
                    qk = np.float32(np.dot(qs, kr_in[g, j]))
                    dist = depth_r - int(depths[j])
                    bias = prof[r, h, dist] if (0 <= dist < extent) else np.float32(0.0)
                    logit = np.float32(qk + bias)
                    if logit <= big:
                        if not np.isneginf(big):
                            w = np.float32(math.exp(float(np.float32(logit - big))))
                            acc = (acc + w * vr_in[g, j]).astype(np.float32)
                            denom = np.float32(denom + w)
                    else:
                        keep = np.float32(0.0) if np.isneginf(big) else np.float32(math.exp(float(np.float32(big - logit))))
                        acc = (acc * keep + vr_in[g, j]).astype(np.float32)
                        denom = np.float32(denom * keep + np.float32(1.0))
                        big = logit

                s_l = sink[r, h]
                if s_l <= big:
                    if not np.isneginf(big):
                        denom = np.float32(denom + np.float32(math.exp(float(np.float32(s_l - big)))))
                else:
                    keep = np.float32(0.0) if np.isneginf(big) else np.float32(math.exp(float(np.float32(big - s_l))))
                    acc = (acc * keep).astype(np.float32)
                    denom = np.float32(denom * keep + np.float32(1.0))
                    big = s_l

                raw_o = (acc / denom) if denom > 0.0 else np.zeros(hd, dtype=np.float32)
                gv = 1.0 / (1.0 + np.exp(-gate[r, h].astype(np.float64)))
                out[r, h] = (raw_o.astype(np.float64) * gv).astype(np.float32)
        return out

    sim = _sim_tiled(kr, vr)
    assert np.all(np.isfinite(sim)), "NaN leaked from uninitialized chunks!"

    # Ground-truth FP64 reference over all visible committed keys + visible tree ancestors + sink!
    ref_out = np.zeros((rows, qh, hd), dtype=np.float64)
    for h in range(qh):
        g = h // group
        for r in range(rows):
            depth_r = int(depths[r])
            qs64 = q[r, h].astype(np.float64) * float(scale)
            logits: list[float] = []
            vals: list[np.ndarray] = []
            for p in range(ctx_len):
                dist = (ctx_len - p) + depth_r
                b = float(prof[r, h, dist]) if dist < extent else 0.0
                logits.append(float(np.dot(qs64, kc[g, p].astype(np.float64))) + b)
                vals.append(vc[g, p].astype(np.float64))
            for j in range(rows):
                if (int(anc_masks[r]) >> j) & 1:
                    dist = depth_r - int(depths[j])
                    b = float(prof[r, h, dist]) if (0 <= dist < extent) else 0.0
                    logits.append(float(np.dot(qs64, kr[g, j].astype(np.float64))) + b)
                    vals.append(vr[g, j].astype(np.float64))
            logits.append(float(sink[r, h]))
            vals.append(np.zeros(hd, dtype=np.float64))
            lg = np.array(logits, dtype=np.float64)
            w_ref = np.exp(lg - np.max(lg))
            w_ref /= np.sum(w_ref)
            raw_ref = np.sum(w_ref[:, None] * np.stack(vals, axis=0), axis=0)
            gv = 1.0 / (1.0 + np.exp(-gate[r, h].astype(np.float64)))
            ref_out[r, h] = raw_ref * gv

    np.testing.assert_allclose(sim.astype(np.float64), ref_out, atol=1e-5, rtol=1e-5)

    # Sibling invariance: corrupt sibling branch [4, 5, 6] completely -> branch [0, 1, 2, 3, 7] is bit-identical!
    kr_mut = kr.copy()
    vr_mut = vr.copy()
    kr_mut[:, [4, 5, 6], :] = 99.0
    vr_mut[:, [4, 5, 6], :] = -77.0
    sim_mut = _sim_tiled(kr_mut, vr_mut)
    for row_idx in (0, 1, 2, 3, 7):
        np.testing.assert_array_equal(sim[row_idx], sim_mut[row_idx])


def test_replay_geometry_uses_tiled_sentinel_for_long_global_bank(monkeypatch):
    """FastTreeVerifier.verify_decode_state sets n_splits_glob=0 in ReplaySite geometry when
    the global KV bank has capacity >= 32K (bf16/fp16, hd=128), keeping geometry constant
    as ctx_len grows across 32K..176K!"""
    monkeypatch.setenv(fv.LONG_GLOBAL_TILED_ENV, "1")
    monkeypatch.setenv(fv.NATIVE_REPLAY_ENV, "1")
    monkeypatch.setattr(fv, "_replay_ready", lambda _um: True)
    monkeypatch.setattr(fv, "_gpu_ready", lambda _um: True)
    monkeypatch.setattr(fv.engine_runtime, "mode", lambda: "1")

    seen_geoms: list[tuple] = []
    seen_ns_glob: list[int | None] = []

    class _MockSite:
        last_decline = ""
        counters = {"native": 0}

        def declined(self):
            return False

        def plan(self, geometry, **_kw):
            seen_geoms.append(geometry)
            return False

    fake_glob_kv = SimpleNamespace(
        keys=mx.broadcast_to(mx.zeros((1, 8, 176128, 128), dtype=mx.bfloat16), (1, 8, 176128, 128)),
        values=mx.broadcast_to(mx.zeros((1, 8, 176128, 128), dtype=mx.bfloat16), (1, 8, 176128, 128)),
        _idx=0,
    )
    fake_win_kv = SimpleNamespace(
        keys=mx.zeros((1, 8, 1024, 128), dtype=mx.bfloat16),
        values=mx.zeros((1, 8, 1024, 128), dtype=mx.bfloat16),
        _idx=17,
    )
    fake_model = SimpleNamespace(
        visit_order=[0, 1],
        capture_ids=(1,),
        config={"sconv_kernel_size": 4},
        layers=[SimpleNamespace(sliding=True), SimpleNamespace(sliding=False)],
    )
    fake_rt = SimpleNamespace(model=fake_model, trunk_entries=4, fast=None)
    setattr(fake_rt, fv._ATTRIBUTE, _MockSite())

    for ctx_len in (32768, 65536, 173887):
        class _FakeDecodeState:
            def __init__(self, _m, _c):
                self.length = ctx_len
                self.window = 1024
                self.local = [True, False]
                self.cache = [fake_win_kv, None, fake_glob_kv, None]
                self.pos = mx.array(ctx_len, dtype=mx.uint32)

            def prepare(self):
                pass

        monkeypatch.setattr(fv, "DecodeState", _FakeDecodeState)
        monkeypatch.setattr(
            fv.engine_site,
            "state_inputs",
            lambda st: (st, [st.pos, mx.array(0, mx.uint32), mx.array(0, mx.uint32), fake_win_kv.keys]),
        )
        monkeypatch.setattr(fv.engine_site, "identity", lambda _rt: "mock_id")

        def _fake_body(_m, ids, *_a, n_splits_glob=None, **_kw):
            seen_ns_glob.append(n_splits_glob)
            w = int(ids.shape[0])
            return mx.zeros((1, w, 16), dtype=mx.float32), [mx.zeros((1, w, 8), dtype=mx.float32)], []

        monkeypatch.setattr(fv, "_run_verify_body", _fake_body)

        verifier = fv.FastTreeVerifier(fake_rt)
        tree = _make_tree(list(range(8)), [-1] + [0] * 7)
        verifier.verify_decode_state(tree, [fake_win_kv, None, fake_glob_kv, None], use_metal=True)

    # All three ctx_len values share the EXACT same ReplaySite geometry with n_splits_glob == 0!
    assert seen_ns_glob == [0, 0, 0]
    assert len(set(seen_geoms)) == 1
    assert seen_geoms[0][2] == 0


def test_long_global_tiled_adaptive_tree_budget_unlocks_w8_at_150k():
    """With tiled 32K+ global tree attention enabled, AdaptiveTreeBudget keeps W<=8 across
    32K..200K (1 single tiled KV-sharing pass) and prices 150K KV attention realistically."""
    from mtplx.models.inkling.dflash2.tree import AdaptiveTreeBudget, max_tree_width_for_context

    for ctx in (16_384, 32_768, 65_536, 150_000, 200_000):
        assert max_tree_width_for_context(ctx, max_width=16, nax=True, long_global_tiled=True) == 8
    assert max_tree_width_for_context(2_048, max_width=16, nax=True, long_global_tiled=True) == 16
    assert max_tree_width_for_context(150_000, max_width=16, nax=True, long_global_tiled=False) == 3

    b_tiled = AdaptiveTreeBudget(max_width=16, nax=True, long_global_tiled=True)
    b_tiled.calibrate_from_buckets({4: 22.6, 8: 32.3, 12: 46.2, 16: 52.8})
    # At 173K, W=8 tiled cost should be ~50-60ms (not ~270ms from pre-W7 scalar model!).
    c4 = b_tiled.round_cost_ms(4, 173_887)
    c8 = b_tiled.round_cost_ms(8, 173_887)
    assert 40.0 < c4 < 55.0
    assert 50.0 < c8 < 70.0
    assert (c8 - c4) < 15.0

    # High-confidence 8-node tree chooses W>4 at 173K under tiled long-global pricing.
    tree = _make_tree(list(range(8)), [-1, 0, 1, 2, 3, 4, 5, 6])
    tree.node_cal_prob = np.array([1.0, 0.85, 0.80, 0.78, 0.76, 0.74, 0.72, 0.70], dtype=np.float32)
    chosen = b_tiled.choose_width(tree, context_len=173_887)
    assert 5 <= chosen <= 8

