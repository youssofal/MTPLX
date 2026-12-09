"""CPU-only unit, numerical-simulation, and offline Metal 4.0/3.1 compiler tests for W8-2:

1. Offline Metal 4.0 (``-std=metal4.0 -Wall -Werror``) compilation of ``mtplx_inkling_attend_nax``
   across ALL 64 combinations of ``(T=bfloat16_t/half, TREE=0/1, GLOBAL=0/1, DIRECT=0/1,
   APPLY_TAU=0/1, USE_REL_ONFLY=0/1)``, plus ``REL_BASIS_T``, ``PACKED_PARAMS``, ``HAS_GATE``,
   and ``TB=float`` variants, AND ``mtplx_inkling_attend_nax_merge`` (Metal 3.1 & 4.0).
2. Offline Metal 3.1 (``-std=metal3.1 -Wall -Werror``) compilation of ``fast_verify.py`` Stage A
   (``mtplx_inkling_tree_project``) and Stage C (``mtplx_inkling_tree_attn_output``) at
   ``W = 5, 6, 8, 10, 12, 16`` with single-pass / minimal-pass exact-divisor ``RCH = 5, 6, 8, 5, 6, 8``.
3. Pure-CPU ring-buffer segment splitting invariants: empty, partial, full, rotated, wrapped,
   boundary ``newest = 0`` / ``CAP - 1``, and split-K slices straddling Segment 1 / Segment 2 /
   Own keys with zero drops or duplicates.
4. Pure-CPU exact math simulation of the Metal 4.0 NAX kernel (16x32 QK + 16x128 PV cooperative
   lane map ``(fm, fn)``, plain-far-tile threshold, ancestor bitmask + tree depths, ``APPLY_TAU``,
   ``USE_REL_ONFLY`` for both ``[16, 1024]`` and ``[1024, 16]``, sink opening on ``split == 0`` vs
   ``split > 0``, ``DIRECT=1`` and multi-split log2 LSE merge + inline ``sigmoid(gate)``, and
   multi-slot ``B = 1..4``) verified against ``bridge.tree_relative_bias`` & FP64 reference ``< 1e-5``.
5. ``_REPLAY_BUCKETS = (4, 5, 6, 8, 10, 12, 16, 32)``, ``_row_chunk`` / ``RCH`` across ``W = 1..32``,
   mock Stage A/C/B dispatch, ``attend.py`` + ``fast_verify.py`` NAX routing, env kill-switch
   ``MTPLX_INKLING_ATTEND_NAX=0``, M1-M4 graceful fallback, and ReplaySite recordability.

Strictly ZERO GPU execution (``mx.set_default_device(mx.cpu)`` + offline ``xcrun`` only).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import itertools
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
from mtplx.models.inkling.dflash2.bridge import tree_relative_bias
from mtplx.models.inkling.dflash2.tree import DraftTree
from mtplx.models.inkling.fast import attend as fast_attend
from mtplx.models.inkling.fast import attend_nax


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


def _compile_metal(code: str, tag: str, td: Path, *, std: str) -> None:
    src_path = td / f"{tag}.metal"
    air_path = td / f"{tag}.air"
    src_path.write_text(code, encoding="utf-8")
    res = subprocess.run(
        [
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            f"-std={std}",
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
    assert res.returncode == 0, f"Metal {std} compile failed for {tag}:\n{res.stderr}"
    assert air_path.exists() and air_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# 1. Offline Metal 4.0 Compilation of ALL 64 attend_nax Combinations + Merge
# ---------------------------------------------------------------------------


def _wrap_nax_attend(
    *,
    tname: str,
    tbname: str,
    tdname: str,
    w: int,
    tree: bool,
    is_global: bool,
    direct: bool,
    apply_tau: bool,
    use_rel_onfly: bool,
    rel_basis_t: bool = False,
    packed_params: bool = True,
    has_gate: bool = True,
    nsplits: int | None = None,
) -> str:
    sources = attend_nax.attend_nax_metal_sources_for_syntax_check()
    key = "attend_nax_direct" if direct else "attend_nax_split"
    hdr, body = sources[key]
    ns = 1 if direct else (nsplits if nsplits is not None else (32 if is_global else 8))
    preamble = (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "typedef bfloat bfloat16_t;\n"
    )
    tmpl = (
        f"using T = {tname}; using TB = {tbname}; using TD = {tdname};\n"
        f"constant constexpr int W = {w};\n"
        f"constant constexpr int QH = 24; constant constexpr int G = 3;\n"
        f"constant constexpr int D = 128; constant constexpr int RD = 16; constant constexpr int EXTENT = 1024;\n"
        f"constant constexpr bool TREE = {'true' if tree else 'false'};\n"
        f"constant constexpr bool GLOBAL = {'true' if is_global else 'false'};\n"
        f"constant constexpr bool APPLY_TAU = {'true' if apply_tau else 'false'};\n"
        f"constant constexpr bool USE_REL_ONFLY = {'true' if use_rel_onfly else 'false'};\n"
        f"constant constexpr bool REL_BASIS_T = {'true' if rel_basis_t else 'false'};\n"
        f"constant constexpr bool PACKED_PARAMS = {'true' if packed_params else 'false'};\n"
        f"constant constexpr int PARAM_STRIDE = 5;\n"
        f"constant constexpr int WINDOW_SIZE = {0 if is_global else 1024};\n"
        f"constant constexpr int NSPLITS = {ns};\n"
        f"constant constexpr uint SCALE_LOG2 = {attend_nax.SCALE_LOG2_128_BITS}u;\n"
        f"constant constexpr uint LOG2E_BITS = {attend_nax.LOG2E_BITS}u;\n"
        f"constant constexpr uint LOG_FLOOR = 0x44000000u;\n"
        f"constant constexpr uint LOG_ALPHA = 0x3dcccccd;\n"
    )
    if direct:
        tmpl += f"constant constexpr bool HAS_GATE = {'true' if has_gate else 'false'};\n"
        sig = """kernel void k_main(
    const device T* q [[buffer(0)]],
    const device T* kc [[buffer(1)]],
    const device T* vc [[buffer(2)]],
    const device T* kr [[buffer(3)]],
    const device T* vr [[buffer(4)]],
    const device T* rel_or_prof [[buffer(5)]],
    const device TB* rel_basis [[buffer(6)]],
    const device T* sink [[buffer(7)]],
    const device T* gate [[buffer(8)]],
    const device uint* anc_masks [[buffer(9)]],
    const device TD* depths [[buffer(10)]],
    const device uint* params [[buffer(11)]],
    const device uint* pos_in [[buffer(12)]],
    const device uint* cnt_in [[buffer(13)]],
    const device uint* nw_in [[buffer(14)]],
    device T* out [[buffer(15)]],
    constant const int64_t* q_strides [[buffer(16)]],
    constant const int* kc_shape [[buffer(17)]],
    constant const int64_t* kc_strides [[buffer(18)]],
    constant const int64_t* vc_strides [[buffer(19)]],
    constant const int64_t* kr_strides [[buffer(20)]],
    constant const int64_t* vr_strides [[buffer(21)]],
    constant const int64_t* rel_or_prof_strides [[buffer(22)]],
    constant const int64_t* rel_basis_strides [[buffer(23)]],
    constant const int64_t* sink_strides [[buffer(24)]],
    constant const int64_t* gate_strides [[buffer(25)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {"""
    else:
        sig = """kernel void k_main(
    const device T* q [[buffer(0)]],
    const device T* kc [[buffer(1)]],
    const device T* vc [[buffer(2)]],
    const device T* kr [[buffer(3)]],
    const device T* vr [[buffer(4)]],
    const device T* rel_or_prof [[buffer(5)]],
    const device TB* rel_basis [[buffer(6)]],
    const device T* sink [[buffer(7)]],
    const device uint* anc_masks [[buffer(8)]],
    const device TD* depths [[buffer(9)]],
    const device uint* params [[buffer(10)]],
    const device uint* pos_in [[buffer(11)]],
    const device uint* cnt_in [[buffer(12)]],
    const device uint* nw_in [[buffer(13)]],
    device float* part [[buffer(14)]],
    device float* ml [[buffer(15)]],
    constant const int64_t* q_strides [[buffer(16)]],
    constant const int* kc_shape [[buffer(17)]],
    constant const int64_t* kc_strides [[buffer(18)]],
    constant const int64_t* vc_strides [[buffer(19)]],
    constant const int64_t* kr_strides [[buffer(20)]],
    constant const int64_t* vr_strides [[buffer(21)]],
    constant const int64_t* rel_or_prof_strides [[buffer(22)]],
    constant const int64_t* rel_basis_strides [[buffer(23)]],
    constant const int64_t* sink_strides [[buffer(24)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {"""
    return f"{preamble}\n{tmpl}\n{hdr}\n{sig}\n{body}\n}}\n"


def test_attend_nax_compiles_offline_metal40_all_64_combinations_and_merge():
    """Compile mtplx_inkling_attend_nax offline under -std=metal4.0 -Wall -Werror across
    ALL 64 combinations of (T, TREE, GLOBAL, DIRECT, APPLY_TAU, USE_REL_ONFLY), plus
    REL_BASIS_T, PACKED_PARAMS=0, HAS_GATE=0, TB=float, AND mtplx_inkling_attend_nax_merge
    under both Metal 3.1 and Metal 4.0."""
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun not available")

    jobs: list[tuple[str, str, str]] = []  # (code, tag, std)

    # All 64 combinations of (T, TREE, GLOBAL, DIRECT, APPLY_TAU, USE_REL_ONFLY).
    for (dtag, tname), tree, is_glob, direct, apply_tau, onfly in itertools.product(
        (("bf16", "bfloat16_t"), ("fp16", "half")),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
    ):
        tdname = "int" if tree else "uint"
        tag = f"nax_{dtag}_tr{int(tree)}_gl{int(is_glob)}_dr{int(direct)}_ta{int(apply_tau)}_rf{int(onfly)}"
        code = _wrap_nax_attend(
            tname=tname,
            tbname=tname,
            tdname=tdname,
            w=6 if tree else 8,
            tree=tree,
            is_global=is_glob,
            direct=direct,
            apply_tau=apply_tau,
            use_rel_onfly=onfly,
            rel_basis_t=False,
            packed_params=True,
            has_gate=True,
        )
        jobs.append((code, tag, "metal4.0"))

    # Extra coverage: REL_BASIS_T=True, TB=float, PACKED_PARAMS=False (attend.py), HAS_GATE=False, W=5/10/16.
    extra_specs = [
        ("bf16_rbt_f32", "bfloat16_t", "float", "int", 5, True, False, True, False, True, True, True, True, 1),
        ("fp16_rbt_unpacked", "half", "half", "uint", 10, False, True, False, False, True, True, False, True, 64),
        ("bf16_nogate_unpacked", "bfloat16_t", "bfloat16_t", "uint", 16, False, False, True, True, False, False, False, False, 1),
        ("fp16_f32basis_split", "half", "float", "int", 12, True, True, False, True, True, False, True, True, 32),
    ]
    for tag, tname, tbname, tdname, w, tr, gl, dr, ta, rf, rbt, pp, hg, ns in extra_specs:
        code = _wrap_nax_attend(
            tname=tname,
            tbname=tbname,
            tdname=tdname,
            w=w,
            tree=tr,
            is_global=gl,
            direct=dr,
            apply_tau=ta,
            use_rel_onfly=rf,
            rel_basis_t=rbt,
            packed_params=pp,
            has_gate=hg,
            nsplits=ns,
        )
        jobs.append((code, f"nax_extra_{tag}", "metal4.0"))

    # Merge kernel under BOTH Metal 3.1 and Metal 4.0 across dtypes, HAS_GATE, and NSPLITS bands.
    hdr_m, body_m = attend_nax.attend_nax_metal_sources_for_syntax_check()["attend_nax_merge"]
    preamble = "#include <metal_stdlib>\nusing namespace metal;\ntypedef bfloat bfloat16_t;\n"
    sig_m = """kernel void k_main(
    const device float* part [[buffer(0)]],
    const device float* ml [[buffer(1)]],
    const device T* gate [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant const int64_t* gate_strides [[buffer(4)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {"""
    for std in ("metal3.1", "metal4.0"):
        for dtag, tname in (("bf16", "bfloat16_t"), ("fp16", "half")):
            for has_gate in (True, False):
                for ns in (8, 32, 64, 160):
                    tmpl_m = (
                        f"using T = {tname}; constant constexpr int W = 6; constant constexpr int QH = 24;\n"
                        f"constant constexpr int D = 128; constant constexpr int NSPLITS = {ns};\n"
                        f"constant constexpr bool HAS_GATE = {'true' if has_gate else 'false'};\n"
                    )
                    code_m = f"{preamble}\n{tmpl_m}\n{hdr_m}\n{sig_m}\n{body_m}\n}}\n"
                    jobs.append((code_m, f"merge_{std.replace('.', '')}_{dtag}_g{int(has_gate)}_s{ns}", std))

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_compile_metal, code, tag, td_path, std=std) for code, tag, std in jobs]
            for fut in futs:
                fut.result()


def test_fast_verify_stage_a_and_c_compile_offline_metal31_for_w5_6_8_10_12_16():
    """Compile fast_verify.py Stage A (tree_project) and Stage C (tree_attn_output) offline
    under -std=metal3.1 -Wall -Werror for W=5, 6, 8, 10, 12, 16 with RCH=5, 6, 8, 5, 6, 8."""
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun not available")

    preamble = "#include <metal_stdlib>\nusing namespace metal;\ntypedef bfloat bfloat16_t;\n"
    sig_a = """kernel void k_main(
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
    sig_c = """kernel void k_main(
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

    width_rch_pairs = [(5, 5), (6, 6), (8, 8), (10, 5), (12, 6), (16, 8)]
    jobs: list[tuple[str, str]] = []
    for w, rch in width_rch_pairs:
        assert fv._row_chunk(w) == rch
        assert w % rch == 0  # 100% FULL_CHUNK=True!
        for dtag, tname in (("bf16", "bfloat16_t"), ("fp16", "half")):
            for is_glob in (False, True):
                taps = 4 if is_glob else 0
                ns = 3 if is_glob else 1
                stage = (w <= 6) and (not is_glob)
                tmpl_a = (
                    f"using T16 = {tname}; using SQ = {tname}; using SR = {tname}; using WQ = {tname}; "
                    f"constant constexpr int W = {w}; constant constexpr int NS = {ns}; "
                    f"constant constexpr bool STAGE = {'true' if stage else 'false'}; "
                    f"constant constexpr bool GLOBAL = {'true' if is_glob else 'false'}; "
                    f"constant constexpr int D = 2304; constant constexpr int QH = 24; "
                    f"constant constexpr int HD = 128; constant constexpr int RD = 16; "
                    f"constant constexpr int KH = 8; constant constexpr int KN = 1024; "
                    f"constant constexpr int GN = 3072; constant constexpr int GROWS = 128; "
                    f"constant constexpr int TAPS = {taps}; constant constexpr int RCH = {rch}; "
                    f"constant constexpr int THREADS = 512; constant constexpr bool HAS_TAIL = true; "
                    f"constant constexpr int FORM = 0; constant constexpr bool CONV_CM = {'false' if is_glob else 'true'}; "
                    f"constant constexpr int QB = 16; constant constexpr int QG = 64; "
                    f"constant constexpr int RB = 16; constant constexpr int RG = 64; "
                    f"constant constexpr int GB = 16; constant constexpr int GG = 64; "
                    f"constant constexpr int KB = 16; constant constexpr int KG = 64; "
                    f"constant constexpr int VB = 16; constant constexpr int VG = 64; "
                    f"constant constexpr int QSO = 0; constant constexpr int RSO = 0; "
                    f"constant constexpr int GSO = 0; constant constexpr int KSO = 0; "
                    f"constant constexpr int VSO = 0; "
                    f"constant constexpr bool AFFINE = false; constant constexpr bool AFFSUM = false; "
                    f"constant constexpr bool TSPREAD = {'true' if is_glob else 'false'}; "
                    f"constant constexpr bool VNORM = true; "
                    f"constant constexpr uint QK_CLIP = 0x41200000u; constant constexpr uint REL_CLIP = 0x41200000u; "
                    f"constant constexpr uint CLIP_EPS = 0x358637bdu; constant constexpr uint NORM_EPS = 0x358637bdu; "
                    f"constant constexpr uint DIVISOR = 0x400f5c29u; constant constexpr uint LOG_FLOOR = 0x44000000u; "
                    f"constant constexpr uint LOG_ALPHA = 0x3dcccccd;"
                )
                code_a = f"{preamble}\n{tmpl_a}\n{fv._TREE_PROJECT_HEADER}\n{sig_a}\n{fv._TREE_PROJECT_SOURCE}\n}}\n"
                jobs.append((code_a, f"stage_a_{dtag}_w{w}_r{rch}_gl{int(is_glob)}"))

            tmpl_c = (
                f"using T = {tname}; constant constexpr int W = {w}; constant constexpr int RCH = {rch}; "
                f"constant constexpr bool BOUNDARY = false; constant constexpr bool HAS_TAIL = true; "
                f"constant constexpr int FORM = 0; constant constexpr uint DIVISOR = 0x400f5c29u; "
                f"constant constexpr bool UNIT_STRIDE = true;"
            )
            code_c = f"{preamble}\n{tmpl_c}\n{fv._TREE_LOAD_X4_HEADER}\n{sig_c}\n{fv._TREE_ATTN_OUTPUT_SOURCE}\n}}\n"
            jobs.append((code_c, f"stage_c_{dtag}_w{w}_r{rch}"))

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_compile_metal, code, tag, td_path, std="metal3.1") for code, tag in jobs]
            for fut in futs:
                fut.result()


# ---------------------------------------------------------------------------
# 2. Pure-CPU Ring-Buffer Segment Splitting & Split-K Coverage Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "valid_count,newest,cap,is_global,n_splits,w",
    [
        (0, 0, 1024, False, 1, 5),         # Empty ring, single split
        (0, 0, 1024, False, 8, 6),         # Empty ring, multi-split
        (1, 0, 1024, False, 1, 4),         # 1 key at slot 0
        (1, 1023, 1024, False, 8, 5),      # 1 key at last slot
        (300, 299, 1024, False, 8, 6),     # Partial unwrapped ring
        (300, 100, 1024, False, 8, 8),     # Partial wrapped ring across boundary
        (1024, 1023, 1024, False, 8, 6),   # Full unwrapped ring
        (1024, 0, 1024, False, 8, 5),      # Full wrapped ring (newest=0 -> seg1=1023, seg2=1)
        (1024, 1, 1024, False, 8, 8),      # Full wrapped ring (newest=1 -> seg1=1022, seg2=2)
        (1024, 475, 1024, False, 8, 12),   # Full wrapped ring straddling split 4 boundary
        (1024, 511, 1024, False, 8, 16),   # Exact split boundary between Seg 1 and Seg 2
        (1024, 513, 1024, False, 8, 10),   # Split straddling wrap by 1 key
        (100, 63, 64, False, 8, 5),        # Defensive clamp valid_count > cap
        (0, 0, 4096, True, 1, 6),          # Empty global bank
        (255, 0, 4096, True, 1, 5),        # Short global bank (DIRECT=1)
        (2048, 0, 4096, True, 8, 8),       # 2K global bank
        (8192, 0, 8192, True, 16, 12),     # 8K global bank
        (16384, 0, 16384, True, 32, 8),    # 16K global bank (exact 512/split)
        (16385, 0, 20480, True, 32, 6),    # 16K+1 global bank (tail split)
        (150000, 0, 151552, True, 64, 8),  # 150K global bank
    ],
)
def test_ring_segment_splitting_exact_physical_bijection_zero_drops_or_dupes(
    valid_count: int, newest: int, cap: int, is_global: bool, n_splits: int, w: int
):
    """Every logical key j in [0 .. clamped_valid_count + W - 1] must be visited EXACTLY ONCE
    across all splits & segments, landing at the exact physical slot and chronological distance."""
    clamped_vc = min(valid_count, cap)
    visited_committed: dict[int, int] = {}  # logical j -> physical slot
    visited_own: list[int] = []

    for sp in range(n_splits):
        slices = attend_nax.split_segment_slices(
            valid_count, newest, cap, sp, n_splits, is_global=is_global
        )
        assert len(slices) <= (1 if is_global else 2)
        for phys_start, log_start, seg_len in slices:
            assert seg_len > 0
            assert 0 <= phys_start and phys_start + seg_len <= cap
            assert 0 <= log_start and log_start + seg_len <= clamped_vc
            for off in range(seg_len):
                j = log_start + off
                phys = phys_start + off
                assert j not in visited_committed, f"Duplicate logical key j={j} in split {sp}"
                visited_committed[j] = phys
        if sp == n_splits - 1:
            visited_own.extend(range(w))

    # Zero drops and zero duplicates across all committed keys [0 .. clamped_vc - 1]!
    assert len(visited_committed) == clamped_vc
    for j in range(clamped_vc):
        assert j in visited_committed
        age = (clamped_vc - 1) - j
        expected_phys = j if is_global else ((newest - age) % cap)
        assert visited_committed[j] == expected_phys, (
            f"Logical key j={j} (age={age}) mapped to phys={visited_committed[j]}, want {expected_phys}"
        )
    # Own/tree keys [0 .. W - 1] visited exactly once on last split!
    assert visited_own == list(range(w))


def test_plain_far_tile_threshold_exact_boundary():
    """Verify is_plain_far_tile triggers iff GLOBAL && full BK=32 tile && min_dist >= EXTENT."""
    # ctx_len = 2048, EXTENT = 1024, BK = 32 -> ctx_len - EXTENT = 1024.
    # Tile k0=992: max key 1023 -> min dist = 2048 - 1023 = 1025 >= 1024 -> PLAIN!
    assert attend_nax.is_plain_far_tile(992, 32, 2048, is_global=True) is True
    # Tile k0=993: max key 1024 -> min dist = 2048 - 1024 = 1024 >= 1024 -> PLAIN!
    assert attend_nax.is_plain_far_tile(993, 32, 2048, is_global=True) is True
    # Tile k0=994: max key 1025 -> min dist = 2048 - 1025 = 1023 < 1024 -> NEAR (needs bias)!
    assert attend_nax.is_plain_far_tile(994, 32, 2048, is_global=True) is False
    # Partial tail tile (tile_len < 32) -> NEVER plain fast path!
    assert attend_nax.is_plain_far_tile(0, 16, 2048, is_global=True) is False
    # Sliding window -> NEVER plain fast path!
    assert attend_nax.is_plain_far_tile(0, 32, 2048, is_global=False) is False
    # Short global context (< 1024) -> NEVER plain fast path!
    assert attend_nax.is_plain_far_tile(0, 32, 512, is_global=True) is False


# ---------------------------------------------------------------------------
# 3. Pure-CPU Reference Math Verification of NAX Kernel + Cooperative Lane Map
# ---------------------------------------------------------------------------


def _nax_lane_coord(lane: int) -> tuple[int, int]:
    fm = ((lane >> 2) & 4) | ((lane >> 1) & 3)
    fn = (((lane >> 2) & 2) | (lane & 1)) * 4
    return fm, fn


def test_nax_cooperative_lane_mapping_bijection():
    """Verify the 32-lane (fm, fn) map covers every cell of 16x32 Sc and 16x128 Oc exactly once,
    and xor-1 / xor-8 groups partition the 32 lanes into 8 exact 4-lane row-pairs with unique
    (lane & 0x9) == 0 leaders."""
    sc_cells: set[tuple[int, int]] = set()
    oc_cells: set[tuple[int, int]] = set()
    leaders: set[int] = set()
    for lane in range(32):
        fm, fn = _nax_lane_coord(lane)
        assert 0 <= fm < 8 and fn in (0, 4, 8, 12)
        # All 4 shuffle peers share exact same fm and span fn in {0, 4, 8, 12}!
        peer_fns = set()
        for mask in (0, 1, 8, 9):
            pfm, pfn = _nax_lane_coord(lane ^ mask)
            assert pfm == fm
            peer_fns.add(pfn)
        assert peer_fns == {0, 4, 8, 12}
        if (lane & 0x9) == 0:
            assert fn == 0
            leaders.add(fm)
        for i in range(16):
            row = fm + ((i >> 2) & 1) * 8
            col = (i >> 3) * 16 + fn + (i & 3)
            assert (row, col) not in sc_cells
            sc_cells.add((row, col))
        for i in range(64):
            row = fm + ((i >> 2) & 1) * 8
            col = (i >> 3) * 16 + fn + (i & 3)
            assert (row, col) not in oc_cells
            oc_cells.add((row, col))

    assert leaders == set(range(8))
    assert len(sc_cells) == 16 * 32
    assert len(oc_cells) == 16 * 128


def _simulate_attend_nax_cpu(
    q: np.ndarray,             # (B, W, QH, D) f32
    kc: np.ndarray,            # (B, KH, CAP, D) f32
    vc: np.ndarray,            # (B, KH, CAP, D) f32
    kr: np.ndarray,            # (B, KH, W, D) f32
    vr: np.ndarray,            # (B, KH, W, D) f32
    sink: np.ndarray,          # (B, W, QH) f32
    gate: np.ndarray | None,   # (B, W, QH*D) f32
    *,
    rel: np.ndarray | None,          # (B, W, QH, RD) f32
    rel_basis: np.ndarray | None,    # (RD, EXTENT) or (EXTENT, RD) f32
    profiles: np.ndarray | None,     # (B, W, QH, EXTENT) f32
    rel_basis_t: bool,
    params: np.ndarray,              # (B, 4) [ctx_len, valid_count, newest, win]
    anc_masks: np.ndarray | None,    # (B, W) uint32
    depths: np.ndarray | None,       # (B, W) int32
    tree: bool,
    is_global: bool,
    apply_tau: bool,
    n_splits: int,
    log_floor: float = 512.0,
    log_alpha: float = 0.1,
) -> np.ndarray:
    """Bit-faithful Python/NumPy mirror of _NAX_ATTEND_CORE + DIRECT/SPLIT + MERGE."""
    bsz, w, qh, d = q.shape
    kh = kr.shape[1]
    group = qh // kh
    cap = kc.shape[2]
    bk = 32
    use_rel_onfly = rel is not None and rel_basis is not None
    extent = (
        (rel_basis.shape[0] if rel_basis_t else rel_basis.shape[1])
        if use_rel_onfly
        else profiles.shape[3]
    )
    log2e = np.float32(attend_nax.LOG2E)
    base_scale_log2 = np.float32((d ** -0.5) * attend_nax.LOG2E)

    direct = n_splits == 1
    part = np.full((bsz, n_splits, w, qh, d), np.nan, dtype=np.float32)
    ml = np.full((bsz, n_splits, w, qh, 2), np.nan, dtype=np.float32)
    out = np.zeros((bsz, w, qh * d), dtype=np.float32)

    def _bias(b: int, row: int, h: int, dist: int) -> np.float32:
        if 0 <= dist < extent:
            if use_rel_onfly:
                bv = rel_basis[dist, :] if rel_basis_t else rel_basis[:, dist]
                return np.float32(np.dot(rel[b, row, h], bv))
            return np.float32(profiles[b, row, h, dist])
        return np.float32(0.0)

    def _sigmoid(x: np.ndarray) -> np.ndarray:
        y = 1.0 / (1.0 + np.exp(np.abs(x)))
        return np.where(x < 0.0, y, 1.0 - y).astype(np.float32)

    for b in range(bsz):
        ctx_len, valid_in, newest, win = [int(v) for v in params[b, :4]]
        valid_count = max(0, min(ctx_len if is_global else valid_in, cap))
        for kv_head in range(kh):
            for sg in range(group):
                qhead = kv_head * group + sg
                # Stage Q[16, D] with zero-padded dead rows W..15.
                q16 = np.zeros((16, d), dtype=np.float32)
                q16[:w] = q[b, :, qhead, :]

                row_depth = np.zeros(16, dtype=np.int32)
                row_mask = np.zeros(16, dtype=np.uint32)
                qk_sc = np.full(16, base_scale_log2, dtype=np.float32)
                b_sc = np.full(16, log2e, dtype=np.float32)
                for r in range(w):
                    row_depth[r] = int(depths[b, r]) if tree else r
                    row_mask[r] = int(anc_masks[b, r]) if tree else 0
                    if apply_tau and is_global:
                        dd = float(ctx_len + int(row_depth[r]) + 1) / log_floor
                        tau = np.float32(1.0 + log_alpha * math.log(max(dd, 1.0)))
                        qk_sc[r] = np.float32(base_scale_log2 * tau)
                        b_sc[r] = np.float32(log2e * tau)

                for sp in range(n_splits):
                    m_run = np.full(16, -np.inf, dtype=np.float32)
                    den_run = np.zeros(16, dtype=np.float32)
                    oc = np.zeros((16, d), dtype=np.float32)
                    if sp == 0:
                        for r in range(w):
                            m_run[r] = np.float32(sink[b, r, qhead] * log2e)
                            den_run[r] = np.float32(1.0)

                    def _apply_tile(sc_tile: np.ndarray, v_tile: np.ndarray) -> None:
                        nonlocal m_run, den_run, oc
                        tmax = np.max(sc_tile, axis=1).astype(np.float32)
                        m_new = np.maximum(m_run, tmax).astype(np.float32)
                        with np.errstate(invalid="ignore"):
                            alpha = np.where(
                                np.isneginf(m_run),
                                0.0,
                                np.where(m_new == m_run, 1.0, np.exp2(m_run - m_new)),
                            ).astype(np.float32)
                            p = np.where(
                                np.isneginf(sc_tile), 0.0, np.exp2(sc_tile - m_new[:, None])
                            ).astype(np.float32)
                        oc = (oc * alpha[:, None] + p @ v_tile).astype(np.float32)
                        den_run = (den_run * alpha + np.sum(p, axis=1, dtype=np.float32)).astype(np.float32)
                        m_run = m_new

                    # 1. Committed segments (Segment 1 and Segment 2).
                    for phys_start, log_start, seg_len in attend_nax.split_segment_slices(
                        valid_count, newest, cap, sp, n_splits, is_global=is_global, bk=bk
                    ):
                        off = 0
                        while off < seg_len:
                            tlen = min(bk, seg_len - off)
                            k_tile = np.zeros((bk, d), dtype=np.float32)
                            v_tile = np.zeros((bk, d), dtype=np.float32)
                            k_tile[:tlen] = kc[b, kv_head, phys_start + off : phys_start + off + tlen]
                            v_tile[:tlen] = vc[b, kv_head, phys_start + off : phys_start + off + tlen]
                            raw_s = (q16 @ k_tile.T).astype(np.float32)
                            log_k0 = log_start + off

                            if attend_nax.is_plain_far_tile(
                                log_k0, tlen, valid_count, is_global=is_global, extent=extent, bk=bk
                            ):
                                sc_tile = (raw_s * qk_sc[:, None]).astype(np.float32)
                            else:
                                sc_tile = np.full((16, bk), -np.inf, dtype=np.float32)
                                for r in range(w):
                                    for kl in range(tlen):
                                        dist = (valid_count - (log_k0 + kl)) + int(row_depth[r])
                                        if is_global or (0 <= dist < win):
                                            bias = _bias(b, r, qhead, dist)
                                            sc_tile[r, kl] = np.float32(raw_s[r, kl] * qk_sc[r] + bias * b_sc[r])
                            _apply_tile(sc_tile, v_tile)
                            off += bk

                    # 2. Own / Tree rows on last split.
                    if sp == n_splits - 1:
                        k_tile = np.zeros((bk, d), dtype=np.float32)
                        v_tile = np.zeros((bk, d), dtype=np.float32)
                        k_tile[:w] = kr[b, kv_head, :w]
                        v_tile[:w] = vr[b, kv_head, :w]
                        raw_s = (q16 @ k_tile.T).astype(np.float32)
                        sc_tile = np.full((16, bk), -np.inf, dtype=np.float32)
                        for r in range(w):
                            for kc_idx in range(w):
                                if tree:
                                    vis = bool((int(row_mask[r]) >> kc_idx) & 1)
                                    dist = int(row_depth[r]) - int(depths[b, kc_idx])
                                    if vis and not is_global and not (0 <= dist < win):
                                        vis = False
                                else:
                                    dist = r - kc_idx
                                    vis = (dist >= 0) and (is_global or dist < win)
                                if vis:
                                    bias = _bias(b, r, qhead, dist)
                                    sc_tile[r, kc_idx] = np.float32(raw_s[r, kc_idx] * qk_sc[r] + bias * b_sc[r])
                        _apply_tile(sc_tile, v_tile)

                    if direct:
                        for r in range(w):
                            raw_o = (oc[r] / den_run[r]) if den_run[r] > 0.0 else np.zeros(d, dtype=np.float32)
                            if gate is not None:
                                g_slice = gate[b, r, qhead * d : (qhead + 1) * d]
                                raw_o = (raw_o * _sigmoid(g_slice)).astype(np.float32)
                            out[b, r, qhead * d : (qhead + 1) * d] = raw_o
                    else:
                        part[b, sp, :w, qhead, :] = oc[:w]
                        ml[b, sp, :w, qhead, 0] = m_run[:w]
                        ml[b, sp, :w, qhead, 1] = den_run[:w]

    if not direct:
        for b in range(bsz):
            for r in range(w):
                for h in range(qh):
                    ms = ml[b, :, r, h, 0]
                    ds = ml[b, :, r, h, 1]
                    big = np.float32(np.max(ms))
                    ws = np.where(np.isneginf(ms) | np.isneginf(big), 0.0, np.exp2(ms - big)).astype(np.float32)
                    denom = np.float32(np.sum(ds * ws, dtype=np.float32))
                    acc = np.sum(part[b, :, r, h, :] * ws[:, None], axis=0, dtype=np.float32)
                    raw_o = (acc / denom) if denom > 0.0 else np.zeros(d, dtype=np.float32)
                    if gate is not None:
                        g_slice = gate[b, r, h * d : (h + 1) * d]
                        raw_o = (raw_o * _sigmoid(g_slice)).astype(np.float32)
                    out[b, r, h * d : (h + 1) * d] = raw_o
    return out


@pytest.mark.parametrize(
    "w,is_global,tree,apply_tau,use_rel_onfly,rel_basis_t,ctx_len,cap,newest,n_splits,sink_boost",
    [
        # Sliding window: empty, unwrapped, wrapped, DIRECT=1 & split-K=8, tree & sequential
        (5, False, True, False, True, False, 0, 128, 0, 1, 0.0),
        (6, False, True, False, True, False, 90, 128, 89, 1, 0.0),
        (8, False, True, False, True, False, 500, 128, 43, 8, 0.0),      # Wrapped ring straddling splits!
        (6, False, False, False, True, True, 500, 128, 0, 8, 0.0),       # newest == 0 wrap, transposed basis!
        (10, False, True, False, False, False, 500, 128, 127, 8, 9.0),   # profiles path + sink dominated!
        # Global bank: empty, near-only, plain-far + near transition, APPLY_TAU=0/1, DIRECT & multi-split
        (5, True, True, False, True, False, 0, 256, 0, 1, 0.0),
        (6, True, True, True, True, False, 160, 256, 0, 1, 0.0),         # APPLY_TAU=1 + DIRECT=1!
        (8, True, True, False, True, False, 190, 256, 0, 8, 0.0),        # Plain far tiles + near tiles + tail!
        (12, True, True, True, False, False, 190, 256, 0, 8, 10.0),      # APPLY_TAU=1 + profiles + sink dominated!
        (16, True, False, False, True, True, 200, 256, 0, 8, 0.0),       # W=16 full NAX M-tile, sequential!
        (6, True, True, False, True, False, 25, 256, 0, 8, 0.0),         # Fewer keys than splits (empty splits!)
    ],
)
def test_attend_nax_cpu_math_matches_bridge_tree_relative_bias_under_1e5(
    w: int,
    is_global: bool,
    tree: bool,
    apply_tau: bool,
    use_rel_onfly: bool,
    rel_basis_t: bool,
    ctx_len: int,
    cap: int,
    newest: int,
    n_splits: int,
    sink_boost: float,
):
    """Exact CPU verification of NAX attention (sliding/global, tree/sequential, APPLY_TAU,
    on-the-fly rel_basis vs profiles, DIRECT vs split-K merge, NaN-poisoned out-of-range KV)
    against bridge.tree_relative_bias + FP64 softmax to < 1e-5."""
    rng = np.random.default_rng(
        8200 + w * 13 + int(is_global) * 7 + int(tree) * 5 + int(apply_tau) * 3 + ctx_len + newest + n_splits
    )
    qh, kh, d, rd, extent = 6, 2, 16, 8, 64
    win = 0 if is_global else cap
    valid_count = ctx_len if is_global else min(ctx_len, cap)

    # Branching tree for tree=True, linear chain for tree=False.
    if tree:
        parents = [-1] + [0 if i <= 2 else (i - 2 if i % 2 == 0 else 1) for i in range(1, w)]
    else:
        parents = [-1] + [i - 1 for i in range(1, w)]
    draft_tree = _make_tree(list(range(w)), parents)

    q = rng.normal(0.0, 0.4, size=(1, w, qh, d)).astype(np.float32)
    rel = rng.normal(0.0, 0.35, size=(1, w, qh, rd)).astype(np.float32)
    basis_native = rng.normal(0.0, 0.25, size=(rd, extent)).astype(np.float32)
    basis_in = basis_native.T.copy() if rel_basis_t else basis_native
    profiles = np.einsum("bwhr,re->bwhe", rel, basis_native).astype(np.float32)
    sink = (rng.normal(0.0, 0.5, size=(1, w, qh)) + sink_boost).astype(np.float32)
    gate = rng.normal(0.0, 1.4, size=(1, w, qh * d)).astype(np.float32)

    # Poison ALL unused KV cache slots with NaN to prove NAX segments NEVER read past valid_count!
    kc = np.full((1, kh, cap, d), np.nan, dtype=np.float32)
    vc = np.full((1, kh, cap, d), np.nan, dtype=np.float32)
    k_chrono = rng.normal(0.0, 0.4, size=(1, kh, valid_count, d)).astype(np.float32)
    v_chrono = rng.normal(0.0, 0.4, size=(1, kh, valid_count, d)).astype(np.float32)
    for j in range(valid_count):
        age = (valid_count - 1) - j
        phys = j if is_global else ((newest - age) % cap)
        kc[:, :, phys, :] = k_chrono[:, :, j, :]
        vc[:, :, phys, :] = v_chrono[:, :, j, :]

    kr = rng.normal(0.0, 0.4, size=(1, kh, w, d)).astype(np.float32)
    vr = rng.normal(0.0, 0.4, size=(1, kh, w, d)).astype(np.float32)

    params = np.array([[ctx_len, valid_count, newest, win]], dtype=np.uint32)
    anc_masks = draft_tree.ancestor_masks[None, :]
    depths = draft_tree.depths[None, :]

    got = _simulate_attend_nax_cpu(
        q, kc, vc, kr, vr, sink, gate,
        rel=rel if use_rel_onfly else None,
        rel_basis=basis_in if use_rel_onfly else None,
        profiles=None if use_rel_onfly else profiles,
        rel_basis_t=rel_basis_t,
        params=params,
        anc_masks=anc_masks,
        depths=depths,
        tree=tree,
        is_global=is_global,
        apply_tau=apply_tau,
        n_splits=n_splits,
    )
    assert np.all(np.isfinite(got)), "NaN leaked from uninitialized KV slots!"

    # Ground-truth reference using bridge.tree_relative_bias + FP64 softmax + gate!
    q_ref = q.astype(np.float64).copy()
    prof_ref = profiles.astype(np.float64).copy()
    if apply_tau and is_global:
        for r in range(w):
            dd = float(ctx_len + int(draft_tree.depths[r]) + 1) / 512.0
            tau = 1.0 + 0.1 * math.log(max(dd, 1.0))
            q_ref[0, r] *= tau
            prof_ref[0, r] *= tau

    bias_mx = tree_relative_bias(
        mx.array(prof_ref.astype(np.float32)),
        mx.array(sink),
        valid_count,
        draft_tree,
        win,
    )
    mx.eval(bias_mx)
    bias_np = np.asarray(bias_mx, dtype=np.float64)  # (1, qh, w, valid_count + w + 1)

    all_k = np.concatenate([k_chrono, kr, np.zeros((1, kh, 1, d), dtype=np.float32)], axis=2).astype(np.float64)
    all_v = np.concatenate([v_chrono, vr, np.zeros((1, kh, 1, d), dtype=np.float32)], axis=2).astype(np.float64)
    group = qh // kh
    scale = d ** -0.5
    ref_out = np.zeros((1, w, qh * d), dtype=np.float64)
    for h in range(qh):
        g = h // group
        scores = (q_ref[0, :, h, :] * scale) @ all_k[0, g].T + bias_np[0, h]
        m = np.max(scores, axis=-1, keepdims=True)
        ew = np.exp(scores - m)
        probs = ew / np.sum(ew, axis=-1, keepdims=True)
        raw = probs @ all_v[0, g]
        gv = 1.0 / (1.0 + np.exp(-gate[0, :, h * d : (h + 1) * d].astype(np.float64)))
        ref_out[0, :, h * d : (h + 1) * d] = raw * gv

    np.testing.assert_allclose(got.astype(np.float64), ref_out, atol=1e-5, rtol=1e-5)

    # Sibling invariance on branching trees: corrupting an unrelated sibling leaves other branches bit-identical!
    if tree and w >= 5:
        kr_mut = kr.copy()
        vr_mut = vr.copy()
        # Node 2 is a child of root 0; node 1 (and descendants of 1) do NOT see node 2!
        assert (int(draft_tree.ancestor_masks[1]) & (1 << 2)) == 0
        kr_mut[:, :, 2, :] = 123.0
        vr_mut[:, :, 2, :] = -88.0
        got_mut = _simulate_attend_nax_cpu(
            q, kc, vc, kr_mut, vr_mut, sink, gate,
            rel=rel if use_rel_onfly else None,
            rel_basis=basis_in if use_rel_onfly else None,
            profiles=None if use_rel_onfly else profiles,
            rel_basis_t=rel_basis_t,
            params=params,
            anc_masks=anc_masks,
            depths=depths,
            tree=tree,
            is_global=is_global,
            apply_tau=apply_tau,
            n_splits=n_splits,
        )
        np.testing.assert_array_equal(got[0, 1], got_mut[0, 1])


def test_attend_nax_multi_slot_grid_z_independence_cpu():
    """Verify multi-slot B=4 (different ctx_len/newest/trees per slot!) matches 4 independent B=1 runs."""
    rng = np.random.default_rng(9991)
    bsz, w, qh, kh, d, rd, extent, cap = 4, 6, 6, 2, 16, 8, 64, 128
    q = rng.normal(0.0, 0.35, size=(bsz, w, qh, d)).astype(np.float32)
    kc = rng.normal(0.0, 0.35, size=(bsz, kh, cap, d)).astype(np.float32)
    vc = rng.normal(0.0, 0.35, size=(bsz, kh, cap, d)).astype(np.float32)
    kr = rng.normal(0.0, 0.35, size=(bsz, kh, w, d)).astype(np.float32)
    vr = rng.normal(0.0, 0.35, size=(bsz, kh, w, d)).astype(np.float32)
    rel = rng.normal(0.0, 0.3, size=(bsz, w, qh, rd)).astype(np.float32)
    basis = rng.normal(0.0, 0.25, size=(rd, extent)).astype(np.float32)
    sink = rng.normal(0.0, 0.5, size=(bsz, w, qh)).astype(np.float32)
    gate = rng.normal(0.0, 1.0, size=(bsz, w, qh * d)).astype(np.float32)

    # 4 distinct slot states: empty, partial, wrapped at 17, wrapped at 127!
    params = np.array(
        [
            [0, 0, 0, cap],
            [50, 50, 49, cap],
            [300, cap, 17, cap],
            [900, cap, 127, cap],
        ],
        dtype=np.uint32,
    )
    trees = [
        _make_tree(list(range(w)), [-1, 0, 1, 2, 3, 4]),
        _make_tree(list(range(w)), [-1, 0, 0, 1, 1, 2]),
        _make_tree(list(range(w)), [-1, 0, 1, 0, 3, 4]),
        _make_tree(list(range(w)), [-1, 0, 0, 0, 1, 2]),
    ]
    anc_masks = np.stack([t.ancestor_masks for t in trees], axis=0)
    depths = np.stack([t.depths for t in trees], axis=0)

    batched = _simulate_attend_nax_cpu(
        q, kc, vc, kr, vr, sink, gate,
        rel=rel, rel_basis=basis, profiles=None, rel_basis_t=False,
        params=params, anc_masks=anc_masks, depths=depths,
        tree=True, is_global=False, apply_tau=False, n_splits=8,
    )
    for b in range(bsz):
        single = _simulate_attend_nax_cpu(
            q[b : b + 1], kc[b : b + 1], vc[b : b + 1], kr[b : b + 1], vr[b : b + 1],
            sink[b : b + 1], gate[b : b + 1],
            rel=rel[b : b + 1], rel_basis=basis, profiles=None, rel_basis_t=False,
            params=params[b : b + 1], anc_masks=anc_masks[b : b + 1], depths=depths[b : b + 1],
            tree=True, is_global=False, apply_tau=False, n_splits=8,
        )
        np.testing.assert_array_equal(batched[b : b + 1], single)


# ---------------------------------------------------------------------------
# 4. _REPLAY_BUCKETS, RCH Single-Pass Divisors, Routing & ReplaySite Tests
# ---------------------------------------------------------------------------


def test_replay_buckets_and_rch_single_pass_divisors_all_widths():
    """Verify expanded _REPLAY_BUCKETS = (4, 5, 6, 8, 10, 12, 16, 32) and _row_chunk(1..32)."""
    assert fv._REPLAY_BUCKETS == (4, 5, 6, 8, 10, 12, 16, 32)
    expected_buckets = {
        1: 4, 2: 4, 3: 4, 4: 4,
        5: 5,
        6: 6,
        7: 8, 8: 8,
        9: 10, 10: 10,
        11: 12, 12: 12,
        13: 16, 14: 16, 15: 16, 16: 16,
    }
    for r in range(1, 33):
        want = expected_buckets.get(r, 32)
        assert fv._replay_bucket(r) == want, f"_replay_bucket({r}) != {want}"

    # All rows <= 8 (including W=5, 6, 7) MUST use 1 single weight-read pass (chunk == rows)!
    for r in range(1, 9):
        rch = fv._row_chunk(r)
        assert rch == r, f"W={r} must use RCH={r} (1 weight pass), got {rch}"
        assert r % rch == 0 and (r + rch - 1) // rch == 1

    # Exact minimal-pass divisors for wider replay buckets!
    assert fv._row_chunk(10) == 5 and 10 % 5 == 0
    assert fv._row_chunk(12) == 6 and 12 % 6 == 0
    assert fv._row_chunk(14) == 7 and 14 % 7 == 0
    assert fv._row_chunk(16) == 8 and 16 % 8 == 0
    assert fv._row_chunk(24) == 8 and 24 % 8 == 0
    assert fv._row_chunk(32) == 8 and 32 % 8 == 0

    # Every W in 1..32 satisfies 1 <= RCH <= 8 and achieves the exact minimal pass count ceil(W/8)!
    for r in range(1, 33):
        rch = fv._row_chunk(r)
        assert 1 <= rch <= 8
        assert (r + rch - 1) // rch == (r + 7) // 8


@pytest.mark.parametrize("rows,want_rch", [(5, 5), (6, 6), (7, 7), (8, 8), (10, 5), (12, 6), (16, 8)])
def test_stage_a_and_c_mock_gpu_dispatch_eliminates_w5_w6_cliff(monkeypatch, rows: int, want_rch: int):
    """Both tree_project_fast (Stage A) and tree_attn_output_fast (Stage C) pass RCH=5,6,7,8,5,6,8."""
    class _WeakLayer(SimpleNamespace):
        pass

    d, qh, kh, hd, rd = 256, 4, 2, 32, 8
    gn, kn = qh * hd, kh * hd
    conv0 = SimpleNamespace(weight=mx.ones((kn, 4), dtype=mx.float32).T, dynamic=None, size=4)
    conv1 = SimpleNamespace(weight=mx.ones((kn, 4), dtype=mx.float32).T, dynamic=None, size=4)
    layer = _WeakLayer(
        cfg={
            "qk_l2_clip_threshold": 10.0,
            "rel_l2_clip_threshold": 10.0,
            "use_value_norm_no_gamma": True,
            "log_scaling_n_floor": 512,
            "log_scaling_alpha": 0.1,
        },
        sliding=True,
        eps=1e-6,
        q=mx.ones((qh * hd, d), dtype=mx.bfloat16),
        r=mx.ones((qh * rd, d), dtype=mx.bfloat16),
        gate=mx.ones((gn, d), dtype=mx.bfloat16),
        k=mx.ones((kn, d), dtype=mx.bfloat16),
        v=mx.ones((kn, d), dtype=mx.bfloat16),
        sink=mx.ones((qh, d), dtype=mx.bfloat16),
        q_scale=mx.ones((qh, hd), dtype=mx.bfloat16),
        r_scale=mx.ones((qh, rd), dtype=mx.bfloat16),
        convs=[conv0, conv1],
    )

    calls_a: list[dict] = []
    calls_c: list[dict] = []

    def _fake_a(**kw):
        calls_a.append(kw)
        return [mx.zeros(s, dtype=dt) for s, dt in zip(kw["output_shapes"], kw["output_dtypes"])]

    def _fake_c(**kw):
        calls_c.append(kw)
        return [mx.zeros(s, dtype=dt) for s, dt in zip(kw["output_shapes"], kw["output_dtypes"])]

    monkeypatch.setattr(fv, "_gpu_ready", lambda _um: True)
    monkeypatch.setattr(fv, "_tree_project_kernel", lambda: _fake_a)
    monkeypatch.setattr(fv, "_tree_attn_output_kernel", lambda: _fake_c)

    tree = _make_tree(list(range(rows)), [-1] + [0] * (rows - 1))
    hist_idx = fv.tree_conv_hist_indices(tree, 4)
    depths_mx = mx.array(tree.depths, dtype=mx.int32)
    pos_u32 = mx.array(64, dtype=mx.uint32)

    res_a = fv.tree_project_fast(
        layer, mx.zeros((rows, 1, d), dtype=mx.bfloat16), None, None, hist_idx, depths_mx, pos_u32, use_metal=True
    )
    assert res_a is not None
    assert dict(calls_a[-1]["template"])["RCH"] == want_rch

    hg = mx.zeros((1, rows, 128), dtype=mx.bfloat16)
    wo = mx.zeros((32, 128), dtype=mx.bfloat16)
    cw = mx.zeros((4, 32), dtype=mx.float32)
    x = mx.zeros((1, rows, 32), dtype=mx.bfloat16)
    fv.tree_attn_output_fast(hg, wo, cw, None, x, tree, hist_idx=hist_idx, boundary=False, use_metal=True)
    assert dict(calls_c[-1]["template"])["RCH"] == want_rch


def test_attend_nax_split_k_bands_env_switch_and_m1_m4_fallback(monkeypatch):
    """Verify fixed split-K bands (1, 8, 16, 32, 64), MTPLX_INKLING_ATTEND_NAX=0 kill-switch,
    and automatic M1-M4 fallback when nax_available() is False."""
    assert attend_nax.window_n_splits(0) == 1
    assert attend_nax.window_n_splits(256) == 1
    assert attend_nax.window_n_splits(257) == 8
    assert attend_nax.window_n_splits(1024) == 8

    # <=40c Macs keep the original (1, 8, 16, 32, 64) split-K schedule untouched.
    assert attend_nax.global_n_splits(0, cores=40) == 1
    assert attend_nax.global_n_splits(255, cores=40) == 1
    assert attend_nax.global_n_splits(256, cores=40) == 8
    assert attend_nax.global_n_splits(2048, cores=40) == 8
    assert attend_nax.global_n_splits(4096, cores=40) == 8
    assert attend_nax.global_n_splits(4097, cores=40) == 16
    assert attend_nax.global_n_splits(8192, cores=40) == 16
    assert attend_nax.global_n_splits(8193, cores=40) == 32
    assert attend_nax.global_n_splits(16384, cores=40) == 32
    assert attend_nax.global_n_splits(32768, cores=40) == 32
    assert attend_nax.global_n_splits(32769, cores=40) == 64
    assert attend_nax.global_n_splits(150000, cores=40) == 64
    assert attend_nax.global_n_splits(200000, cores=40) == 64

    # >=65c dual-die GPUs (80c M5 Ultra) use expanded (1, 8, 32, 64, 96, 128) schedule.
    assert attend_nax.SPLIT_BANDS_80C == (1, 8, 16, 32, 64, 96, 128)
    assert attend_nax.global_n_splits(0, cores=80) == 1
    assert attend_nax.global_n_splits(255, cores=80) == 1
    assert attend_nax.global_n_splits(256, cores=80) == 8
    assert attend_nax.global_n_splits(2048, cores=80) == 8
    assert attend_nax.global_n_splits(2049, cores=80) == 32
    assert attend_nax.global_n_splits(8192, cores=80) == 32
    assert attend_nax.global_n_splits(8193, cores=80) == 64
    assert attend_nax.global_n_splits(32768, cores=80) == 64
    assert attend_nax.global_n_splits(32769, cores=80) == 96
    assert attend_nax.global_n_splits(131072, cores=80) == 96
    assert attend_nax.global_n_splits(131073, cores=80) == 128
    assert attend_nax.global_n_splits(200000, cores=80) == 128
    assert attend_nax.global_n_splits(16384) == attend_nax.global_n_splits(
        16384, cores=attend_nax._gpu_core_count()
    )

    # Default env ON, kill-switch OFF.
    monkeypatch.delenv(attend_nax.ENV_SWITCH, raising=False)
    assert attend_nax.enabled() is True
    for off in ("0", "off", "false", "no"):
        monkeypatch.setenv(attend_nax.ENV_SWITCH, off)
        assert attend_nax.enabled() is False
        assert attend_nax.available() is False

    # On CPU (default here), available() is False even with env=1.
    monkeypatch.setenv(attend_nax.ENV_SWITCH, "1")
    assert attend_nax.available() is False

    # Simulate M1-M4 (nax_available=False) vs M5 (nax_available=True) on GPU.
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(attend_nax, "nax_available", lambda: False)
    assert attend_nax.available() is False
    assert fv.long_global_tiled_from() == fv.LONG_GLOBAL_TILED_FROM

    monkeypatch.setattr(attend_nax, "nax_available", lambda: True)
    assert attend_nax.available() is True
    assert fv.long_global_tiled_from() == 0
    assert fv.long_global_tiled_enabled() is True

    monkeypatch.setenv(attend_nax.ENV_SWITCH, "0")
    assert attend_nax.available() is False


def test_attend_py_and_fast_verify_nax_routing_and_replaysite_recordability(monkeypatch):
    """Verify both attend.py and fast_verify.py route W=2..16 across sliding & global (0..200K+)
    through attend_nax with zero host scalars baked into ReplaySite graphs, skipping profiles()."""
    calls: list[tuple[str, dict]] = []

    def _fake(tag: str):
        def _run(**kw):
            calls.append((tag, kw))
            return [mx.zeros(s, dtype=dt) for s, dt in zip(kw["output_shapes"], kw["output_dtypes"])]
        return _run

    monkeypatch.setattr(attend_nax, "available", lambda: True)
    monkeypatch.setattr(attend_nax, "_attend_nax_direct_kernel", lambda: _fake("nax_direct"))
    monkeypatch.setattr(attend_nax, "_attend_nax_split_kernel", lambda: _fake("nax_split"))
    monkeypatch.setattr(attend_nax, "_attend_nax_merge_kernel", lambda: _fake("nax_merge"))
    monkeypatch.setattr(fv, "_gpu_ready", lambda _um: True)

    # Ensure profiles() is NEVER invoked when NAX handles on-the-fly rel + rel_basis!
    def _boom_profiles(*_a, **_kw):
        raise AssertionError("profiles() must NOT be called when attend_nax on-the-fly bias is active")

    monkeypatch.setattr(fast_attend, "profiles", _boom_profiles)

    qh, kh, hd, rd, ext = 24, 8, 128, 16, 1024
    basis = mx.zeros((rd, ext), dtype=mx.bfloat16)

    # 1. attend.py: W=6 sliding (1024 ring) + global (16K bank) with array count/newest/pos (ReplaySite-safe!).
    w = 6
    q = mx.zeros((1, w, qh, hd), dtype=mx.bfloat16)
    rel = mx.zeros((1, w, qh, rd), dtype=mx.bfloat16)
    sink = mx.zeros((1, w, qh), dtype=mx.bfloat16)
    gate = mx.zeros((1, w, qh * hd), dtype=mx.bfloat16)
    kr = mx.zeros((1, kh, w, hd), dtype=mx.bfloat16)
    vr = mx.zeros((1, kh, w, hd), dtype=mx.bfloat16)
    kc_win = mx.broadcast_to(mx.zeros((1, kh, 1, hd), dtype=mx.bfloat16), (1, kh, 1024, hd))
    vc_win = mx.broadcast_to(mx.zeros((1, kh, 1, hd), dtype=mx.bfloat16), (1, kh, 1024, hd))
    kc_16k = mx.broadcast_to(mx.zeros((1, kh, 1, hd), dtype=mx.bfloat16), (1, kh, 16384, hd))
    vc_16k = mx.broadcast_to(mx.zeros((1, kh, 1, hd), dtype=mx.bfloat16), (1, kh, 16384, hd))

    pos_a = mx.array([1500], dtype=mx.uint32)
    cnt_a = mx.array([1024], dtype=mx.uint32)
    nw_a = mx.array([475], dtype=mx.uint32)
    out_win = fast_attend.attend(
        q, rel, sink, gate, kr, vr, kc_win, vc_win, cnt_a, nw_a, pos_a, basis, window=True
    )
    assert tuple(out_win.shape) == (1, w, qh * hd)
    assert [c[0] for c in calls] == ["nax_split", "nax_merge"]
    t_win = dict(calls[0][1]["template"])
    assert t_win["TREE"] is False and t_win["GLOBAL"] is False and t_win["USE_REL_ONFLY"] is True
    assert t_win["PACKED_PARAMS"] is False and t_win["NSPLITS"] == 8
    # Exact input array identities preserved (zero concat/cast launches in ReplaySite graph!).
    assert calls[0][1]["inputs"][11] is pos_a
    assert calls[0][1]["inputs"][12] is cnt_a
    assert calls[0][1]["inputs"][13] is nw_a

    # attend.py 16K global -> 32 splits -> 256 TGs!
    calls.clear()
    pos_16k = mx.array([16384], dtype=mx.uint32)
    out_16k = fast_attend.attend(
        q, rel, sink, gate, kr, vr, kc_16k, vc_16k, pos_16k, pos_16k, pos_16k, basis, window=False
    )
    assert tuple(out_16k.shape) == (1, w, qh * hd)
    assert [c[0] for c in calls] == ["nax_split", "nax_merge"]
    t_16k = dict(calls[0][1]["template"])
    assert t_16k["GLOBAL"] is True and t_16k["NSPLITS"] == 32 and t_16k["APPLY_TAU"] is False
    assert calls[0][1]["grid"] == (96 * 32, kh, 1)
    assert calls[0][1]["threadgroup"] == (96, 1, 1)

    # attend.py short global (<256) with int count -> DIRECT=1 single launch!
    calls.clear()
    out_short = fast_attend.attend(
        q, rel, sink, gate, kr, vr, kc_win, vc_win, 100, 0, 100, basis, window=False
    )
    assert tuple(out_short.shape) == (1, w, qh * hd)
    assert [c[0] for c in calls] == ["nax_direct"]
    assert dict(calls[0][1]["template"])["NSPLITS"] == 1

    # 2. fast_verify.tree_rel_attend_fast: W=5/6/8/16 across sliding & 16K/150K global!
    tree6 = _make_tree(list(range(w)), [-1, 0, 1, 0, 3, 4])
    anc6 = mx.array(tree6.ancestor_masks, dtype=mx.uint32)
    dep6 = mx.array(tree6.depths, dtype=mx.int32)

    # 16K global tree -> NAX 32 splits, profiles=None, exact params_mx identity preserved!
    calls.clear()
    p16k = mx.array([16384, 16384, 0, 0, 32], dtype=mx.uint32)
    out_t16k = fv.tree_rel_attend_fast(
        q, kc_16k, vc_16k, kr, vr, None, sink, tree6,
        ctx_len=16384, valid_count=16384, newest=0, window=0,
        gate_logits=gate, rel=rel, rel_basis=basis,
        anc_masks_mx=anc6, depths_mx=dep6, params_mx=p16k,
        use_metal=True,
    )
    assert tuple(out_t16k.shape) == (1, w, qh * hd)
    assert [c[0] for c in calls] == ["nax_split", "nax_merge"]
    assert calls[0][1]["inputs"][10] is p16k
    assert calls[0][1]["inputs"][8] is anc6
    assert calls[0][1]["inputs"][9] is dep6
    assert dict(calls[0][1]["template"])["TREE"] is True
    assert dict(calls[0][1]["template"])["NSPLITS"] == 32
    assert dict(calls[0][1]["template"])["USE_REL_ONFLY"] is True

    # 150K global tree -> NAX 64 splits (grid invariant across 32769..200000+!)
    kc_160k = mx.broadcast_to(mx.zeros((1, kh, 1, hd), dtype=mx.bfloat16), (1, kh, 163840, hd))
    vc_160k = mx.broadcast_to(mx.zeros((1, kh, 1, hd), dtype=mx.bfloat16), (1, kh, 163840, hd))
    sigs_150k: set[tuple] = set()
    for ctx_n in (40000, 150000, 163840):
        calls.clear()
        p_n = mx.array([ctx_n, ctx_n, 0, 0, 64], dtype=mx.uint32)
        fv.tree_rel_attend_fast(
            q, kc_160k, vc_160k, kr, vr, None, sink, tree6,
            ctx_len=ctx_n, valid_count=ctx_n, newest=0, window=0,
            gate_logits=gate, rel=rel, rel_basis=basis,
            anc_masks_mx=anc6, depths_mx=dep6, params_mx=p_n,
            use_metal=True,
        )
        assert [c[0] for c in calls] == ["nax_split", "nax_merge"]
        sigs_150k.add((
            calls[0][1]["grid"], calls[0][1]["threadgroup"],
            tuple(calls[0][1]["output_shapes"]), tuple(calls[0][1]["template"]),
            calls[1][1]["grid"], calls[1][1]["threadgroup"],
            tuple(calls[1][1]["output_shapes"]), tuple(calls[1][1]["template"]),
        ))
    assert len(sigs_150k) == 1

    # 3. Multi-slot grid.z = B=4 dispatch check!
    calls.clear()
    bsz = 4
    q4 = mx.zeros((bsz, w, qh, hd), dtype=mx.bfloat16)
    kc4 = mx.broadcast_to(mx.zeros((1, kh, 1, hd), dtype=mx.bfloat16), (bsz, kh, 1024, hd))
    vc4 = mx.broadcast_to(mx.zeros((1, kh, 1, hd), dtype=mx.bfloat16), (bsz, kh, 1024, hd))
    kr4 = mx.zeros((bsz, kh, w, hd), dtype=mx.bfloat16)
    vr4 = mx.zeros((bsz, kh, w, hd), dtype=mx.bfloat16)
    rel4 = mx.zeros((bsz, w, qh, rd), dtype=mx.bfloat16)
    sink4 = mx.zeros((bsz, w, qh), dtype=mx.bfloat16)
    gate4 = mx.zeros((bsz, w, qh * hd), dtype=mx.bfloat16)
    params4 = mx.array([[100, 100, 99, 1024], [500, 500, 499, 1024], [2000, 1024, 17, 1024], [5000, 1024, 999, 1024]], dtype=mx.uint32)
    out4 = attend_nax.attend_nax_multi_slot(
        q4, kc4, vc4, kr4, vr4, sink4, params4,
        rel=rel4, rel_basis=basis, gate_logits=gate4,
        tree=False, global_visit=False, max_hist=1024,
    )
    assert tuple(out4.shape) == (bsz, w, qh * hd)
    assert [c[0] for c in calls] == ["nax_split", "nax_merge"]
    assert calls[0][1]["grid"] == (96 * 8, kh, bsz)
    assert calls[1][1]["grid"] == (hd * qh, w, bsz)

    # 4. FastTreeVerifier ReplaySite geometry uses fixed NAX bands & zero non_recordable!
    seen_geoms: list[tuple] = []
    seen_splits: list[tuple[int | None, int | None]] = []

    class _MockSite:
        last_decline = ""
        counters = {"native": 0}

        def declined(self):
            return False

        def plan(self, geometry, **_kw):
            seen_geoms.append(geometry)
            return False

    fake_glob_kv = SimpleNamespace(keys=kc_160k, values=vc_160k, _idx=0)
    fake_win_kv = SimpleNamespace(keys=kc_win, values=vc_win, _idx=17)
    fake_model = SimpleNamespace(
        visit_order=[0, 1],
        capture_ids=(1,),
        config={"sconv_kernel_size": 4},
        layers=[SimpleNamespace(sliding=True), SimpleNamespace(sliding=False)],
    )
    fake_rt = SimpleNamespace(model=fake_model, trunk_entries=4, fast=None)
    setattr(fake_rt, fv._ATTRIBUTE, _MockSite())

    monkeypatch.setattr(fv, "_replay_ready", lambda _um: True)
    monkeypatch.setattr(fv.engine_runtime, "mode", lambda: "1")
    monkeypatch.setattr(fv.engine_site, "identity", lambda _rt: "mock_id")

    for ctx_n in (40000, 150000, 160000):
        class _FakeState:
            def __init__(self, _m, _c):
                self.length = ctx_n
                self.window = 1024
                self.local = [True, False]
                self.cache = [fake_win_kv, None, fake_glob_kv, None]
                self.pos = mx.array(ctx_n, dtype=mx.uint32)

            def prepare(self):
                pass

        monkeypatch.setattr(fv, "DecodeState", _FakeState)
        monkeypatch.setattr(
            fv.engine_site,
            "state_inputs",
            lambda st: (st, [st.pos, mx.array(0, mx.uint32), mx.array(0, mx.uint32), fake_win_kv.keys]),
        )

        def _fake_body(_m, ids, *_a, n_splits_win=None, n_splits_glob=None, **_kw):
            seen_splits.append((n_splits_win, n_splits_glob))
            ww = int(ids.shape[0])
            return mx.zeros((1, ww, 16), dtype=mx.float32), [mx.zeros((1, ww, 8), dtype=mx.float32)], []

        monkeypatch.setattr(fv, "_run_verify_body", _fake_body)
        verifier = fv.FastTreeVerifier(fake_rt)
        verifier.verify_decode_state(tree6, [fake_win_kv, None, fake_glob_kv, None], use_metal=True)

    # W=6 maps directly to bucket 6 (no padding to 8!), n_splits_win=8, n_splits_glob=64, 1 constant geometry!
    assert seen_splits == [(8, 64), (8, 64), (8, 64)]
    assert len(set(seen_geoms)) == 1
    assert seen_geoms[0][0] == 6 and seen_geoms[0][1] == 8 and seen_geoms[0][2] == 64 and seen_geoms[0][-1] == "nax"
