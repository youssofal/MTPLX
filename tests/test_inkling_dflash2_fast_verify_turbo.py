"""CPU-only unit, numerical-simulation, and offline Metal 3.1 compiler tests for
FastTreeVerifier turbo kernels (W5-1):
  - Fused Stage A (`mtplx_inkling_tree_project`)
  - Fused Stage C (`mtplx_inkling_tree_attn_output`)
  - Turbocharged split-K tree relative attention (`n_splits=32` window, `16..128` global,
    64-bit vectorized KV loads, `fast::exp`, 2-key far-key pipelining, cooperative merge)
  - Realistic low-cardinality `warm()` calibration tokens.

Never runs GPU/model workloads (`MLX_DEFAULT_DEVICE=cpu` + offline `xcrun -sdk macosx metal`).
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
from mtplx.models.inkling.dflash2.bridge import tree_short_conv
from mtplx.models.inkling.dflash2.tree import DraftTree
from mtplx.models.inkling.precision import AffineWeight


@pytest.fixture(autouse=True)
def _force_cpu():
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


# ---------------------------------------------------------------------------
# 1. Offline Metal 3.1 Compilation of ALL 9 Shaders Across All Template Variants
# ---------------------------------------------------------------------------


def test_all_fast_verify_metal_shaders_compile_offline_metal31():
    """Compile every shader in fast_verify_metal_sources_for_syntax_check() with -std=metal3.1 -Wall -Werror."""
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun not available")

    sources = fv.fast_verify_metal_sources_for_syntax_check()
    expected_keys = {
        "tree_short_conv",
        "tree_heads_prep",
        "tree_project",
        "tree_rel_attend_single",
        "tree_rel_attend_split_partials",
        "tree_rel_attend_split_merge",
        "tree_attn_output",
        "tree_moe_combine_conv",
        "tree_compact_kv_conv",
    }
    assert set(sources.keys()) == expected_keys

    preamble = "#include <metal_stdlib>\nusing namespace metal;\nusing bfloat16_t = bfloat;\n"

    def _tp_tmpl(
        t16: str,
        *,
        sq: str = "bfloat16_t",
        sr: str = "bfloat16_t",
        wq_t: str = "bfloat16_t",
        w: int = 8,
        ns: int = 1,
        stage: bool = False,
        global_v: bool = False,
        taps: int = 0,
        rch: int = 8,
        threads: int = 512,
        grows: int = 128,
        has_tail: bool = True,
        form: int = 0,
        conv_cm: bool = True,
        bits: int = 16,
        affine: bool = False,
        affsum: bool = False,
        tspread: bool = False,
        vnorm: bool = True,
    ) -> str:
        return (
            f"using T16 = {t16}; using SQ = {sq}; using SR = {sr}; using WQ = {wq_t}; "
            f"constant constexpr int W = {w}; constant constexpr int NS = {ns}; "
            f"constant constexpr bool STAGE = {'true' if stage else 'false'}; "
            f"constant constexpr bool GLOBAL = {'true' if global_v else 'false'}; "
            f"constant constexpr int D = 2304; constant constexpr int QH = 24; "
            f"constant constexpr int HD = 128; constant constexpr int RD = 16; "
            f"constant constexpr int KH = 8; constant constexpr int KN = 1024; "
            f"constant constexpr int GN = 3072; constant constexpr int GROWS = {grows}; "
            f"constant constexpr int TAPS = {taps}; constant constexpr int RCH = {rch}; "
            f"constant constexpr int THREADS = {threads}; "
            f"constant constexpr bool HAS_TAIL = {'true' if has_tail else 'false'}; "
            f"constant constexpr int FORM = {form}; "
            f"constant constexpr bool CONV_CM = {'true' if conv_cm else 'false'}; "
            f"constant constexpr int QB = {bits}; constant constexpr int QG = 64; "
            f"constant constexpr int RB = {bits}; constant constexpr int RG = 64; "
            f"constant constexpr int GB = {bits}; constant constexpr int GG = 64; "
            f"constant constexpr int KB = {bits}; constant constexpr int KG = 64; "
            f"constant constexpr int VB = {bits}; constant constexpr int VG = 64; "
            f"constant constexpr int QSO = 0; constant constexpr int RSO = 0; "
            f"constant constexpr int GSO = 0; constant constexpr int KSO = 0; "
            f"constant constexpr int VSO = 0; "
            f"constant constexpr bool AFFINE = {'true' if affine else 'false'}; "
            f"constant constexpr bool AFFSUM = {'true' if affsum else 'false'}; "
            f"constant constexpr bool TSPREAD = {'true' if tspread else 'false'}; "
            f"constant constexpr bool VNORM = {'true' if vnorm else 'false'}; "
            f"constant constexpr uint QK_CLIP = 0x41200000u; constant constexpr uint REL_CLIP = 0x41200000u; "
            f"constant constexpr uint CLIP_EPS = 0x358637bdu; constant constexpr uint NORM_EPS = 0x358637bdu; "
            f"constant constexpr uint DIVISOR = 0x400f5c29u; constant constexpr uint LOG_FLOOR = 0x44000000u; "
            f"constant constexpr uint LOG_ALPHA = 0x3dcccccd;"
        )

    specs = {
        "tree_short_conv": [
            ("bf16_static", "using T = bfloat16_t; using U = bfloat16_t; constant constexpr int SIZE = 4; constant constexpr int HEADS = 1; constant constexpr bool DYNAMIC = false; constant constexpr bool HAS_PREV = true; constant constexpr bool OUT_RESIDUAL = true; constant constexpr bool HAS_ADD = true; constant constexpr bool WRITE_HIST = false; constant constexpr int FORM = 0; constant constexpr uint DIVISOR = 0x400f5c29u;"),
            ("bf16_dynamic", "using T = bfloat16_t; using U = bfloat16_t; constant constexpr int SIZE = 4; constant constexpr int HEADS = 8; constant constexpr bool DYNAMIC = true; constant constexpr bool HAS_PREV = true; constant constexpr bool OUT_RESIDUAL = false; constant constexpr bool HAS_ADD = false; constant constexpr bool WRITE_HIST = true; constant constexpr int FORM = 1; constant constexpr uint DIVISOR = 0x40400000u;"),
        ],
        "tree_heads_prep": [
            ("bf16_global", "using T = bfloat16_t; using SQ = bfloat16_t; using SR = bfloat16_t; constant constexpr int QH = 24; constant constexpr int KH = 8; constant constexpr int HD = 128; constant constexpr int RD = 16; constant constexpr bool GLOBAL = true; constant constexpr bool VNORM = true; constant constexpr uint QK_CLIP = 0x41200000u; constant constexpr uint REL_CLIP = 0x41200000u; constant constexpr uint CLIP_EPS = 0x358637bdu; constant constexpr uint NORM_EPS = 0x358637bdu; constant constexpr uint LOG_FLOOR = 0x44000000u; constant constexpr uint LOG_ALPHA = 0x3dcccccd;"),
        ],
        "tree_project": [
            ("bf16_win_w4_stage", _tp_tmpl("bfloat16_t", w=4, ns=1, stage=True, rch=4, threads=512, grows=128)),
            ("bf16_win_w16_t512", _tp_tmpl("bfloat16_t", w=16, ns=3, stage=False, rch=8, threads=512, grows=128)),
            ("bf16_glob_w12_tspread", _tp_tmpl("bfloat16_t", w=12, ns=3, stage=False, global_v=True, taps=4, rch=8, threads=512, grows=128, conv_cm=False, tspread=True)),
            ("fp16_glob_w8_t256", _tp_tmpl("half", sq="half", sr="float", wq_t="half", w=8, ns=3, stage=False, global_v=True, taps=4, rch=8, threads=256, grows=64, conv_cm=False, tspread=True, has_tail=False, vnorm=False)),
            ("bf16_aff4_win_w4", _tp_tmpl("bfloat16_t", wq_t="uint32_t", w=4, ns=1, stage=True, rch=4, threads=512, grows=128, bits=4, affine=True, affsum=True, form=1)),
            ("bf16_aff8_glob_w16", _tp_tmpl("bfloat16_t", wq_t="uint32_t", w=16, ns=3, stage=False, global_v=True, taps=4, rch=8, threads=256, grows=64, conv_cm=False, bits=8, affine=True, affsum=False, tspread=False)),
        ],
        "tree_rel_attend_single": [
            ("bf16_win_hd128_rg8", "using T = bfloat16_t; constant constexpr int QH = 24; constant constexpr int GROUP = 3; constant constexpr int HD = 128; constant constexpr int EXTENT = 1024; constant constexpr bool WINDOW = true; constant constexpr bool HAS_GATE = true; constant constexpr int RG = 8; constant constexpr uint SCALE = 0x3db504f3u;"),
            ("fp16_glob_hd128_rg4", "using T = half; constant constexpr int QH = 24; constant constexpr int GROUP = 3; constant constexpr int HD = 128; constant constexpr int EXTENT = 1024; constant constexpr bool WINDOW = false; constant constexpr bool HAS_GATE = false; constant constexpr int RG = 4; constant constexpr uint SCALE = 0x3db504f3u;"),
            ("f32_win_hd64_rg4", "using T = float; constant constexpr int QH = 8; constant constexpr int GROUP = 2; constant constexpr int HD = 64; constant constexpr int EXTENT = 256; constant constexpr bool WINDOW = true; constant constexpr bool HAS_GATE = true; constant constexpr int RG = 4; constant constexpr uint SCALE = 0x3e000000u;"),
            ("bf16_glob_hd256_rg4", "using T = bfloat16_t; constant constexpr int QH = 8; constant constexpr int GROUP = 2; constant constexpr int HD = 256; constant constexpr int EXTENT = 1024; constant constexpr bool WINDOW = false; constant constexpr bool HAS_GATE = true; constant constexpr int RG = 4; constant constexpr uint SCALE = 0x3d800000u;"),
        ],
        "tree_rel_attend_split_partials": [
            ("bf16_glob_hd128_rg8", "using T = bfloat16_t; constant constexpr int QH = 24; constant constexpr int GROUP = 3; constant constexpr int HD = 128; constant constexpr int EXTENT = 1024; constant constexpr bool WINDOW = false; constant constexpr int RG = 8; constant constexpr int NG = 2; constant constexpr int NSPLITS = 16; constant constexpr uint SCALE = 0x3db504f3u;"),
            ("bf16_win_hd128_rg8", "using T = bfloat16_t; constant constexpr int QH = 24; constant constexpr int GROUP = 3; constant constexpr int HD = 128; constant constexpr int EXTENT = 1024; constant constexpr bool WINDOW = true; constant constexpr int RG = 8; constant constexpr int NG = 1; constant constexpr int NSPLITS = 32; constant constexpr uint SCALE = 0x3db504f3u;"),
            ("fp16_win_hd128_rg6", "using T = half; constant constexpr int QH = 24; constant constexpr int GROUP = 3; constant constexpr int HD = 128; constant constexpr int EXTENT = 1024; constant constexpr bool WINDOW = true; constant constexpr int RG = 6; constant constexpr int NG = 2; constant constexpr int NSPLITS = 32; constant constexpr uint SCALE = 0x3db504f3u;"),
            ("f32_glob_hd64_rg4", "using T = float; constant constexpr int QH = 8; constant constexpr int GROUP = 2; constant constexpr int HD = 64; constant constexpr int EXTENT = 256; constant constexpr bool WINDOW = false; constant constexpr int RG = 4; constant constexpr int NG = 1; constant constexpr int NSPLITS = 64; constant constexpr uint SCALE = 0x3e000000u;"),
            ("bf16_glob_hd256_rg4", "using T = bfloat16_t; constant constexpr int QH = 8; constant constexpr int GROUP = 2; constant constexpr int HD = 256; constant constexpr int EXTENT = 1024; constant constexpr bool WINDOW = false; constant constexpr int RG = 4; constant constexpr int NG = 1; constant constexpr int NSPLITS = 128; constant constexpr uint SCALE = 0x3d800000u;"),
        ],
        "tree_rel_attend_split_merge": [
            ("bf16_gated_hd128", "using T = bfloat16_t; constant constexpr int QH = 24; constant constexpr int HD = 128; constant constexpr int NSPLITS = 32; constant constexpr bool HAS_GATE = true;"),
            ("fp16_nogate_hd128", "using T = half; constant constexpr int QH = 24; constant constexpr int HD = 128; constant constexpr int NSPLITS = 16; constant constexpr bool HAS_GATE = false;"),
            ("f32_gated_hd64", "using T = float; constant constexpr int QH = 8; constant constexpr int HD = 64; constant constexpr int NSPLITS = 128; constant constexpr bool HAS_GATE = true;"),
            ("bf16_gated_hd256", "using T = bfloat16_t; constant constexpr int QH = 8; constant constexpr int HD = 256; constant constexpr int NSPLITS = 256; constant constexpr bool HAS_GATE = true;"),
        ],
        "tree_attn_output": [
            ("bf16_w4_r4_res", "using T = bfloat16_t; constant constexpr int W = 4; constant constexpr int RCH = 4; constant constexpr bool BOUNDARY = false; constant constexpr bool HAS_TAIL = true; constant constexpr int FORM = 0; constant constexpr uint DIVISOR = 0x400f5c29u;"),
            ("bf16_w12_r8_bnd", "using T = bfloat16_t; constant constexpr int W = 12; constant constexpr int RCH = 8; constant constexpr bool BOUNDARY = true; constant constexpr bool HAS_TAIL = true; constant constexpr int FORM = 0; constant constexpr uint DIVISOR = 0x400f5c29u;"),
            ("bf16_w16_r8_fma", "using T = bfloat16_t; constant constexpr int W = 16; constant constexpr int RCH = 8; constant constexpr bool BOUNDARY = false; constant constexpr bool HAS_TAIL = true; constant constexpr int FORM = 1; constant constexpr uint DIVISOR = 0x400f5c29u;"),
            ("fp16_w8_r8_notail", "using T = half; constant constexpr int W = 8; constant constexpr int RCH = 8; constant constexpr bool BOUNDARY = false; constant constexpr bool HAS_TAIL = false; constant constexpr int FORM = 0; constant constexpr uint DIVISOR = 0x400f5c29u;"),
            ("f32_w32_r8_bnd", "using T = float; constant constexpr int W = 32; constant constexpr int RCH = 8; constant constexpr bool BOUNDARY = true; constant constexpr bool HAS_TAIL = true; constant constexpr int FORM = 0; constant constexpr uint DIVISOR = 0x400f5c29u;"),
        ],
        "tree_moe_combine_conv": [
            ("bf16_fp4", "using T = bfloat16_t; constant constexpr int MAX_W = 32; constant constexpr int HIDDEN = 2304; constant constexpr int TOP_K = 8; constant constexpr bool FP4 = true; constant constexpr int CONV_FORM = 0; constant constexpr uint DIVISOR = 0x400f5c29u;"),
        ],
        "tree_compact_kv_conv": [
            ("bf16_compact", "using T = bfloat16_t; constant constexpr int KH = 8; constant constexpr int HD = 128; constant constexpr int KEEP = 3; constant constexpr int W0 = 1024; constant constexpr int W1 = 1024; constant constexpr int W2 = 2304; constant constexpr int W3 = 2304;"),
        ],
    }

    sigs = {
        "tree_short_conv": """kernel void k_main(
            const device T* x [[buffer(0)]], const device float* prev [[buffer(1)]],
            const device float* weight [[buffer(2)]], const device T* change [[buffer(3)]],
            const device int* hist_idx [[buffer(4)]], const device T* add [[buffer(5)]],
            device U* out [[buffer(6)]], device float* hist [[buffer(7)]],
            constant const int* x_shape [[buffer(8)]], constant const int64_t* x_strides [[buffer(9)]],
            constant const int64_t* prev_strides [[buffer(10)]], constant const int64_t* weight_strides [[buffer(11)]],
            constant const int64_t* change_strides [[buffer(12)]], constant const int64_t* hist_idx_strides [[buffer(13)]],
            constant const int64_t* add_strides [[buffer(14)]],
            uint3 thread_position_in_grid [[thread_position_in_grid]]) {""",
        "tree_heads_prep": """kernel void k_main(
            const device T* q_in [[buffer(0)]], const device T* r_in [[buffer(1)]],
            const device T* k_in [[buffer(2)]], const device T* v_in [[buffer(3)]],
            const device SQ* q_scale [[buffer(4)]], const device SR* r_scale [[buffer(5)]],
            const device int* depths [[buffer(6)]], const device uint* pos [[buffer(7)]],
            device T* q_out [[buffer(8)]], device T* rel_out [[buffer(9)]],
            device T* k_out [[buffer(10)]], device T* v_out [[buffer(11)]],
            constant const int* q_in_shape [[buffer(12)]], constant const int64_t* q_in_strides [[buffer(13)]],
            constant const int64_t* r_in_strides [[buffer(14)]], constant const int64_t* k_in_strides [[buffer(15)]],
            constant const int64_t* v_in_strides [[buffer(16)]], constant const int64_t* q_scale_strides [[buffer(17)]],
            constant const int64_t* r_scale_strides [[buffer(18)]], constant const int64_t* depths_strides [[buffer(19)]],
            uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {""",
        "tree_project": """kernel void k_main(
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
            uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]) {""",
        "tree_rel_attend_single": """kernel void k_main(
            const device T* q [[buffer(0)]], const device T* kc [[buffer(1)]],
            const device T* vc [[buffer(2)]], const device T* kr [[buffer(3)]],
            const device T* vr [[buffer(4)]], const device T* prof [[buffer(5)]],
            const device T* sink [[buffer(6)]], const device T* gate [[buffer(7)]],
            const device uint* anc_masks [[buffer(8)]], const device int* depths [[buffer(9)]],
            const device uint* params [[buffer(10)]], device T* out [[buffer(11)]],
            constant const int* q_shape [[buffer(12)]], constant const int64_t* q_strides [[buffer(13)]],
            constant const int* kc_shape [[buffer(14)]], constant const int64_t* kc_strides [[buffer(15)]],
            constant const int64_t* vc_strides [[buffer(16)]], constant const int64_t* kr_strides [[buffer(17)]],
            constant const int64_t* vr_strides [[buffer(18)]], constant const int64_t* prof_strides [[buffer(19)]],
            constant const int64_t* sink_strides [[buffer(20)]], constant const int64_t* gate_strides [[buffer(21)]],
            uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
            uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {""",
        "tree_rel_attend_split_partials": """kernel void k_main(
            const device T* q [[buffer(0)]], const device T* kc [[buffer(1)]],
            const device T* vc [[buffer(2)]], const device T* kr [[buffer(3)]],
            const device T* vr [[buffer(4)]], const device T* prof [[buffer(5)]],
            const device uint* anc_masks [[buffer(6)]], const device int* depths [[buffer(7)]],
            const device uint* params [[buffer(8)]], device float* po [[buffer(9)]],
            device float* pm [[buffer(10)]], device float* pl [[buffer(11)]],
            constant const int* q_shape [[buffer(12)]], constant const int64_t* q_strides [[buffer(13)]],
            constant const int* kc_shape [[buffer(14)]], constant const int64_t* kc_strides [[buffer(15)]],
            constant const int64_t* vc_strides [[buffer(16)]], constant const int64_t* kr_strides [[buffer(17)]],
            constant const int64_t* vr_strides [[buffer(18)]], constant const int64_t* prof_strides [[buffer(19)]],
            uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
            uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {""",
        "tree_rel_attend_split_merge": """kernel void k_main(
            const device float* po [[buffer(0)]], const device float* pm [[buffer(1)]],
            const device float* pl [[buffer(2)]], const device T* sink [[buffer(3)]],
            const device T* gate [[buffer(4)]], const device uint* params [[buffer(5)]],
            device T* out [[buffer(6)]], constant const int64_t* sink_strides [[buffer(7)]],
            constant const int64_t* gate_strides [[buffer(8)]],
            uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {""",
        "tree_attn_output": """kernel void k_main(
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
            uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {""",
        "tree_moe_combine_conv": """kernel void k_main(
            const device float* raw [[buffer(0)]], const device float* mid_outer [[buffer(1)]],
            const device uint* experts [[buffer(2)]], const device float* prob [[buffer(3)]],
            const device float* expert_outer [[buffer(4)]], const device float* conv_w [[buffer(5)]],
            const device float* tail [[buffer(6)]], const device float* partial [[buffer(7)]],
            const device int* hist_idx [[buffer(8)]], device T* out [[buffer(9)]],
            device float* taps [[buffer(10)]], constant const int* partial_shape [[buffer(11)]],
            constant const int64_t* partial_strides [[buffer(12)]], constant const int64_t* tail_strides [[buffer(13)]],
            constant const int64_t* conv_w_strides [[buffer(14)]], constant const int64_t* hist_idx_strides [[buffer(15)]],
            uint3 thread_position_in_grid [[thread_position_in_grid]]) {""",
        "tree_compact_kv_conv": """kernel void k_main(
            const device T* k_rows [[buffer(0)]], const device T* v_rows [[buffer(1)]],
            const device float* t0 [[buffer(2)]], const device float* t1 [[buffer(3)]],
            const device float* t2 [[buffer(4)]], const device float* t3 [[buffer(5)]],
            const device float* p0 [[buffer(6)]], const device float* p1 [[buffer(7)]],
            const device float* p2 [[buffer(8)]], const device float* p3 [[buffer(9)]],
            const device int* path_rows [[buffer(10)]], const device uint* dims [[buffer(11)]],
            device T* sel_k [[buffer(12)]], device T* sel_v [[buffer(13)]],
            device float* o0 [[buffer(14)]], device float* o1 [[buffer(15)]],
            device float* o2 [[buffer(16)]], device float* o3 [[buffer(17)]],
            uint3 thread_position_in_grid [[thread_position_in_grid]]) {""",
    }

    with tempfile.TemporaryDirectory() as td:
        for name, (hdr, body) in sources.items():
            for variant, tmpl in specs[name]:
                code = f"{preamble}\n{tmpl}\n{hdr}\n{sigs[name]}\n{body}\n}}\n"
                src_path = Path(td) / f"{name}_{variant}.metal"
                air_path = Path(td) / f"{name}_{variant}.air"
                src_path.write_text(code)
                res = subprocess.run(
                    [
                        "xcrun", "-sdk", "macosx", "metal",
                        "-std=metal3.1", "-Wall", "-Werror",
                        "-c", str(src_path), "-o", str(air_path),
                    ],
                    capture_output=True,
                    text=True,
                )
                assert res.returncode == 0, f"Metal compile failed for {name}:{variant}:\n{res.stderr}"
                assert air_path.exists() and air_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# 2. Split-K Bucketing & Grid Dispatch Tests (Window=32, Global=16/32/64/128)
# ---------------------------------------------------------------------------


def test_turbo_split_k_bucketing_and_dispatch_grids(monkeypatch):
    # Window split-K: 1 below 256, 32 at >= 256 (256 TGs for W<=8 across 40 cores!)
    assert fv._window_n_splits(0) == 1
    assert fv._window_n_splits(255) == 1
    assert fv._window_n_splits(256) == 32
    assert fv._window_n_splits(1024) == 32

    # Global split-K: <256 -> 1, <=2048 -> 16, <=8192 -> 32, <=32768 -> 64, >32768 -> 128
    assert fv._global_n_splits(0) == 1
    assert fv._global_n_splits(255) == 1
    assert fv._global_n_splits(256) == 16
    assert fv._global_n_splits(2048) == 16
    assert fv._global_n_splits(2049) == 32
    assert fv._global_n_splits(8192) == 32
    assert fv._global_n_splits(8193) == 64
    assert fv._global_n_splits(16384) == 64
    assert fv._global_n_splits(32768) == 64
    assert fv._global_n_splits(32769) == 128
    assert fv._global_n_splits(150000) == 128
    assert fv._global_n_splits(200000) == 128

    # Verify Metal source uses fast::exp, 64-bit vectorized loads, cooperative merge, and exact ctz.
    sources = fv.fast_verify_metal_sources_for_syntax_check()
    hdr_att, src_sp = sources["tree_rel_attend_split_partials"]
    _, src_mg = sources["tree_rel_attend_split_merge"]
    assert "metal::fast::exp" in hdr_att
    assert "metal::exp(" not in hdr_att
    assert "metal::fast::exp" in src_mg
    assert "metal::exp(" not in src_mg
    assert "tree_load_vec" in src_sp
    assert "tree_softmax_take2" in src_sp
    assert "metal::ctz(rem_mask)" in src_sp
    assert "tg_w[MAX_TG_SPLITS]" in src_mg

    # Pure-CPU mock dispatch checking 32-split window and 128-split 150K global grids.
    calls: list[tuple[str, dict]] = []

    def _fake(tag: str):
        def _run(**kw):
            calls.append((tag, kw))
            return [mx.zeros(s, dtype=d) for s, d in zip(kw["output_shapes"], kw["output_dtypes"])]
        return _run

    monkeypatch.setattr(fv, "_gpu_ready", lambda _um: True)
    monkeypatch.setattr(fv, "_tree_rel_attend_single_kernel", lambda: _fake("single"))
    monkeypatch.setattr(fv, "_tree_rel_attend_split_partials_kernel", lambda: _fake("partials"))
    monkeypatch.setattr(fv, "_tree_rel_attend_split_merge_kernel", lambda: _fake("merge"))

    w, qh, kh, hd, ext = 8, 24, 8, 128, 1024
    tree = _make_tree(list(range(w)), [-1] + [0] * (w - 1))
    q = mx.zeros((1, w, qh, hd), dtype=mx.bfloat16)
    kc = mx.zeros((1, kh, 32, hd), dtype=mx.bfloat16)
    vc = mx.zeros((1, kh, 32, hd), dtype=mx.bfloat16)
    kr = mx.zeros((1, kh, w, hd), dtype=mx.bfloat16)
    vr = mx.zeros((1, kh, w, hd), dtype=mx.bfloat16)
    prof = mx.zeros((1, w, qh, ext), dtype=mx.bfloat16)
    sink = mx.zeros((1, w, qh), dtype=mx.bfloat16)
    gate = mx.zeros((1, w, qh * hd), dtype=mx.bfloat16)

    # Window >= 256 -> 32 splits -> 32 * 1 * 256 grid.x, 8 grid.y
    fv.tree_rel_attend_fast(
        q, kc, vc, kr, vr, prof, sink, tree,
        ctx_len=2048, valid_count=1024, newest=17, window=1024,
        gate_logits=gate, use_metal=True,
    )
    assert [c[0] for c in calls] == ["partials", "merge"]
    assert calls[0][1]["grid"] == (32 * 1 * (32 * 8), kh, 1)
    assert calls[0][1]["threadgroup"] == (32 * 8, 1, 1)
    assert calls[1][1]["grid"] == (hd * qh, w, 1)
    assert calls[1][1]["threadgroup"] == (hd, 1, 1)

    # Global 150K -> 128 splits
    calls.clear()
    fv.tree_rel_attend_fast(
        q, kc, vc, kr, vr, prof, sink, tree,
        ctx_len=150000, valid_count=150000, newest=0, window=0,
        gate_logits=gate, use_metal=True,
    )
    assert [c[0] for c in calls] == ["partials", "merge"]
    assert calls[0][1]["grid"] == (128 * 1 * (32 * 8), kh, 1)
    assert calls[0][1]["output_shapes"] == [(w * qh * 128 * hd,), (w * qh * 128,), (w * qh * 128,)]


# ---------------------------------------------------------------------------
# 3. Fused Stage A (`tree_project_fast`) & Stage C (`tree_attn_output_fast`) Tests
# ---------------------------------------------------------------------------


class _WeakNamespace(SimpleNamespace):
    """Weak-referenceable SimpleNamespace (mirrors real Inkling Layer modules)."""


def _make_mock_stage_a_layer(*, sliding: bool, dtype=mx.bfloat16, affine_bits: int | None = None):
    d, qh, kh, hd, rd = 256, 4, 2, 32, 8
    gn = qh * hd
    kn = kh * hd

    def _w(rows: int, cols: int):
        arr = mx.ones((rows, cols), dtype=dtype)
        if affine_bits is not None:
            codes, scales, biases = mx.quantize(arr, group_size=64, bits=affine_bits)
            return AffineWeight(codes, scales, biases, bits=affine_bits, group_size=64)
        return arr

    if sliding:
        conv0 = SimpleNamespace(weight=mx.ones((kn, 4), dtype=mx.float32).T, dynamic=None, size=4)
        conv1 = SimpleNamespace(weight=mx.ones((kn, 4), dtype=mx.float32).T, dynamic=None, size=4)
    else:
        conv0 = SimpleNamespace(weight=mx.ones((4, kn), dtype=mx.float32), dynamic=mx.ones((kh * 4, d), dtype=dtype), size=4)
        conv1 = SimpleNamespace(weight=mx.ones((4, kn), dtype=mx.float32), dynamic=mx.ones((kh * 4, d), dtype=dtype), size=4)

    return _WeakNamespace(
        cfg={
            "qk_l2_clip_threshold": 10.0,
            "rel_l2_clip_threshold": 10.0,
            "use_value_norm_no_gamma": True,
            "log_scaling_n_floor": 512,
            "log_scaling_alpha": 0.1,
            "attn_res_normalize_values": True,
        },
        sliding=sliding,
        eps=1e-6,
        q=_w(qh * hd, d),
        r=_w(qh * rd, d),
        gate=_w(gn, d),
        k=_w(kn, d),
        v=_w(kn, d),
        sink=mx.ones((qh, d), dtype=dtype),
        q_scale=mx.ones((qh, hd), dtype=dtype),
        r_scale=mx.ones((qh, rd), dtype=dtype),
        convs=[conv0, conv1],
        attn_query=None if sliding else mx.ones((3, d), dtype=mx.float32),
        mlp_query=mx.ones((1, d), dtype=mx.float32),
        qkv_norm=[mx.ones((d,), dtype=dtype)] * (1 if sliding else 3),
        controllers=[],
    )


@pytest.mark.parametrize("rows", [4, 8, 12, 16, 32])
@pytest.mark.parametrize("sliding", [True, False])
def test_tree_project_fast_mock_dispatch_and_refusal_retry(monkeypatch, rows: int, sliding: bool):
    """Verify tree_project_fast dispatches 1-launch Stage A (27 buffers <= 31), handles W=4..32
    RCH/STAGE/TSPREAD settings, retries 512->256 on GroupRefused, and returns None on CPU."""
    layer = _make_mock_stage_a_layer(sliding=sliding, dtype=mx.bfloat16)
    ns = 1 if sliding else 3
    sources = mx.zeros((rows, ns, 256), dtype=mx.bfloat16)
    k_tail = mx.zeros((1, 3, 64), dtype=mx.float32)
    v_tail = mx.zeros((1, 3, 64), dtype=mx.float32)
    tree = _make_tree(list(range(rows)), [-1] + [0] * (rows - 1))
    hist_idx = fv.tree_conv_hist_indices(tree, 4)
    depths_mx = mx.array(tree.depths, dtype=mx.int32)
    pos_u32 = mx.array(100, dtype=mx.uint32)

    # On CPU (default): returns None cleanly (falls back to CPU path).
    assert fv.tree_project_fast(layer, sources, k_tail, v_tail, hist_idx, depths_mx, pos_u32, use_metal=True) is None

    # Mock GPU dispatch verifying exact buffer count (19 inputs + 8 outputs = 27 <= 31), RCH, and retry.
    calls: list[dict] = []

    def _fake_tp(**kw):
        calls.append(kw)
        tg = kw["threadgroup"][0]
        if tg == 512 and rows == 16 and not sliding:
            raise launch_limits.GroupRefused("mtplx_inkling_tree_project", 512, 256, "test")
        return [mx.zeros(s, dtype=d) for s, d in zip(kw["output_shapes"], kw["output_dtypes"])]

    monkeypatch.setattr(fv, "_gpu_ready", lambda _um: True)
    monkeypatch.setattr(fv, "_tree_project_kernel", lambda: _fake_tp)

    res = fv.tree_project_fast(layer, sources, k_tail, v_tail, hist_idx, depths_mx, pos_u32, use_metal=True)
    assert res is not None
    assert len(res) == 8
    q_o, rel_o, sink_o, gate_o, kr_o, vr_o, kt_o, vt_o = res
    assert tuple(q_o.shape) == (1, rows, 4, 32)
    assert tuple(rel_o.shape) == (1, rows, 4, 8)
    assert tuple(sink_o.shape) == (1, rows, 4)
    assert tuple(gate_o.shape) == (1, rows, 128)
    assert tuple(kr_o.shape) == (1, 2, rows, 32)
    assert tuple(vr_o.shape) == (1, 2, rows, 32)
    assert tuple(kt_o.shape) == (1, rows, 64) and kt_o.dtype == mx.float32
    assert tuple(vt_o.shape) == (1, rows, 64) and vt_o.dtype == mx.float32

    last = calls[-1]
    assert len(last["inputs"]) == 19 and len(last["output_shapes"]) == 8
    assert len(last["inputs"]) + len(last["output_shapes"]) == 27 <= 31
    tmap = dict(last["template"])
    assert tmap["W"] == rows
    expected_rch = rows if (rows <= 4 or rows == 8) else (8 if rows % 8 == 0 else (4 if rows % 4 == 0 else 8))
    assert tmap["RCH"] == expected_rch
    assert tmap["GLOBAL"] is (not sliding)
    assert tmap["TAPS"] == (0 if sliding else 4)
    assert tmap["CONV_CM"] is sliding
    assert tmap["AFFINE"] is False
    if rows == 16 and not sliding:
        # Verified automatic 512 -> 256 retry on GroupRefused!
        assert [c["threadgroup"][0] for c in calls] == [512, 256]
    else:
        assert last["threadgroup"] == (512, 1, 1)

    # Layer 0 (attn_query is None, sliding=True) is now enabled for fast_read Stage A!
    if sliding:
        assert fv._can_use_fast_read_stage_a(layer, [], mx.bfloat16, None, True) is True


def test_tree_project_fast_affine_8bit_dispatch(monkeypatch):
    """Verify tree_project_fast accepts supported 8-bit AffineWeight matrices and populates AFFINE/sb."""
    layer = _make_mock_stage_a_layer(sliding=True, dtype=mx.bfloat16, affine_bits=8)
    rows = 8
    sources = mx.zeros((rows, 1, 256), dtype=mx.bfloat16)
    tree = _make_tree(list(range(rows)), [-1] + [0] * (rows - 1))
    hist_idx = fv.tree_conv_hist_indices(tree, 4)
    depths_mx = mx.array(tree.depths, dtype=mx.int32)
    pos_u32 = mx.array(64, dtype=mx.uint32)

    calls: list[dict] = []

    def _fake_tp(**kw):
        calls.append(kw)
        return [mx.zeros(s, dtype=d) for s, d in zip(kw["output_shapes"], kw["output_dtypes"])]

    monkeypatch.setattr(fv, "_gpu_ready", lambda _um: True)
    monkeypatch.setattr(fv, "_tree_project_kernel", lambda: _fake_tp)

    res = fv.tree_project_fast(layer, sources, None, None, hist_idx, depths_mx, pos_u32, use_metal=True)
    assert res is not None
    tmap = dict(calls[0]["template"])
    assert tmap["AFFINE"] is True
    assert tmap["QB"] == 8 and tmap["KB"] == 8 and tmap["VB"] == 8
    assert tmap["HAS_TAIL"] is False


@pytest.mark.parametrize("rows", [4, 8, 12, 16, 32])
@pytest.mark.parametrize("boundary", [False, True])
def test_tree_attn_output_fast_cpu_parity_and_mock_gpu_dispatch(monkeypatch, rows: int, boundary: bool):
    """Verify tree_attn_output_fast matches exact CPU reference on branching trees AND dispatches
    1-launch chunked Metal kernel on GPU with exact fallback on AffineWeight / GroupRefused."""
    rng = np.random.default_rng(900 + rows + int(boundary))
    in_dim, out_dim = 128, 32
    parents = [-1] + [0 if i <= 3 else (i - 2 if i % 2 == 0 else 0) for i in range(1, rows)]
    tree = _make_tree([10 + i for i in range(rows)], parents)
    hist_idx = fv.tree_conv_hist_indices(tree, 4)

    hg = mx.array(rng.standard_normal((1, rows, in_dim)).astype(np.float32) * 0.2)
    wo = mx.array(rng.standard_normal((out_dim, in_dim)).astype(np.float32) * 0.2)
    cw = mx.array(rng.standard_normal((4, out_dim)).astype(np.float32) * 0.1)
    tail = mx.array(rng.standard_normal((1, 3, out_dim)).astype(np.float32) * 0.2)
    x = mx.array(rng.standard_normal((1, rows, out_dim)).astype(np.float32) * 0.2)

    # 1. Exact CPU fallback parity vs reference linear + tree_short_conv.
    part_fast, taps_fast = fv.tree_attn_output_fast(
        hg, wo, cw, tail, x, tree, hist_idx=hist_idx, boundary=boundary, use_metal=False
    )
    attn_ref = hg @ wo.T
    part_ref, hist_ref = tree_short_conv(
        attn_ref, tail, cw, tree, add=None if boundary else x, out_dtype=mx.float32
    )
    mx.eval(part_fast, taps_fast, part_ref, hist_ref)
    assert float(mx.max(mx.abs(part_fast - part_ref)).item()) < 1e-5
    assert float(mx.max(mx.abs(taps_fast - attn_ref)).item()) < 1e-5

    # 2. Pure-CPU mock GPU dispatch verifying RCH=min(W, 8), 128-thread TG, and fallback on GroupRefused.
    calls: list[dict] = []

    def _fake_out(**kw):
        calls.append(kw)
        return [mx.zeros(s, dtype=d) for s, d in zip(kw["output_shapes"], kw["output_dtypes"])]

    monkeypatch.setattr(fv, "_gpu_ready", lambda _um: True)
    monkeypatch.setattr(fv, "_tree_attn_output_kernel", lambda: _fake_out)

    part_m, taps_m = fv.tree_attn_output_fast(
        hg.astype(mx.bfloat16), wo.astype(mx.bfloat16), cw, tail, x.astype(mx.bfloat16),
        tree, hist_idx=hist_idx, boundary=boundary, use_metal=True,
    )
    assert len(calls) == 1
    assert tuple(part_m.shape) == (1, rows, out_dim) and part_m.dtype == mx.float32
    assert tuple(taps_m.shape) == (1, rows, out_dim) and taps_m.dtype == mx.float32
    assert calls[0]["grid"] == ((out_dim // 16) * 128, 1, 1)
    assert calls[0]["threadgroup"] == (128, 1, 1)
    tmap = dict(calls[0]["template"])
    assert tmap["W"] == rows
    expected_rch = rows if (rows <= 4 or rows == 8) else (8 if rows % 8 == 0 else (4 if rows % 4 == 0 else 8))
    assert tmap["RCH"] == expected_rch
    assert tmap["BOUNDARY"] is boundary
    assert tmap["HAS_TAIL"] is True

    # 3. GroupRefused falls back cleanly to stock_linear + tree_short_conv_fast!
    def _refuse(**_kw):
        raise launch_limits.GroupRefused("mtplx_inkling_tree_attn_output", 128, 64, "test")

    monkeypatch.setattr(fv, "_tree_attn_output_kernel", lambda: _refuse)
    monkeypatch.setattr(fv, "_tree_short_conv_kernel", lambda: _refuse)
    part_fb, taps_fb = fv.tree_attn_output_fast(
        hg, wo, cw, tail, x, tree, hist_idx=hist_idx, boundary=boundary, use_metal=True
    )
    mx.eval(part_fb, taps_fb)
    assert float(mx.max(mx.abs(part_fb - part_ref)).item()) < 1e-5
    assert float(mx.max(mx.abs(taps_fb - attn_ref)).item()) < 1e-5


# ---------------------------------------------------------------------------
# 4. Numerical Exactness Simulations of New Metal Algorithms on CPU
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ctx_len,win,newest,n_splits", [
    (64, 16, 9, 8),
    (1024, 1024, 517, 32),
    (3000, 1024, 0, 32),
    (3000, 1024, 1023, 32),
    (2048, 0, 0, 16),
    (5000, 0, 0, 32),
    (1200, 0, 0, 128),  # n_keys > n_splits with both far and near keys
    (40, 0, 0, 128),    # n_keys < n_splits (empty splits -> -INFINITY!)
])
def test_turbo_attention_math_simulation_exact_vs_reference(ctx_len: int, win: int, newest: int, n_splits: int):
    """Prove single-exp tree_softmax_take, 2-key far-key tree_softmax_take2, hoisted p_lo,
    incremental wrapped-ring slot, and cooperative split-merge match exact FP64 softmax!"""
    rng = np.random.default_rng(1234 + ctx_len + win + newest + n_splits)
    hd = 8
    extent = 64 if win == 0 else min(1024, max(win, 64))
    window_mode = win > 0
    cap = win if window_mode else ctx_len
    valid_cnt = min(ctx_len, win) if window_mode else ctx_len
    depth_r = 3

    kc = rng.normal(0.0, 0.35, size=(cap, hd)).astype(np.float32)
    vc = rng.normal(0.0, 0.35, size=(cap, hd)).astype(np.float32)
    kr = rng.normal(0.0, 0.35, size=(4, hd)).astype(np.float32)
    vr = rng.normal(0.0, 0.35, size=(4, hd)).astype(np.float32)
    q = rng.normal(0.0, 0.35, size=(hd,)).astype(np.float32)
    prof = rng.normal(0.0, 0.25, size=(extent,)).astype(np.float32)
    sink = np.float32(0.21)
    # Branching ancestor path: rows [0, 2, 3] with depths [0, 1, 2, 3] (row 1 is masked sibling!)
    mask_r = 0b1101
    depths = [0, 1, 2, 3]

    # Ground truth FP64 reference softmax over exact visible keys + sink.
    ref_logits: list[float] = []
    ref_vals: list[np.ndarray] = []
    n_keys = valid_cnt if window_mode else ctx_len
    for p in range(n_keys):
        if window_mode:
            age = (valid_cnt - 1) - p
            dist = (age + 1) + depth_r
            if dist >= win:
                continue
            slot = newest - age
            if slot < 0:
                slot += cap
        else:
            slot = p
            dist = (ctx_len - p) + depth_r
        b = float(prof[dist]) if dist < extent else 0.0
        ref_logits.append(float(np.dot(q.astype(np.float64), kc[slot].astype(np.float64))) + b)
        ref_vals.append(vc[slot].astype(np.float64))
    for j in range(4):
        if (mask_r >> j) & 1:
            dist = depth_r - depths[j]
            if window_mode and (dist < 0 or dist >= win):
                continue
            b = float(prof[dist]) if 0 <= dist < extent else 0.0
            ref_logits.append(float(np.dot(q.astype(np.float64), kr[j].astype(np.float64))) + b)
            ref_vals.append(vr[j].astype(np.float64))
    ref_logits.append(float(sink))
    ref_vals.append(np.zeros(hd, dtype=np.float64))
    lg = np.array(ref_logits, dtype=np.float64)
    w_ref = np.exp(lg - np.max(lg))
    w_ref /= np.sum(w_ref)
    out_ref = np.sum(w_ref[:, None] * np.stack(ref_vals, axis=0), axis=0)

    # Simulate the EXACT turbo split-K partials + cooperative merge algorithm in FP32.
    def _take1(m_run, l_run, acc, logit, vv):
        if logit <= m_run:
            if np.isneginf(m_run):
                return m_run, l_run, acc
            w = np.float32(math.exp(float(np.float32(logit - m_run))))
            return m_run, np.float32(l_run + w), (acc + w * vv).astype(np.float32)
        keep = np.float32(0.0) if np.isneginf(m_run) else np.float32(math.exp(float(np.float32(m_run - logit))))
        return np.float32(logit), np.float32(l_run * keep + np.float32(1.0)), (acc * keep + vv).astype(np.float32)

    def _take2(m_run, l_run, acc, l0, v0, l1, v1):
        m_pair = np.float32(max(float(l0), float(l1)))
        if m_pair <= m_run:
            if np.isneginf(m_run):
                return m_run, l_run, acc
            w0 = np.float32(math.exp(float(np.float32(l0 - m_run))))
            w1 = np.float32(math.exp(float(np.float32(l1 - m_run))))
            return m_run, np.float32(l_run + (w0 + w1)), (acc + w0 * v0 + w1 * v1).astype(np.float32)
        keep = np.float32(0.0) if np.isneginf(m_run) else np.float32(math.exp(float(np.float32(m_run - m_pair))))
        w0 = np.float32(1.0) if l0 == m_pair else np.float32(math.exp(float(np.float32(l0 - m_pair))))
        w1 = np.float32(1.0) if l1 == m_pair else np.float32(math.exp(float(np.float32(l1 - m_pair))))
        return m_pair, np.float32(l_run * keep + (w0 + w1)), (acc * keep + w0 * v0 + w1 * v1).astype(np.float32)

    chunk = (n_keys + n_splits - 1) // n_splits
    pm = np.full(n_splits, -np.inf, dtype=np.float32)
    pl = np.zeros(n_splits, dtype=np.float32)
    po = np.zeros((n_splits, hd), dtype=np.float32)

    for sp in range(n_splits):
        m_run = np.float32(-np.inf)
        l_run = np.float32(0.0)
        acc = np.zeros(hd, dtype=np.float32)
        p_beg = sp * chunk
        p_end = min(p_beg + chunk, n_keys)
        if window_mode:
            p_lo = max(p_beg, valid_cnt + depth_r - win + 1)
            if p_lo < p_end:
                age0 = (valid_cnt - 1) - p_lo
                dist = (age0 + 1) + depth_r
                slot = newest - age0
                if slot < 0:
                    slot += cap
                for _p in range(p_lo, p_end):
                    b = prof[dist] if dist < extent else np.float32(0.0)
                    logit = np.float32(np.dot(q, kc[slot]) + b)
                    m_run, l_run, acc = _take1(m_run, l_run, acc, logit, vc[slot])
                    slot += 1
                    if slot == cap:
                        slot = 0
                    dist -= 1
        elif p_beg < p_end:
            p_bias_beg = ctx_len + depth_r - extent + 1
            p_far_end = min(p_end, max(p_beg, p_bias_beg))
            p = p_beg
            while p + 1 < p_far_end:
                l0 = np.float32(np.dot(q, kc[p]))
                l1 = np.float32(np.dot(q, kc[p + 1]))
                m_run, l_run, acc = _take2(m_run, l_run, acc, l0, vc[p], l1, vc[p + 1])
                p += 2
            while p < p_far_end:
                logit = np.float32(np.dot(q, kc[p]))
                m_run, l_run, acc = _take1(m_run, l_run, acc, logit, vc[p])
                p += 1
            while p < p_end:
                dist = (ctx_len - p) + depth_r
                assert 0 <= dist < extent
                logit = np.float32(np.dot(q, kc[p]) + prof[dist])
                m_run, l_run, acc = _take1(m_run, l_run, acc, logit, vc[p])
                p += 1
        if sp == n_splits - 1:
            rem = mask_r
            while rem:
                lsb = rem & -rem
                j = lsb.bit_length() - 1
                rem ^= lsb
                dist = depth_r - depths[j]
                if window_mode and (dist < 0 or dist >= win):
                    continue
                b = prof[dist] if 0 <= dist < extent else np.float32(0.0)
                logit = np.float32(np.dot(q, kr[j]) + b)
                m_run, l_run, acc = _take1(m_run, l_run, acc, logit, vr[j])
        pm[sp] = m_run
        pl[sp] = l_run
        po[sp] = acc

    big = np.float32(max(float(sink), float(np.max(pm))))
    tg_w = np.array(
        [np.float32(0.0) if np.isneginf(pm[s]) else np.float32(math.exp(float(np.float32(pm[s] - big)))) for s in range(n_splits)],
        dtype=np.float32,
    )
    denom = np.float32(math.exp(float(np.float32(sink - big)))) + np.sum(pl * tg_w, dtype=np.float32)
    out_sim = np.sum(po * tg_w[:, None], axis=0, dtype=np.float32) / denom
    assert float(np.max(np.abs(out_sim.astype(np.float64) - out_ref))) < 1e-5


def test_tree_attn_output_cross_chunk_ancestor_simulation():
    """Verify tg_hist[16][W + 3] in tree_attn_output handles a W=16 branching tree where node 12
    (chunk 1: rows 8..15) has parent 0 (chunk 0: rows 0..7) with exact FP32 parity."""
    rng = np.random.default_rng(555)
    w, c = 16, 16
    # Chunk 1 node 12 has parent 0 (chunk 0); node 13 has parent 12 -> ancestors [13, 12, 0, tail[2]]!
    parents = [-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 10, 0, 12, 13, 1]
    tree = _make_tree(list(range(w)), parents)
    hist_idx = np.asarray(fv.tree_conv_hist_indices(tree, 4))
    assert hist_idx[12, 0] == 3 + 12 and hist_idx[12, 1] == 3 + 0 and hist_idx[12, 2] == 2 and hist_idx[12, 3] == 1

    attn_out = rng.normal(0.0, 0.5, size=(1, w, c)).astype(np.float32)
    tail = rng.normal(0.0, 0.5, size=(1, 3, c)).astype(np.float32)
    cw = rng.normal(0.0, 0.2, size=(4, c)).astype(np.float32)
    x = rng.normal(0.0, 0.5, size=(1, w, c)).astype(np.float32)

    # Simulate _TREE_ATTN_OUTPUT_SOURCE Phase 1 (2 chunks of 8) + Phase 2 (tg_hist lookup).
    tg_hist = np.zeros((c, w + 3), dtype=np.float32)
    tg_hist[:, :3] = tail[0].T
    for r0 in range(0, w, 8):
        for r in range(r0, min(r0 + 8, w)):
            tg_hist[:, 3 + r] = attn_out[0, r]
    div = np.float32(math.sqrt(5.0))
    sim_out = np.zeros((1, w, c), dtype=np.float32)
    for r in range(w):
        acc = np.zeros(c, dtype=np.float32)
        for j in range(4):
            lag = 3 - j
            acc += tg_hist[:, hist_idx[r, lag]] * cw[j]
        sim_out[0, r] = (tg_hist[:, 3 + r] + acc) / div + x[0, r]

    ref_out, _ = tree_short_conv(mx.array(attn_out), mx.array(tail), mx.array(cw), tree, add=mx.array(x), out_dtype=mx.float32)
    mx.eval(ref_out)
    np.testing.assert_allclose(sim_out, np.asarray(ref_out), rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 5. Realistic Low-Cardinality `warm()` Calibration Token Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("vocab", [201024, 200058, 96, 16, 4, 1])
def test_warm_calibration_tokens_realistic_locality_and_distinct_tries(vocab: int):
    """Verify _warm_calibration_tokens produces low-cardinality common tokens in [100..220)
    (for full vocabs), stays in-bounds for small test vocabs, and varies across warmup tries."""
    width = 16
    depths = np.array([0, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], dtype=np.int32)
    rng = np.random.default_rng(20261122)

    seen_tries: list[tuple[int, ...]] = []
    for try_idx in range(1, 7):
        toks = fv._warm_calibration_tokens(width, vocab, depths, try_idx, rng)
        assert toks.shape == (width,) and toks.dtype == np.int32
        assert int(toks.min()) >= 0 and int(toks.max()) < vocab
        unique_cnt = len(set(int(t) for t in toks))
        assert unique_cnt <= min(4, vocab)
        if vocab > 220:
            assert int(toks.min()) >= 100 and int(toks.max()) < 220
            assert unique_cnt >= 3
        seen_tries.append(tuple(int(t) for t in toks))

    if vocab > 16:
        # Distinct token patterns across tries so ReplaySite never validates constant inputs!
        assert len(set(seen_tries)) == len(seen_tries)
        # Adjacent tries use different token sets!
        assert seen_tries[0] != seen_tries[1]
