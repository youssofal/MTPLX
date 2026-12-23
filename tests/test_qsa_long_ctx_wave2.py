# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Wave 2 QSA long-context kernel tests (W2-QSA).

Covers:
  - Offline Metal 3.1 + 4.0 ``-Wall -Werror`` compile for all new W2-QSA shaders
    (including ``!nontemporal`` AIR metadata and ``tg_i8_tg_i8_i32`` /
    ``tg_f16_tg_i8_f32`` with strictly NO ``INT8 x INT8`` PV quantization).
  - Exact 10-layer Metal launch count reduction for ``kv_int8_nax_attend`` /
    ``kv_int8_nax_attend_tokens`` (stride-aware ``quantize_kv_sym_int8``,
    inline-Q SRAM staging, direct ``kv_len`` + ``kv_len_bias``, strided
    selection views, and fused ``gate``).
  - Multi-round ``mx.compile`` coherency, compiled ``dequant_slice()`` (zero
    ``mx.eval`` during trace), ``ReplaySite`` record/verify/native replay
    confirming ``clobbered`` tracking on all 4 KV leaves + shared-alias
    protection (zero ``const_cast`` writes).
  - ``kv_len_bias`` static 32-token boundary (``32 + 4``) + negative dynamic
    ``int32``/``uint32`` sign extension parity.
  - Non-contiguous sliced KV, ``ancestors_u32``, ``block_ids``, prequant Q,
    and combine partial-buffer parity when ``ensure_row_contiguous=False``.
  - FP16 & BF16 numerical parity (``M=4, 8``, ``D=128, 256``, ``GQA=6, 8, 12``)
    for ``append_kv_sym_int8``, ``kv_int8_nax_attend`` (with ``gate`` &
    ``kv_len_bias``), ``kv_int8_nax_attend_tokens`` (inline-Q, prequant,
    strided views, tree ``ancestors_u32``, ``nontemporal_kv``).
  - 27B ``NDH=4`` auto-enable at ``capacity >= 8192`` (preserving ``ndh=2`` at
    ``cap=3192``) + nontemporal loads on ``sdpa_nax_flash_dsplit`` and
    ``qsa_nax_split_verify`` (plus ``ancestors_u32`` tree masks on
    ``tokens``/``blocks``/``dense`` and ``qsa_rows_attend.attention``).
  - ``qsa_verify_select``: ``pooled_block_scores`` TG Q-staging + NT bit-exact.
  - ``qsa_prefill_flash`` (``SPLIT_KEYS=2048``, optimized 1-barrier ``PAIR``)
    and ``qsa_indexer_prefill`` (``choose_reuse_key_tiles``, vectorized
    double-buffered reuse bit-exactness).
  - Static hygiene: zero em dashes, zero ``[&]`` captures, zero ``INT8xINT8`` PV.
"""

from __future__ import annotations

import math
from pathlib import Path
import subprocess

import mlx.core as mx
import numpy as np
import pytest

from mtplx import nax_detect
from mtplx.kernels import (
    kv_int8_nax_attend as kvi8,
    qsa_indexer_prefill as qip,
    qsa_kv_int8_cache as qkc,
    qsa_nax_split_verify as qsv,
    qsa_prefill_flash as qpf,
    qsa_rows_attend as qra,
    qsa_verify_select as qvs,
    sdpa_nax_flash_dsplit as sdd,
)
from tests.metal_source import module_source

ROOT = Path(__file__).resolve().parents[1]
OWNED_FILES = (
    "mtplx/kernels/kv_int8_nax_attend.py",
    "mtplx/kernels/qsa_kv_int8_cache.py",
    "mtplx/kernels/qsa_verify_select.py",
    "mtplx/kernels/qsa_nax_split_verify.py",
    "mtplx/kernels/qsa_rows_attend.py",
    "mtplx/kernels/sdpa_nax_flash_dsplit.py",
    "mtplx/kernels/qsa_prefill_flash.py",
    "mtplx/kernels/qsa_indexer_prefill.py",
)


def _xcrun_metal(
    code: str,
    *,
    std: str,
    emit_llvm: bool = False,
    allow_sometimes_uninit: bool = False,
) -> str:
    cmd = [
        "xcrun",
        "-sdk",
        "macosx",
        "metal",
        f"-std={std}",
        "-Wall",
        "-Werror",
        "-Wno-unused-parameter",
        "-Wno-unused-const-variable",
    ]
    if allow_sometimes_uninit:
        cmd.append("-Wno-sometimes-uninitialized")
    cmd.extend(["-x", "metal", "-"])
    cmd.extend(["-S", "-emit-llvm", "-o", "-"] if emit_llvm else ["-c", "-o", "/dev/null"])
    proc = subprocess.run(cmd, input=code.encode("utf-8"), capture_output=True, check=False)
    assert proc.returncode == 0, f"metal ({std}) failed:\n{proc.stderr.decode('utf-8', 'ignore')[:2500]}"
    return proc.stdout.decode("utf-8", "ignore")


def _wrap_kvi8(
    name: str,
    hdr: str,
    in_p: tuple[tuple[str, str], ...],
    out_p: tuple[tuple[str, str], ...],
    src: str,
    *,
    extra_defs: str = "",
    strided_names: set[str] | None = None,
) -> str:
    args: list[str] = []
    idx = 0
    for pn, pt in in_p:
        args.append(f"const device {pt}* {pn} [[buffer({idx})]]")
        idx += 1
    for pn, pt in out_p:
        args.append(f"device {pt}* {pn} [[buffer({idx})]]")
        idx += 1
    if strided_names:
        for pn, _ in in_p:
            if pn in strided_names:
                args.append(f"constant const int64_t* {pn}_strides [[buffer({idx})]]")
                idx += 1
    args.extend(
        [
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
            "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
            "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
        ]
    )
    return (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        f"{extra_defs}\n{hdr}\n"
        f"kernel void {name}(\n  " + ",\n  ".join(args) + "\n) {\n" + src + "\n}\n"
    )


def _np_exact_sigmoid(x_f32: np.ndarray, dtype: mx.Dtype) -> np.ndarray:
    arr = mx.array(x_f32).astype(dtype)
    out = mx.sigmoid(arr)
    mx.eval(out)
    return np.asarray(out.astype(mx.float32))


def _np_attention_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    mask: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Exact FP32 attention reference for q [1, Hq, S, D], k/v [1, Hkv, T, D], mask [S, T]."""
    _, hq, s, d = q.shape
    hkv = k.shape[1]
    gqa = hq // hkv
    out = np.zeros((1, hq, s, d), dtype=np.float32)
    for h in range(hq):
        kh = h // gqa
        scores = (q[0, h].astype(np.float32) @ k[0, kh].astype(np.float32).T) * scale
        scores = np.where(mask, scores, -np.inf)
        for r in range(s):
            row_s = scores[r]
            if not np.any(mask[r]):
                continue
            m = np.max(row_s)
            p = np.where(mask[r], np.exp(row_s - m), 0.0)
            denom = np.sum(p)
            if denom > 0.0:
                out[0, h, r] = (p / denom) @ v[0, kh].astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# 1. Offline Metal 3.1 / 4.0 Compile & AIR Checks (CPU only)
# ---------------------------------------------------------------------------


def test_offline_metal_compile_and_air_no_int8_pv():
    strided = {
        "k_in",
        "v_in",
        "q_in",
        "q",
        "k",
        "v",
        "gate",
        "k_i8",
        "v_i8",
        "k_sc",
        "v_sc",
        "tok_idx",
        "tok_ok",
        "q_norm_w",
        "k_norm_w",
        "pos_offset",
        "inv_freq",
    }
    for dt, d in ((mx.float16, 256), (mx.bfloat16, 128)):
        mt = kvi8._metal_type_name(dt)
        _xcrun_metal(
            _wrap_kvi8(
                f"w2_qkv_st_{d}",
                kvi8._quant_header(dt, include_strided=True),
                (("k_in", mt), ("v_in", mt), ("params", "uint32_t")),
                (
                    ("k_i8", "int8_t"),
                    ("k_sc", "float"),
                    ("v_i8", "int8_t"),
                    ("v_sc", "float"),
                ),
                kvi8._build_quant_kv_source(d, strided=True),
                strided_names=strided,
            ),
            std="metal3.1",
        )

    # Check inline-Q tok_attend AIR: native NT loads, tg_i8_tg_i8_i32 QK,
    # mixed tg_f16_tg_i8_f32 PV (STRICTLY no int8 x int8 PV!).
    inp, outp = kvi8._tok_attend_io_params(
        mx.bfloat16,
        split_out=True,
        inline_q=True,
        use_tree=True,
        dyn_kv_len=True,
        kv_signed=True,
        anc_mode="dyn",
        use_gate=False,
    )
    air = _xcrun_metal(
        _wrap_kvi8(
            "w2_tok_air",
            kvi8._tok_attend_header(mx.bfloat16, use_mpp=True, nontemporal_kv=True),
            inp,
            outp,
            kvi8._build_tok_attend_source(
                head_dim=256,
                split_out=True,
                inline_q=True,
                strided_sel=True,
                use_tree=True,
                dyn_kv_len=True,
                kv_signed=True,
                anc_mode="dyn",
                use_gate=False,
            ),
            strided_names=strided,
        ),
        std="metal4.0",
        emit_llvm=True,
    )
    assert "!nontemporal" in air
    assert "tg_i8_tg_i8_i32" in air
    assert "tg_f16_tg_i8_f32" in air

    # Metal 3.1 portable fallback for inline-Q tok_attend + gate (unsigned dyn kv_len).
    inp_dr, outp_dr = kvi8._tok_attend_io_params(
        mx.float16,
        split_out=False,
        inline_q=True,
        use_tree=True,
        dyn_kv_len=True,
        kv_signed=False,
        anc_mode="derive",
        use_gate=True,
    )
    _xcrun_metal(
        _wrap_kvi8(
            "w2_tok_simd",
            kvi8._tok_attend_header(mx.float16, use_mpp=False, nontemporal_kv=True),
            inp_dr,
            outp_dr,
            kvi8._build_tok_attend_source(
                head_dim=256,
                split_out=False,
                inline_q=True,
                strided_sel=True,
                use_tree=True,
                dyn_kv_len=True,
                kv_signed=False,
                anc_mode="derive",
                use_gate=True,
            ),
            strided_names=strided,
        ),
        std="metal3.1",
    )

    # Dense attend Metal 3.1 unsigned dyn kv_len with sign-extended params[14].
    ainp, aoutp = kvi8._attend_io_params(
        mx.float16,
        use_sparse=False,
        use_tree=True,
        split_out=False,
        dyn_kv_len=True,
        kv_signed=False,
        anc_mode="dyn",
        use_gate=True,
    )
    _xcrun_metal(
        _wrap_kvi8(
            "w2_att_simd",
            kvi8._attend_header(mx.float16, use_mpp=False, use_sparse=False, nontemporal_kv=True),
            ainp,
            aoutp,
            kvi8._build_attend_source(
                head_dim=256,
                bm=32,
                use_sparse=False,
                use_tree=True,
                split_out=False,
                dyn_kv_len=True,
                kv_signed=False,
                anc_mode="dyn",
                use_gate=True,
            ),
            strided_names=strided,
        ),
        std="metal3.1",
    )

    # qsa_nax_split_verify NDH=4 + USE_TREE + NT_KV.
    code_qsv = (
        "#define QSV_NDH 4\n#define QSV_USE_TREE 1\n#define QSV_NT_KV true\n"
        "typedef bfloat T;\nconstant constexpr int GQA=6, MODE=1, NSPLIT=16;\n"
        "constant constexpr uint SCALE_LOG2_BITS=0x3dc89280u;\n"
        + qsv._PASS1_HEADER
        + "kernel void w2_qsv("
        "const device T* q [[buffer(0)]], const device T* k [[buffer(1)]], "
        "const device T* v [[buffer(2)]], const device int* idx_buf [[buffer(3)]], "
        "const device bool* idx_valid [[buffer(4)]], const device int* params [[buffer(5)]], "
        "const device uint* ancestors_u32 [[buffer(6)]], "
        "device float* pacc [[buffer(7)]], device float* pml [[buffer(8)]], "
        "constant const int* q_shape [[buffer(9)]], constant const int* k_shape [[buffer(10)]], "
        "constant const int* idx_buf_shape [[buffer(11)]], "
        "constant const int64_t* q_strides [[buffer(12)]], constant const int64_t* k_strides [[buffer(13)]], "
        "constant const int64_t* v_strides [[buffer(14)]], constant const int64_t* idx_buf_strides [[buffer(15)]], "
        "constant const int64_t* idx_valid_strides [[buffer(16)]], "
        "constant const int64_t* ancestors_u32_strides [[buffer(17)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {\n"
        + qsv._PASS1_SOURCE
        + "\n}\n"
    )
    air_qsv = _xcrun_metal(code_qsv, std="metal4.0", emit_llvm=True)
    assert "!nontemporal" in air_qsv

    # qsa_prefill_flash PAIR (1-barrier) + SPLITK + qsa_indexer_prefill REUSE.
    pre = "#include <metal_stdlib>\nusing namespace metal;\n"
    _xcrun_metal(
        pre
        + "typedef bfloat T;\ntypedef half PT;\n"
        "constant constexpr int KV_HEADS=2, GQA=8, TOP_K_BLOCKS=512;\n"
        "#define QSA_PF_NT_KV true\n"
        + qpf._PAIR_HEADER
        + "kernel void w2_pair("
        "const device T* q [[buffer(0)]], const device T* k [[buffer(1)]], const device T* v [[buffer(2)]], "
        "const device int* block_ids [[buffer(3)]], const device bool* block_valid [[buffer(4)]], "
        "const device int* params [[buffer(5)]], const device float* scale [[buffer(6)]], "
        "device T* out [[buffer(7)]], constant const int* k_shape [[buffer(8)]], "
        "constant const int64_t* q_strides [[buffer(9)]], constant const int64_t* k_strides [[buffer(10)]], "
        "constant const int64_t* v_strides [[buffer(11)]], constant const int64_t* block_ids_strides [[buffer(12)]], "
        "constant const int64_t* block_valid_strides [[buffer(13)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {\n"
        + qpf._PAIR_SOURCE
        + "\n}\n",
        std="metal4.0",
        allow_sometimes_uninit=True,
    )
    _xcrun_metal(
        pre
        + "typedef half T;\ntypedef half PT;\n"
        "constant constexpr int KV_HEADS=2, GQA=8, TOP_K_BLOCKS=512, NSPLIT=4;\n"
        "#define QSA_PF_NT_KV false\n"
        + qpf._PAIR_HEADER
        + "kernel void w2_splitk("
        "const device T* q [[buffer(0)]], const device T* k [[buffer(1)]], const device T* v [[buffer(2)]], "
        "const device int* block_ids [[buffer(3)]], const device bool* block_valid [[buffer(4)]], "
        "const device int* params [[buffer(5)]], const device float* scale [[buffer(6)]], "
        "device float* pacc [[buffer(7)]], device float* pml [[buffer(8)]], "
        "constant const int* k_shape [[buffer(9)]], "
        "constant const int64_t* q_strides [[buffer(10)]], constant const int64_t* k_strides [[buffer(11)]], "
        "constant const int64_t* v_strides [[buffer(12)]], constant const int64_t* block_ids_strides [[buffer(13)]], "
        "constant const int64_t* block_valid_strides [[buffer(14)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {\n"
        + qpf._SPLITK_SOURCE
        + "\n}\n",
        std="metal4.0",
    )
    _xcrun_metal(
        pre
        + "typedef bfloat InT;\nconstant constexpr int HEADS=4, HEAD_DIM=128;\n"
        + qip._MPP_SCORE_HEADER
        + "#define QSA_REUSE_NT 1\n#define QSA_REUSE_DB 1\n"
        + qip._MPP_SCORE_REUSE_NT_HEADER
        + "constant constexpr uint QSA_REUSE_SIMDGROUPS=8, QSA_REUSE_KEY_TILES=8, QSA_REUSE_QUERIES=16;\n"
        "kernel void w2_reuse("
        "const device InT* q [[buffer(0)]], const device InT* pooled [[buffer(1)]], "
        "device float* scores [[buffer(2)]], constant const int* q_shape [[buffer(3)]], "
        "constant const int* pooled_shape [[buffer(4)]], "
        "constant const int64_t* q_strides [[buffer(5)]], constant const int64_t* pooled_strides [[buffer(6)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint3 threadgroups_per_grid [[threadgroups_per_grid]], "
        "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {\n"
        + qip._MPP_SCORE_REUSE_SOURCE
        + "\n}\n",
        std="metal4.0",
    )


def test_static_hygiene_and_policy_gates(monkeypatch):
    for rel in OWNED_FILES:
        text = module_source(ROOT / rel)
        assert "[&]" not in text, f"capture lambda found in {rel}"
    kvi8_text = module_source(ROOT / "mtplx/kernels/kv_int8_nax_attend.py")
    assert "\u2014" not in kvi8_text
    assert "pv_int8" not in kvi8_text, "INT8xINT8 PV must remain dropped (keep half/bf16 x int8 PV)"
    # Zero const_cast writes to KV cache inputs (only read-only MPP q_tile_ptr views allowed).
    cc_lines = [ln.strip() for ln in kvi8_text.splitlines() if "const_cast" in ln]
    assert all("q_tile_ptr" in ln for ln in cc_lines), f"unexpected const_cast lines: {cc_lines}"
    # Zero mx.eval host syncs inside qsa_kv_int8_cache.py (compiled fallback safety).
    qkc_text = (ROOT / "mtplx/kernels/qsa_kv_int8_cache.py").read_text(encoding="utf-8")
    assert "mx.eval(" not in qkc_text
    # Dead unwired kernels stay absent (Law 2).
    assert not hasattr(kvi8, "qsa_qk_norm_rope_append_i8")
    assert not hasattr(qkc.SymInt8KVBank, "append_qk_norm_rope")
    assert not hasattr(qvs, "qsa_verify_pooled_scores_i8")
    assert not hasattr(qvs, "quantize_pooled_keys_sym_i8")

    # Inline-Q SRAM staging defaults ON and respects env toggle.
    monkeypatch.delenv("MTPLX_KV_I8_INLINE_Q", raising=False)
    assert kvi8.inline_q_enabled()
    monkeypatch.setenv("MTPLX_KV_I8_INLINE_Q", "0")
    assert not kvi8.inline_q_enabled()
    monkeypatch.delenv("MTPLX_KV_I8_INLINE_Q", raising=False)

    # sdpa_nax_flash_dsplit auto-NDH=4 at cap >= 8192 while keeping cap=3192 at ndh=2.
    monkeypatch.delenv("MTPLX_NAX_FLASH_DSPLIT4", raising=False)
    assert sdd._resolve_ndh(d=256, capacity=3192) == 2
    assert sdd._resolve_ndh(d=256, capacity=8192) == 4
    assert sdd._resolve_ndh(d=128, capacity=16384) == 2
    monkeypatch.setenv("MTPLX_NAX_FLASH_DSPLIT4", "0")
    assert sdd._resolve_ndh(d=256, capacity=32768) == 2

    # Prefill split planners.
    assert qpf.PREFILL_SPLIT_KEYS == 2048
    assert qpf.PREFILL_SPLIT_MIN_KV == 16384
    assert qpf.choose_prefill_key_splits(16, 2, 16, 8192, 512) == 1
    assert qpf.choose_prefill_key_splits(16, 2, 16, 32768, 512) >= 4
    assert qpf.choose_prefill_key_splits(256, 2, 16, 32768, 1024) == 2
    assert qip.PREFILL_SPLIT_KEYS == 2048
    assert qip.choose_reuse_key_tiles(512, 2048) == 16
    assert qip.choose_reuse_key_tiles(512, 6500) <= 8

    # qsa_nax_split_verify dispatch_geometry preserves 2048B for NDH=2, 16384B for NDH=4.
    assert qsv.dispatch_geometry(heads=16, kv_heads=2, rows=4)["pass1_tg_bytes"] == 2048
    assert qsv.dispatch_geometry(heads=12, kv_heads=2, rows=4, ndh=4)["pass1_tg_bytes"] == 16384
    assert qsv.dispatch_geometry(heads=12, kv_heads=2, rows=4, ndh=4)["pass1_threads"] == 128


# ---------------------------------------------------------------------------
# 2. Exact 10-Layer Metal Launch Reduction & Multi-Round Coherency
# ---------------------------------------------------------------------------


def test_kv_int8_launch_reduction_10l(monkeypatch):
    from mtplx.engine.runtime import engine

    eng = engine()
    hkv, hq, s, d, cap, ksel = 2, 16, 4, 256, 4096, 2052
    q = mx.random.normal((1, hq, s, d)).astype(mx.float16)
    k_raw = mx.random.normal((1, s, hkv, d)).astype(mx.float16)
    v_raw = mx.random.normal((1, s, hkv, d)).astype(mx.float16)
    q_raw = mx.random.normal((1, s, hq, d)).astype(mx.float16)
    gate = mx.random.normal((1, s, hq, d)).astype(mx.float16)
    qw = mx.array(np.ones((d,), dtype=np.float16))
    kw = mx.array(np.ones((d,), dtype=np.float16))
    tok_row = mx.arange(ksel, dtype=mx.int32)[None, :]
    tok_idx = mx.broadcast_to(tok_row, (s, ksel))
    tok_ok = mx.ones((s, ksel), dtype=mx.bool_)
    mx.eval(q, k_raw, v_raw, q_raw, gate, qw, kw, tok_row, tok_ok)
    scale = d ** -0.5

    def _measure_step(fn, state_list, call_args):
        compiled = mx.compile(fn, inputs=state_list, outputs=state_list)
        out = compiled(*call_args)
        mx.eval(out, *state_list)
        eng.record_begin()
        out = compiled(*call_args)
        mx.eval(out, *state_list)
        rec = eng.record_end()
        return rec.launches, rec.kernel_counts()

    # Without inline-Q + with external pos + s + external sigmoid epilogue.
    monkeypatch.setenv("MTPLX_KV_I8_INLINE_Q", "0")
    bank_b = qkc.SymInt8KVBank.empty(hkv, cap, d)
    state_b = list(bank_b.leaves())
    mx.eval(*state_b)
    pos = mx.array([256], dtype=mx.int32)

    def step_old(q_, kr_, vr_, gt_, idx_, ok_, p_):
        state_b[0], state_b[1], state_b[2], state_b[3] = kvi8.append_kv_sym_int8(
            kr_.transpose(0, 2, 1, 3), vr_.transpose(0, 2, 1, 3),
            state_b[0], state_b[1], state_b[2], state_b[3], p_,
        )
        raw = kvi8.kv_int8_nax_attend_tokens(
            q_, state_b[0], state_b[1], state_b[2], state_b[3],
            idx_, ok_, scale=scale, kv_len=p_ + s,
        )
        return (raw.transpose(0, 2, 1, 3) * mx.sigmoid(gt_)).astype(mx.float16)

    old_l, _ = _measure_step(step_old, state_b, (q, k_raw, v_raw, gate, tok_idx, tok_ok, pos))

    # Safe Wave 2 default: stride-aware quant_kv + functional slice_update
    # (true buffer donation / AIR write) + inline-Q + strided sel + direct kv_len_bias + gate.
    monkeypatch.setenv("MTPLX_KV_I8_INLINE_Q", "1")
    bank_n = qkc.SymInt8KVBank.empty(hkv, cap, d)
    state_n = list(bank_n.leaves())
    mx.eval(*state_n)

    def step_w2(q_, kr_, vr_, gt_, idx_, ok_, p_):
        state_n[0], state_n[1], state_n[2], state_n[3] = kvi8.append_kv_sym_int8(
            kr_.transpose(0, 2, 1, 3), vr_.transpose(0, 2, 1, 3),
            state_n[0], state_n[1], state_n[2], state_n[3], p_,
        )
        return kvi8.kv_int8_nax_attend_tokens(
            q_, state_n[0], state_n[1], state_n[2], state_n[3],
            idx_, ok_, scale=scale, kv_len=p_, kv_len_bias=s, gate=gt_,
        )

    w2_l, w2_kc = _measure_step(step_w2, state_n, (q, k_raw, v_raw, gate, tok_idx, tok_ok, pos))

    # 11 launches/layer (quant_kv_st + 4x compute_dynamic_offset + 4x dynamic_copy
    # + inline-Q tok_attend + gated combine), zero quant_q / transpose copy / pack_params / g2_copy.
    assert w2_l == 11, f"expected 11 launches/layer, got {w2_l}: {w2_kc}"
    assert (old_l - w2_l) * 10 >= 30, f"expected >=30 fewer/10L vs old_l={old_l}, got w2_l={w2_l}"
    assert not any("quant_q" in k for k in w2_kc), f"unexpected quant_q launch: {w2_kc}"
    assert not any(k.startswith("g2_copy") for k in w2_kc), f"unexpected contiguous copy launch: {w2_kc}"


def test_append_multi_round_coherency_and_compiled_dequant_slice():
    """Stress 25 compiled append + attend rounds and compiled dequant_slice (zero mx.eval)."""
    rng = np.random.default_rng(1234)
    hkv, hq, s, d, cap = 2, 16, 4, 256, 512
    bank = qkc.SymInt8KVBank.empty(hkv, cap, d)
    state = list(bank.leaves())
    mx.eval(*state)
    scale = d ** -0.5

    def step(q_, k_, v_, p_):
        state[0], state[1], state[2], state[3] = kvi8.append_kv_sym_int8(
            k_, v_, state[0], state[1], state[2], state[3], p_,
        )
        return kvi8.kv_int8_nax_attend(
            q_, state[0], state[1], state[2], state[3],
            scale=scale, kv_len=p_, kv_len_bias=s, causal=True,
        )

    cstep = mx.compile(step, inputs=state, outputs=state)
    k_hist = np.zeros((1, hkv, cap, d), dtype=np.float32)
    v_hist = np.zeros((1, hkv, cap, d), dtype=np.float32)

    for rd in range(25):
        off = rd * s
        q_np = rng.standard_normal((1, hq, s, d)).astype(np.float16)
        k_np = rng.standard_normal((1, hkv, s, d)).astype(np.float16)
        v_np = rng.standard_normal((1, hkv, s, d)).astype(np.float16)
        k_hist[:, :, off : off + s, :] = k_np.astype(np.float32)
        v_hist[:, :, off : off + s, :] = v_np.astype(np.float32)

        got = cstep(mx.array(q_np), mx.array(k_np), mx.array(v_np), mx.array([off], dtype=mx.int32))
        mx.eval(got, *state)
        kv_end = off + s
        mask = np.zeros((s, kv_end), dtype=bool)
        for r in range(s):
            mask[r, : off + r + 1] = True
        ref = _np_attention_ref(
            q_np.astype(np.float32),
            k_hist[:, :, :kv_end, :],
            v_hist[:, :, :kv_end, :],
            mask,
            scale,
        )
        got_f = np.asarray(got.astype(mx.float32))
        assert np.all(np.isfinite(got_f))
        rel_rms = float(np.sqrt(np.mean((got_f - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))
        assert rel_rms < 0.03, f"round {rd} stale/divergent read: rel_rms={rel_rms:.4f}"

    # Eager dequant_slice check.
    bank.restore_leaves(state)
    dk, dv = bank.dequant_slice(0, 25 * s, dtype=mx.float16)
    mx.eval(dk, dv)
    assert float(np.max(np.abs(np.asarray(dk.astype(mx.float32)) - k_hist[:, :, : 25 * s, :]))) < 0.08

    # Compiled fallback check: append + dequant_slice inside mx.compile must NOT raise.
    cbank = qkc.SymInt8KVBank.empty(hkv, 128, d)
    cstate = list(cbank.leaves())
    mx.eval(*cstate)

    def compiled_fallback(k_, v_, p_):
        cbank.restore_leaves(cstate)
        cbank.append(k_, v_, p_)
        cstate[0], cstate[1], cstate[2], cstate[3] = cbank.leaves()
        return cbank.dequant_slice(0, 8, dtype=mx.float16)

    cf = mx.compile(compiled_fallback, inputs=cstate, outputs=cstate)
    k0 = mx.array(rng.standard_normal((1, hkv, 4, d)).astype(np.float16))
    v0 = mx.array(rng.standard_normal((1, hkv, 4, d)).astype(np.float16))
    k1 = mx.array(rng.standard_normal((1, hkv, 4, d)).astype(np.float16))
    v1 = mx.array(rng.standard_normal((1, hkv, 4, d)).astype(np.float16))
    dk0, dv0 = cf(k0, v0, mx.array([0], dtype=mx.int32))
    mx.eval(dk0, dv0, *cstate)
    dk1, dv1 = cf(k1, v1, mx.array([4], dtype=mx.int32))
    mx.eval(dk1, dv1, *cstate)
    ref_k = np.concatenate([np.asarray(k0.astype(mx.float32)), np.asarray(k1.astype(mx.float32))], axis=2)
    ref_v = np.concatenate([np.asarray(v0.astype(mx.float32)), np.asarray(v1.astype(mx.float32))], axis=2)
    assert float(np.max(np.abs(np.asarray(dk1.astype(mx.float32)) - ref_k))) < 0.08
    assert float(np.max(np.abs(np.asarray(dv1.astype(mx.float32)) - ref_v))) < 0.08


def test_replay_site_clobbered_and_shared_alias_safety(monkeypatch):
    """Verify ReplaySite tracks all 4 KV leaves as clobbered and respects sole_holder/COW."""
    from mtplx.engine import runtime as engine_runtime
    from mtplx.engine.site import ReplaySite

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "1")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
    assert engine_runtime.enabled()

    rng = np.random.default_rng(4242)
    hkv, hq, s, d, cap, ksel = 2, 16, 4, 256, 256, 64
    scale = d ** -0.5
    tok_idx = mx.broadcast_to(mx.arange(ksel, dtype=mx.int32)[None, :], (s, ksel))
    tok_ok = mx.ones((s, ksel), dtype=mx.bool_)
    mx.eval(tok_idx, tok_ok)

    # 1. Shared-alias COW check on default append_kv_sym_int8 (dynamic mx.array offset).
    bank_cow = qkc.SymInt8KVBank.empty(hkv, cap, d)
    mx.eval(*bank_cow.leaves())
    twin_k = bank_cow.k_i8
    twin_snap = np.asarray(twin_k).copy()
    k_in = mx.array(rng.standard_normal((1, hkv, s, d)).astype(np.float16))
    v_in = mx.array(rng.standard_normal((1, hkv, s, d)).astype(np.float16))
    bank_cow.append(k_in, v_in, mx.array([0], dtype=mx.int32))
    mx.eval(*bank_cow.leaves(), twin_k)
    assert np.array_equal(np.asarray(twin_k), twin_snap), "shared KV alias was mutated in place"
    assert not np.array_equal(np.asarray(bank_cow.k_i8)[:, :s, :], twin_snap[:, :s, :])

    # 2. ReplaySite record -> verify -> native replay under named barriers.
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_BARRIERS", "named")
    bank = qkc.SymInt8KVBank.empty(hkv, cap, d)
    st = list(bank.leaves())
    mx.eval(*st)

    def step_fn(q_, kr_, vr_, idx_, ok_, p_):
        st[0], st[1], st[2], st[3] = kvi8.append_kv_sym_int8(
            kr_.transpose(0, 2, 1, 3), vr_.transpose(0, 2, 1, 3),
            st[0], st[1], st[2], st[3], p_,
        )
        return kvi8.kv_int8_nax_attend_tokens(
            q_, st[0], st[1], st[2], st[3], idx_, ok_,
            scale=scale, kv_len=p_, kv_len_bias=s,
        )

    cstep = mx.compile(step_fn, inputs=st, outputs=st)
    site = ReplaySite("test_w2_qsa_kvi8_clobbered", settle_copies=False, fence_strided=False)
    kinds: list[str] = []
    seen_clob: tuple[int, ...] = ()
    k_hist = np.zeros((1, hkv, cap, d), dtype=np.float32)
    v_hist = np.zeros((1, hkv, cap, d), dtype=np.float32)

    for rd in range(6):
        off = rd * s
        q_np = rng.standard_normal((1, hq, s, d)).astype(np.float16)
        kr_np = rng.standard_normal((1, s, hkv, d)).astype(np.float16)
        vr_np = rng.standard_normal((1, s, hkv, d)).astype(np.float16)
        k_hist[:, :, off : off + s, :] = kr_np.transpose(0, 2, 1, 3).astype(np.float32)
        v_hist[:, :, off : off + s, :] = vr_np.transpose(0, 2, 1, 3).astype(np.float32)
        q_a, kr_a, vr_a = mx.array(q_np), mx.array(kr_np), mx.array(vr_np)
        p_a = mx.array([off], dtype=mx.int32)
        mx.eval(q_a, kr_a, vr_a, p_a)

        # On rd == 5, hold an external alias to st[0] and verify ReplaySite refuses in-place clobber.
        held_alias = st[0] if rd == 5 else None
        alias_before = np.asarray(held_alias).copy() if held_alias is not None else None

        k8, ks, v8, vs = st[0], st[1], st[2], st[3]
        st.clear()
        ins = [q_a, kr_a, vr_a, tok_idx, tok_ok, p_a, k8, ks, v8, vs]
        del k8, ks, v8, vs
        ticket = site.begin("kvi8_step", ins)
        if ticket.native:
            outs = list(ticket.outputs)
            ins.clear()
        else:
            st.extend(ins[6:])
            ins.clear()
            out_a = cstep(q_a, kr_a, vr_a, tok_idx, tok_ok, p_a)
            outs = [out_a, st[0], st[1], st[2], st[3]]
            st.clear()
        ticket.finish(outs)
        mx.eval(*outs)
        out_f = np.asarray(outs[0].astype(mx.float32))
        st.extend(outs[1:])
        outs.clear()

        kinds.append(ticket.kind)
        if ticket.entry is not None and ticket.entry.clobbered:
            seen_clob = ticket.entry.clobbered
        if held_alias is not None and alias_before is not None:
            assert ticket.kind == "fallback", f"expected sole-holder fallback, got {ticket.kind}"
            assert np.array_equal(np.asarray(held_alias), alias_before), "held alias was overwritten"
            del held_alias

        kv_end = off + s
        mask = np.ones((s, kv_end), dtype=bool)
        ref = _np_attention_ref(
            q_np.astype(np.float32),
            k_hist[:, :, :kv_end, :],
            v_hist[:, :, :kv_end, :],
            mask,
            scale,
        )
        rel_rms = float(np.sqrt(np.mean((out_f - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))
        assert rel_rms < 0.03, f"rd={rd} ({ticket.kind}) rel_rms={rel_rms:.4f}"

    assert seen_clob == (6, 7, 8, 9), f"expected all 4 KV leaves clobbered, got {seen_clob}"
    assert "verify" in kinds and "native" in kinds, f"expected verify+native replay, got {kinds}"


def test_kv_len_bias_static_boundary_and_negative_dynamic():
    """Regression test for static 32+4 truncation and negative dynamic sign extension."""
    rng = np.random.default_rng(3204)
    hkv, hq, s, d, cap = 2, 16, 4, 128, 256
    scale = d ** -0.5
    q = mx.array(rng.standard_normal((1, hq, s, d)).astype(np.float32)).astype(mx.float16)
    k_np = rng.standard_normal((1, hkv, cap, d)).astype(np.float32) * 0.25
    v_np = rng.standard_normal((1, hkv, cap, d)).astype(np.float32) * 0.25
    # Put strong distinct signal in [32..36) and [128..160) so truncation fails loudly.
    k_np[:, :, 32:36, :] = 2.0
    v_np[:, :, 32:36, :] = 3.5
    k_np[:, :, 128:160, :] = -2.0
    v_np[:, :, 128:160, :] = -3.5
    bank = qkc.SymInt8KVBank.from_bf16_kv(
        mx.array(k_np).astype(mx.float16), mx.array(v_np).astype(mx.float16), capacity=cap
    )
    q_i8, q_sc = kvi8.quantize_q_sym_int8(q, hkv, pad_to_multiple=32)
    mx.eval(q, q_i8, q_sc, *bank.leaves())

    # 1. Static boundary cases: 32+4 (crosses 32-tok tile), 128+32 (crosses split threshold),
    # negative bias 40-8, underflow 2-5 -> 0, overflow 250+20 -> 256.
    for base_kv, bias in ((32, 4), (128, 32), (40, -8), (2, -5), (250, 20)):
        eff = max(0, min(base_kv + bias, cap))
        got_s = kvi8.kv_int8_nax_attend(
            q, *bank.leaves(), scale=scale, kv_len=base_kv, kv_len_bias=bias, causal=True
        )
        ref_s = kvi8.kv_int8_nax_attend(
            q, *bank.leaves(), scale=scale, kv_len=eff, causal=True
        )
        got_p = kvi8.kv_int8_nax_attend(
            q_i8, *bank.leaves(), scale=scale, kv_len=base_kv, kv_len_bias=bias,
            causal=True, q_sc=q_sc, out_dtype=mx.float16, q_len=s, hq=hq,
        )
        mx.eval(got_s, ref_s, got_p)
        assert np.array_equal(np.asarray(got_s.view(mx.uint16)), np.asarray(ref_s.view(mx.uint16))), (base_kv, bias)
        assert np.array_equal(np.asarray(got_p.view(mx.uint16)), np.asarray(ref_s.view(mx.uint16))), (base_kv, bias)

    # 2. Dynamic int32 and uint32 kv_len with positive, negative (-1, -8), and underflow (-100) bias.
    ksel = 64
    tok_idx = mx.broadcast_to(mx.arange(ksel, dtype=mx.int32)[None, :], (s, ksel))
    tok_ok = mx.ones((s, ksel), dtype=mx.bool_)
    mx.eval(tok_idx, tok_ok)
    for kv_dt in (mx.int32, mx.uint32):
        for base_kv, bias in ((32, 4), (36, -1), (40, -8), (4, -100)):
            eff = max(0, min(base_kv + bias, cap))
            kv_arr = mx.array([base_kv], dtype=kv_dt)
            for ns in (1, 4):
                got_d = kvi8.kv_int8_nax_attend(
                    q, *bank.leaves(), scale=scale, kv_len=kv_arr, kv_len_bias=bias,
                    causal=False, num_splits=ns,
                )
                ref_d = kvi8.kv_int8_nax_attend(
                    q, *bank.leaves(), scale=scale, kv_len=eff,
                    causal=False, num_splits=ns,
                )
                mx.eval(got_d, ref_d)
                assert np.array_equal(
                    np.asarray(got_d.view(mx.uint16)), np.asarray(ref_d.view(mx.uint16))
                ), (kv_dt, base_kv, bias, ns)
            got_t = kvi8.kv_int8_nax_attend_tokens(
                q, *bank.leaves(), tok_idx, tok_ok, scale=scale,
                kv_len=kv_arr, kv_len_bias=bias,
            )
            ref_t = kvi8.kv_int8_nax_attend_tokens(
                q, *bank.leaves(), tok_idx, tok_ok, scale=scale,
                kv_len=eff,
            )
            mx.eval(got_t, ref_t)
            assert np.array_equal(
                np.asarray(got_t.view(mx.uint16)), np.asarray(ref_t.view(mx.uint16))
            ), (kv_dt, base_kv, bias)

    with pytest.raises(ValueError, match="int32 range"):
        kvi8.kv_int8_nax_attend(q, *bank.leaves(), kv_len=32, kv_len_bias=1 << 31)
    with pytest.raises(ValueError, match="int32 range"):
        kvi8.kv_int8_nax_attend_tokens(q, *bank.leaves(), tok_idx, tok_ok, kv_len=32, kv_len_bias=-(1 << 31) - 1)


def test_non_contiguous_sliced_views_parity():
    """Sliced KV banks, strided ancestors_u32/block_ids/q_i8/combine partials match contiguous."""
    rng = np.random.default_rng(4092)
    hkv, hq, s, d, big_cap, sub_cap = 2, 16, 4, 128, 128, 40
    scale = d ** -0.5
    q = mx.array(rng.standard_normal((1, hq, s, d)).astype(np.float32)).astype(mx.float16)
    gate_big = mx.array(rng.standard_normal((1, s * 2, hq, d)).astype(np.float32)).astype(mx.float16)
    gate_strided = gate_big[:, ::2, :, :]
    k_np = rng.standard_normal((1, hkv, big_cap, d)).astype(np.float32)
    v_np = rng.standard_normal((1, hkv, big_cap, d)).astype(np.float32)
    # Give head 0 tail [sub_cap:] huge opposite values so reading unstrided breaks head 1 loudly.
    k_np[:, 0, sub_cap:, :] = 5.0
    v_np[:, 0, sub_cap:, :] = -5.0
    k_np[:, 1, :sub_cap, :] = -1.5
    v_np[:, 1, :sub_cap, :] = 1.5
    big_bank = qkc.SymInt8KVBank.from_bf16_kv(
        mx.array(k_np).astype(mx.float16), mx.array(v_np).astype(mx.float16), capacity=big_cap
    )
    anc_vals = np.array([1, 3, 5, 11], dtype=np.uint32)
    anc_pad = mx.array(np.array([1, 99, 3, 99, 5, 99, 11, 99], dtype=np.uint32))
    anc_strided = anc_pad[::2]
    anc_contig = mx.array(anc_vals)
    bids_pad = mx.array(np.array([0, 9, 2, 9, 4, 9, 6, 9], dtype=np.int32))
    bids_strided = bids_pad[::2]
    bids_contig = mx.contiguous(bids_strided)
    tok_idx = mx.broadcast_to(mx.arange(sub_cap, dtype=mx.int32)[None, :], (s, sub_cap))
    tok_ok = mx.ones((s, sub_cap), dtype=mx.bool_)
    mx.eval(q, gate_big, *big_bank.leaves(), anc_pad, anc_contig, bids_pad, bids_contig, tok_idx, tok_ok)

    for label, kv_views in (
        ("prefix_slice", tuple(arr[:, :sub_cap] for arr in big_bank.leaves())),
        ("step2_slice", tuple(arr[:, : sub_cap * 2 : 2] for arr in big_bank.leaves())),
    ):
        kv_contig = tuple(mx.contiguous(arr) for arr in kv_views)
        mx.eval(*kv_contig)

        # Direct gated kv_int8_nax_attend (ensure_row_contiguous=False) with sparse + tree.
        o_view = kvi8.kv_int8_nax_attend(
            q, *kv_views, scale=scale, kv_len=sub_cap, anchor_pos=sub_cap - s,
            ancestors_u32=anc_strided, block_ids=bids_strided, block_size=4,
            num_splits=1, gate=gate_strided,
        )
        o_ref = kvi8.kv_int8_nax_attend(
            q, *kv_contig, scale=scale, kv_len=sub_cap, anchor_pos=sub_cap - s,
            ancestors_u32=anc_contig, block_ids=bids_contig, block_size=4,
            num_splits=1, gate=mx.contiguous(gate_strided),
        )
        # kv_int8_nax_attend_tokens inline-Q (direct gated and split).
        t_view = kvi8.kv_int8_nax_attend_tokens(
            q, *kv_views, tok_idx, tok_ok, scale=scale, kv_len=sub_cap,
            anchor_pos=sub_cap - s, ancestors_u32=anc_strided,
            num_splits=1, gate=gate_strided, inline_q=True,
        )
        t_ref = kvi8.kv_int8_nax_attend_tokens(
            q, *kv_contig, tok_idx, tok_ok, scale=scale, kv_len=sub_cap,
            anchor_pos=sub_cap - s, ancestors_u32=anc_contig,
            num_splits=1, gate=mx.contiguous(gate_strided), inline_q=True,
        )
        # kv_int8_nax_attend_tokens pre-quantized strided q_i8 / q_sc.
        qi8_2, qsc_2 = kvi8.quantize_q_sym_int8(q, hkv, pad_to_multiple=1, min_padded_m=64)
        qi8_s = mx.concatenate([qi8_2, qi8_2], axis=1)[:, ::2, :]
        qsc_s = mx.concatenate([qsc_2, qsc_2], axis=1)[:, ::2]
        tp_view = kvi8.kv_int8_nax_attend_tokens(
            qi8_s, *kv_views, tok_idx, tok_ok, scale=scale, kv_len=sub_cap,
            anchor_pos=sub_cap - s, ancestors_u32=anc_strided,
            q_sc=qsc_s, out_dtype=mx.float16, q_len=s, hq=hq, gate=gate_strided,
        )
        tp_ref = kvi8.kv_int8_nax_attend_tokens(
            mx.contiguous(qi8_s), *kv_contig, tok_idx, tok_ok, scale=scale, kv_len=sub_cap,
            anchor_pos=sub_cap - s, ancestors_u32=anc_contig,
            q_sc=mx.contiguous(qsc_s), out_dtype=mx.float16, q_len=s, hq=hq,
            gate=mx.contiguous(gate_strided),
        )
        mx.eval(o_view, o_ref, t_view, t_ref, tp_view, tp_ref)
        assert np.array_equal(np.asarray(o_view.view(mx.uint16)), np.asarray(o_ref.view(mx.uint16))), label
        assert np.array_equal(np.asarray(t_view.view(mx.uint16)), np.asarray(t_ref.view(mx.uint16))), label
        assert np.array_equal(np.asarray(tp_view.view(mx.uint16)), np.asarray(tp_ref.view(mx.uint16))), label

    # kv_int8_nax_combine(..., gate=...) with strided partial buffers.
    fused_m = s * (hq // hkv)
    po_big = mx.array(rng.standard_normal((hkv, fused_m, 4, d)).astype(np.float32))
    pm_big = mx.array(rng.standard_normal((hkv, fused_m, 4)).astype(np.float32))
    pl_big = mx.array(np.abs(rng.standard_normal((hkv, fused_m, 4)).astype(np.float32)) + 0.1)
    c_view = kvi8.kv_int8_nax_combine(
        po_big[:, :, ::2, :], pm_big[:, :, ::2], pl_big[:, :, ::2],
        hkv=hkv, gqa=hq // hkv, q_len=s, head_dim=d, out_dtype=mx.float16, gate=gate_strided,
    )
    c_ref = kvi8.kv_int8_nax_combine(
        mx.contiguous(po_big[:, :, ::2, :]),
        mx.contiguous(pm_big[:, :, ::2]),
        mx.contiguous(pl_big[:, :, ::2]),
        hkv=hkv, gqa=hq // hkv, q_len=s, head_dim=d, out_dtype=mx.float16,
        gate=mx.contiguous(gate_strided),
    )
    mx.eval(c_view, c_ref)
    assert np.array_equal(np.asarray(c_view.view(mx.uint16)), np.asarray(c_ref.view(mx.uint16)))


# ---------------------------------------------------------------------------
# 3. Parity: prequant, inline-Q, gate, kv_len_bias, tree masks, NT
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("head_dim,hq,hkv,s", [(256, 16, 2, 4), (256, 12, 2, 8), (128, 16, 2, 4)])
def test_prequant_inline_q_and_gated_tok_attend_parity(dtype, head_dim, hq, hkv, s):
    rng = np.random.default_rng(77 + head_dim + hq + s)
    cap = 512
    q_raw = mx.array(rng.standard_normal((1, s, hq, head_dim)).astype(np.float32)).astype(dtype)
    k_raw = mx.array(rng.standard_normal((1, s, hkv, head_dim)).astype(np.float32)).astype(dtype)
    v_raw = mx.array(rng.standard_normal((1, s, hkv, head_dim)).astype(np.float32)).astype(dtype)
    gate = mx.array(rng.standard_normal((1, s, hq, head_dim)).astype(np.float32)).astype(dtype)

    prefix = 64
    pk = mx.array(rng.standard_normal((1, hkv, prefix, head_dim)).astype(np.float32)).astype(dtype)
    pv = mx.array(rng.standard_normal((1, hkv, prefix, head_dim)).astype(np.float32)).astype(dtype)
    bank_dyn = qkc.SymInt8KVBank.from_bf16_kv(pk, pv, capacity=cap)
    bank_ref = qkc.SymInt8KVBank.from_bf16_kv(pk, pv, capacity=cap)
    mx.eval(*bank_dyn.leaves(), *bank_ref.leaves())

    wpos = mx.array([prefix], dtype=mx.int32)
    scale = head_dim ** -0.5

    q_bhsd = q_raw.transpose(0, 2, 1, 3)
    k_bhsd = k_raw.transpose(0, 2, 1, 3)
    v_bhsd = v_raw.transpose(0, 2, 1, 3)
    bank_dyn.append(k_bhsd, v_bhsd, wpos)
    bank_ref.append(k_bhsd, v_bhsd, prefix)
    qi8_f, qsc_f = kvi8.quantize_q_sym_int8(q_bhsd, hkv, pad_to_multiple=1, min_padded_m=16 * s)

    # Strided broadcast tok_idx + tree ancestors_u32.
    ksel = prefix + s
    tok_idx = mx.broadcast_to(mx.arange(ksel, dtype=mx.int32)[None, :], (s, ksel))
    tok_ok = mx.ones((s, ksel), dtype=mx.bool_)
    # Binary-tree ancestor mask: 0 is root, parent of j is (j-1)//2.
    anc_np = np.zeros((s,), dtype=np.uint32)
    for j in range(s):
        cur = j
        m = 0
        while cur >= 0:
            m |= 1 << cur
            cur = (cur - 1) // 2 if cur > 0 else -1
        anc_np[j] = m
    anc = mx.array(anc_np, dtype=mx.uint32)

    out_preq = kvi8.kv_int8_nax_attend_tokens(
        qi8_f, *bank_dyn.leaves(), tok_idx, tok_ok,
        scale=scale, kv_len=wpos, kv_len_bias=s,
        anchor_pos=wpos, ancestors_u32=anc,
        q_sc=qsc_f, gate=gate, nontemporal_kv=True,
    )
    out_inline = kvi8.kv_int8_nax_attend_tokens(
        q_bhsd, *bank_ref.leaves(), tok_idx, tok_ok,
        scale=scale, kv_len=prefix + s,
        anchor_pos=prefix, ancestors_u32=anc,
        gate=gate, inline_q=True, nontemporal_kv=True,
    )
    out_ext = kvi8.kv_int8_nax_attend_tokens(
        q_bhsd, *bank_ref.leaves(), tok_idx, tok_ok,
        scale=scale, kv_len=prefix + s,
        anchor_pos=prefix, ancestors_u32=anc,
        inline_q=False, nontemporal_kv=False,
    )
    out_ext_gated = (out_ext.transpose(0, 2, 1, 3) * mx.sigmoid(gate)).astype(dtype)
    mx.eval(out_preq, out_inline, out_ext_gated)

    assert tuple(out_preq.shape) == (1, s, hq, head_dim)
    p_f = np.asarray(out_preq.astype(mx.float32))
    i_f = np.asarray(out_inline.astype(mx.float32))
    e_f = np.asarray(out_ext_gated.astype(mx.float32))
    denom = float(np.sqrt(np.mean(e_f ** 2))) + 1e-6
    assert float(np.sqrt(np.mean((i_f - e_f) ** 2))) / denom < 1e-4
    assert float(np.sqrt(np.mean((p_f - e_f) ** 2))) / denom < 1e-4


# ---------------------------------------------------------------------------
# 4. 27B NDH=4 + Tree Masks (sdpa_nax_flash_dsplit, qsa_nax_split_verify, qsa_rows_attend)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_27b_ndh4_and_tree_masks(dtype):
    assert nax_detect.nax_available(), "expected Apple10+ NAX on M5 Max"
    rng = np.random.default_rng(2727)
    hq, hkv, s, d, cap = 12, 2, 8, 256, 512  # 27B GQA=6
    q = mx.array(rng.standard_normal((1, hq, s, d)).astype(np.float32)).astype(dtype)
    k = mx.array(rng.standard_normal((1, hkv, cap, d)).astype(np.float32)).astype(dtype)
    v = mx.array(rng.standard_normal((1, hkv, cap, d)).astype(np.float32)).astype(dtype)
    gate = mx.array(rng.standard_normal((1, s, hq, d)).astype(np.float32)).astype(dtype)
    scale = d ** -0.5

    kv_len = 200
    anchor = kv_len - s
    anc_np = np.array([1, 3, 5, 11, 19, 37, 69, 139], dtype=np.uint32)
    anc = mx.array(anc_np, dtype=mx.uint32)

    # Build FP32 tree reference over dense [0..kv_len).
    mask = np.zeros((s, kv_len), dtype=bool)
    mask[:, :anchor] = True
    for r in range(s):
        for j in range(s):
            if (int(anc_np[r]) >> j) & 1:
                mask[r, anchor + j] = True
    q_np = np.asarray(q.astype(mx.float32))
    k_np = np.asarray(k[:, :, :kv_len, :].astype(mx.float32))
    v_np = np.asarray(v[:, :, :kv_len, :].astype(mx.float32))
    ref = _np_attention_ref(q_np, k_np, v_np, mask, scale)

    # Dense tree via qsa_nax_split_verify NDH=4 + NT_KV=True.
    got_dense = qsv.qsa_nax_split_verify_dense(
        q, k, v, gate, scale=scale, kv_len=kv_len,
        ndh=4, nontemporal_kv=True, ancestors_u32=anc, anchor_pos=anchor,
    ).reshape((1, s, hq, d))
    sig_np = _np_exact_sigmoid(np.asarray(gate.astype(mx.float32)), dtype)
    ref_gated = ref.transpose(0, 2, 1, 3) * sig_np
    mx.eval(got_dense)
    rel_d = float(np.sqrt(np.mean((np.asarray(got_dense.astype(mx.float32)) - ref_gated) ** 2)) / np.sqrt(np.mean(ref_gated ** 2)))
    assert rel_d < 0.008

    # Token-list tree via qsa_nax_split_verify NDH=4 AND qsa_rows_attend exact Class A path.
    tok_idx = mx.broadcast_to(mx.arange(kv_len, dtype=mx.int32)[None, :], (s, kv_len))
    tok_ok = mx.ones((s, kv_len), dtype=mx.bool_)
    got_tok_4 = qsv.qsa_nax_split_verify_tokens(
        q, k, v, tok_idx, tok_ok, scale=scale,
        ndh=4, nontemporal_kv=True, ancestors_u32=anc, anchor_pos=anchor,
    )
    got_tok_2 = qsv.qsa_nax_split_verify_tokens(
        q, k, v, tok_idx, tok_ok, scale=scale,
        ndh=2, nontemporal_kv=False, ancestors_u32=anc, anchor_pos=anchor,
    )
    got_ra = qra.attention(
        q, k, v, tok_idx, tok_ok, scale,
        use_nax_split=False, ancestors_u32=anc, anchor_pos=anchor,
    )
    mx.eval(got_tok_4, got_tok_2, got_ra)
    ref_rms = float(np.sqrt(np.mean(ref ** 2)))
    for label, arr in (("ndh4", got_tok_4), ("ndh2", got_tok_2), ("rows_attend", got_ra)):
        err = float(np.sqrt(np.mean((np.asarray(arr.astype(mx.float32)) - ref) ** 2))) / ref_rms
        assert err < 0.008, f"{label} rel_rms={err:.5f}"

    # Blocks tree via qsa_nax_split_verify_blocks (anchor=192, kv_len=200 -> 48 complete blocks + 2 window blocks).
    n_blk = anchor // 4 + s // 4
    b_ids = mx.broadcast_to(mx.arange(n_blk, dtype=mx.int32)[None, :], (s, n_blk))
    b_ok = mx.ones((s, n_blk), dtype=mx.bool_)
    got_blk = qsv.qsa_nax_split_verify_blocks(
        q, k, v, b_ids, b_ok, pos_start=anchor, total_tokens=kv_len,
        scale=scale, ndh=4, nontemporal_kv=True, ancestors_u32=anc, anchor_pos=anchor,
    )
    mx.eval(got_blk)
    err_b = float(np.sqrt(np.mean((np.asarray(got_blk.astype(mx.float32)) - ref) ** 2))) / ref_rms
    assert err_b < 0.008

    # sdpa_nax_flash_dsplit NT_KV=True matches NT_KV=False bit-for-bit at NDH=4.
    o_nt = sdd.sdpa_nax_flash_dsplit(queries=q[:, :, :4, :], keys=k, values=v, offset=kv_len, scale=scale, ndh=4, nontemporal_kv=True)
    o_ca = sdd.sdpa_nax_flash_dsplit(queries=q[:, :, :4, :], keys=k, values=v, offset=kv_len, scale=scale, ndh=4, nontemporal_kv=False)
    assert o_nt is not None and o_ca is not None
    mx.eval(o_nt, o_ca)
    assert np.array_equal(np.asarray(o_nt.view(mx.uint16)), np.asarray(o_ca.view(mx.uint16)))


# ---------------------------------------------------------------------------
# 5. QSA Verify Indexer: TG Q-staging + NT bit-exact
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_qsa_verify_select_pooled_bit_exact(dtype, monkeypatch):
    rng = np.random.default_rng(9001)
    s, h, d, cap = 8, 4, 128, 2560
    q = mx.array(rng.standard_normal((1, s, h, d)).astype(np.float32)).astype(dtype)
    pooled = mx.array(rng.standard_normal((1, cap, d)).astype(np.float32)).astype(dtype)
    pos = mx.array([cap * 4 - 16], dtype=mx.int32)
    div = mx.array([math.sqrt(float(d))], dtype=mx.float32)

    # Compare STAGE_Q + NT explicitly against un-staged cached kernel (Class A bit-exact!).
    monkeypatch.setenv("MTPLX_QSA_VERIFY_SELECT_NT", "1")
    got_opt = qvs.pooled_block_scores(q, pooled, pos, div, ratio=4, divide=0, fma_tie=True)
    k_sq = qvs._pooled_scores_kernel(h, d, 4, 0, True, stage_q_rows=s, nt_pooled=True)
    (got_sq,) = k_sq(
        inputs=[q, pooled, pos, div, mx.array([cap], dtype=mx.uint32)],
        template=[("QT", dtype), ("KT", dtype)],
        grid=(((cap + 7) // 8) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(s, cap)],
        output_dtypes=[mx.float32],
    )
    k_plain = qvs._pooled_scores_kernel(h, d, 4, 0, True, stage_q_rows=0, nt_pooled=False)
    (got_plain,) = k_plain(
        inputs=[q, pooled, pos, div, mx.array([cap], dtype=mx.uint32)],
        template=[("QT", dtype), ("KT", dtype)],
        grid=(((cap + 7) // 8) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(s, cap)],
        output_dtypes=[mx.float32],
    )
    mx.eval(got_opt, got_sq, got_plain)
    assert np.array_equal(np.asarray(got_opt.view(mx.uint32)), np.asarray(got_plain.view(mx.uint32)))
    assert np.array_equal(np.asarray(got_sq.view(mx.uint32)), np.asarray(got_plain.view(mx.uint32)))


# ---------------------------------------------------------------------------
# 6. QSA Prefill Flash (SPLIT_KEYS=2048 + 1-barrier PAIR) & Indexer Reuse
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_qsa_prefill_splitk_and_pair_and_indexer_reuse(dtype):
    rng = np.random.default_rng(2048)
    hq, hkv, d, ratio, topk = 16, 2, 256, 4, 512
    total_tokens = 16384
    rows = 16
    pos_start = total_tokens - rows
    q = mx.array(rng.standard_normal((1, hq, rows, d)).astype(np.float32)).astype(dtype)
    k = mx.array(rng.standard_normal((1, hkv, total_tokens, d)).astype(np.float32)).astype(dtype)
    v = mx.array(rng.standard_normal((1, hkv, total_tokens, d)).astype(np.float32)).astype(dtype)
    n_comp = (pos_start + 1) // ratio
    bids = np.stack([np.sort(rng.choice(n_comp, size=topk, replace=False)).astype(np.int32) for _ in range(rows)])
    bval = np.ones((rows, topk), dtype=bool)
    b_ids = mx.array(bids)
    b_ok = mx.array(bval)
    scale = d ** -0.5

    ref = qpf._launch("direct", q, k, v, b_ids, b_ok, pos_start=pos_start, total_tokens=total_tokens, scale=scale)
    out_pair = qpf._launch_pair(q, k, v, b_ids, b_ok, pos_start=pos_start, total_tokens=total_tokens, scale=scale)
    out_splitk = qpf._launch_splitk(
        q, k, v, b_ids, b_ok, pos_start=pos_start, total_tokens=total_tokens, scale=scale, n_splits=4
    )
    out_api = qpf.qsa_prefill_flash(
        q, k, v, b_ids, b_ok, pos_start=pos_start, total_tokens=total_tokens, scale=scale
    )
    mx.eval(ref, out_pair, out_splitk, out_api)
    ref_f = np.asarray(ref.astype(mx.float32))
    denom = float(np.sqrt(np.mean(ref_f ** 2)))
    for name, arr in (("pair", out_pair), ("splitk", out_splitk), ("api", out_api)):
        af = np.asarray(arr.astype(mx.float32))
        assert np.all(np.isfinite(af)), f"{name} produced non-finite"
        rel = float(np.sqrt(np.mean((af - ref_f) ** 2))) / denom
        assert rel < 0.01, f"{name} rel_rms={rel:.5f}"
    assert qpf.stats()["splitk_calls"] >= 1

    # Indexer prefill vectorized double-buffered reuse must be bit-exact vs tile kernel.
    iq = mx.array(rng.standard_normal((1, 64, 4, 128)).astype(np.float32)).astype(dtype)
    ip = mx.array(rng.standard_normal((1, 4096, 128)).astype(np.float32)).astype(dtype)
    s_tile = qip.qsa_indexer_prefill_scores_mpp(iq, ip)
    s_reuse = qip.qsa_indexer_prefill_scores_mpp_reuse(iq, ip)
    mx.eval(s_tile, s_reuse)
    assert np.array_equal(
        np.asarray(s_tile.view(mx.uint32)),
        np.asarray(s_reuse.view(mx.uint32)),
    )
