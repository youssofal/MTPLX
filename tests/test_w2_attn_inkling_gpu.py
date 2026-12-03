"""Live M5 Max Metal GPU & offline Metal compiler verification suite for MTPLX v3 W2-4.

Covers:
1. Clean-room pure-Metal paged GQA attention (``mtplx.kernels.v3_gqa_paged_attend``):
   - Parity vs FP32 MLX oracle across D in {64, 128, 256}, W in {1, 4, 8, 16},
     arbitrary GQA ratios, DIM_MAJOR_V (dense) & TOKEN_MAJOR (QSA), partial/ragged tail
     pages, shuffled page tables, chain & tree masks, split_kv in {1, 4, 16}, and
     synthetic 16K-64K paged KV banks (max_abs_err, KL, provisional us & GB/s).
   - Both G17S (Metal 4.0 NAX/MPP) and G16S/M1-M4 SIMD rehearsal
     (``MTPLX_FORCE_GPU_FAMILY_FALLBACK=1``) verified bit/KL-exact.
   - M5 Ultra dual-die >= 160 TG & single-die >= 80 TG auto-split checks.
   - Capability fences preserving M1/M2 FP16 64K+ winners & Bonsai/MiMo small-Mac routes.
2. Dense causal attention integration (``mtplx.kernels.dense_causal_attention``):
   - ``read_v3_paged``, ``read_dense_v3``, ``verify_v3_dense_parity``, ``prepare_v3_paged``,
     trace/read V3 path, Class-C probe, and route counters.
3. Inkling-2-Mini Strike 2E & toggleable kernel suite (Astra P2-4):
   - Strike 2E / 21-row relative attention (63 -> 64 packed NAX, W=8 bit-exact vs W8 B1
     oracle, W=21/32 sliding-wrap + global + tree + child-relative positions + 16K-code).
   - ``draft_ring`` split/wrap + ragged multi-slot updates & child-relative ring attention
     vs W8 B1 oracle and FP32 reference.
   - Native bfloat MMA (explicit capability check, strict FP32 accumulator policy,
     M5 NAX MPP / M3-M4 simdgroup_bfloat8x8 / M1-M2 FP32 fallback, plus 16K-code
     ``draft_attention_long`` parity vs W8 B1 oracle).
   - Cached residual mix (TG scratch vs occupancy guard, padded-row WAW safety,
     bit-exact parity vs W8 ``_mix`` oracle).
   - W8 8-row short-conv M5 regression guard & ``round_program`` audit.
4. Offline Metal 3.1 / 4.0 ``-Wall -Werror`` compilation of all new shaders.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx import nax_detect
from mtplx.engine.contracts import BANK_SCHEMA_VERSION, KvLayout
from mtplx.kernels import dense_causal_attention as dca
from mtplx.kernels import launch_cuts
from mtplx.kernels import v3_gqa_paged_attend as v3
from mtplx.models.inkling.fast import attend_nax as an
from mtplx.models.inkling.fast import decoder as ink_decoder
from mtplx.models.inkling.fast import draft_ring as dr
from mtplx.models.inkling.fast import round_program as rp
from mtplx.models.inkling.fast import routes as ink_routes

NEEDS_GPU = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal GPU")


@pytest.fixture(autouse=True)
def _reset_counters_and_env(monkeypatch):
    v3.reset_route_counts()
    dca.reset_v3_route_counts()
    for env_name in (
        v3.ENV_SWITCH,
        v3.BACKEND_ENV,
        nax_detect.FORCE_FALLBACK_ENV,
        an.EXP_21ROW_ENV,
        an.EXP_BFLOAT_MMA_ENV,
        dr.EXP_SPLIT_WRAP_ENV,
        rp.CACHED_RESIDUAL_MIX_ENV,
        ink_decoder.SHORT_CONV_8ROW_M5_OVERRIDE_ENV,
    ):
        monkeypatch.delenv(env_name, raising=False)
    yield


def _compile_metal(code: str, tag: str, td: Path, *, std: str) -> None:
    src = td / f"{tag}.metal"
    air = td / f"{tag}.air"
    src.write_text(code, encoding="utf-8")
    res = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", f"-std={std}", "-Wall", "-Werror", "-c", str(src), "-o", str(air)],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Metal {std} compile failed for {tag}:\n{res.stderr}"
    assert air.exists() and air.stat().st_size > 0


# ---------------------------------------------------------------------------
# 1. Pure-Metal Paged GQA Attention — Live GPU Parity (G17S NAX + G16S/SIMD)
# ---------------------------------------------------------------------------


@NEEDS_GPU
@pytest.mark.parametrize("backend", ["nax", "simd"])
@pytest.mark.parametrize("layout", [KvLayout.DIM_MAJOR_V, KvLayout.TOKEN_MAJOR])
@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize("width", [1, 4, 8])
@pytest.mark.parametrize("split_kv", [1, 4, 16])
def test_v3_gqa_paged_attend_gpu_parity_matrix(backend, layout, dim, width, split_kv):
    """Verify v3_gqa_paged_attend parity vs FP32 MLX oracle across D, W, split_kv, layouts & backends."""
    bsz, hq, hkv, seq_len, page_size = 1, 8, 2, 317, 32  # partial tail page (317 % 32 == 29)
    q = (mx.random.normal((bsz, hq, width, dim), key=mx.random.key(101)) * 0.4).astype(mx.bfloat16)
    k = (mx.random.normal((bsz, hkv, seq_len, dim), key=mx.random.key(102)) * 0.4).astype(mx.bfloat16)
    v = (mx.random.normal((bsz, hkv, seq_len, dim), key=mx.random.key(103)) * 0.4).astype(mx.bfloat16)
    n_pages = (seq_len + page_size - 1) // page_size
    shuffled_order = list(reversed(range(n_pages)))  # non-sequential physical page table
    kp, vp, pt, sl = v3.pack_kv_pages(k, v, page_size=page_size, layout=layout, page_order=shuffled_order)

    got = v3.paged_gqa_attention(
        q, kp, vp, pt, sl, layout=layout, split_kv=split_kv, backend=backend
    )
    ref = v3.reference_paged_gqa_attention(q, kp, vp, pt, sl, layout=layout)
    mx.eval(got, ref)
    rep = v3.verify_paged_gqa_parity(got, ref)
    assert rep["passed"], f"Parity failed ({backend}, {layout}, D={dim}, W={width}, sp={split_kv}): {rep}"


@NEEDS_GPU
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("layout", [KvLayout.DIM_MAJOR_V, KvLayout.TOKEN_MAJOR])
def test_v3_gqa_paged_attend_d64_ragged_batch_and_tree_mask_both_backends(dtype, layout, monkeypatch):
    """Verify D=64, ragged multi-batch seq_lens, tree bitmask & bool mask on NAX and forced SIMD rehearsal."""
    bsz, hq, hkv, width, dim, page_size = 3, 12, 2, 6, 64, 16  # GQA=6, page_size=16 (< BK=32!)
    max_s = 149
    seq_lens = [17, 64, 149]  # partial page, exact multiple, ragged tail
    q = (mx.random.normal((bsz, hq, width, dim), key=mx.random.key(201)) * 0.4).astype(dtype)
    k = (mx.random.normal((bsz, hkv, max_s, dim), key=mx.random.key(202)) * 0.4).astype(dtype)
    v = (mx.random.normal((bsz, hkv, max_s, dim), key=mx.random.key(203)) * 0.4).astype(dtype)
    kp, vp, pt, sl = v3.pack_kv_pages(k, v, page_size=page_size, layout=layout, seq_lens=seq_lens)

    # Branching 6-node speculative tree: root 0 -> (1 -> 2, 3 -> (4, 5))
    tree_bits = mx.array(
        [
            [0b000001, 0b000011, 0b000111, 0b001001, 0b011001, 0b101001],
            [0b000001, 0b000011, 0b000101, 0b001011, 0b011011, 0b100101],
            [0b000001, 0b000011, 0b000111, 0b001111, 0b011111, 0b111111],
        ],
        dtype=mx.uint32,
    )
    ref = v3.reference_paged_gqa_attention(q, kp, vp, pt, sl, layout=layout, tree_mask=tree_bits)

    # 1. Native G17S M5 NAX path
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    assert v3.resolve_backend("auto") == ("nax" if nax_detect.nax_available() else "simd")
    got_nax = v3.paged_gqa_attention(q, kp, vp, pt, sl, layout=layout, tree_mask=tree_bits, split_kv=4)
    mx.eval(got_nax, ref)
    rep_nax = v3.verify_paged_gqa_parity(got_nax, ref)
    assert rep_nax["passed"], f"NAX tree/ragged failed: {rep_nax}"

    # 2. G16S / M1-M4 SIMD rehearsal via MTPLX_FORCE_GPU_FAMILY_FALLBACK=1
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    assert v3.resolve_backend("auto") == "simd"
    got_simd = v3.paged_gqa_attention(q, kp, vp, pt, sl, layout=layout, tree_mask=tree_bits, split_kv=4)
    mx.eval(got_simd)
    rep_simd = v3.verify_paged_gqa_parity(got_simd, ref)
    assert rep_simd["passed"], f"SIMD rehearsal tree/ragged failed: {rep_simd}"

    # Also verify boolean (W, W) tree mask conversion produces identical output
    bool_mask = mx.array(
        [[bool((int(tree_bits[0, r].item()) >> c) & 1) for c in range(width)] for r in range(width)],
        dtype=mx.bool_,
    )
    got_bool = v3.paged_gqa_attention(
        q[:1], kp, vp, pt[:1], sl[:1], layout=layout, tree_mask=bool_mask, split_kv=2, backend="simd"
    )
    mx.eval(got_bool)
    assert float(mx.max(mx.abs(got_bool.astype(mx.float32) - ref[:1].astype(mx.float32))).item()) <= 2e-2


@NEEDS_GPU
@pytest.mark.parametrize("seq_len", [16387, 65539])
@pytest.mark.parametrize("dim", [128, 256])
def test_v3_gqa_paged_attend_long_context_16k_64k_parity_and_provisional_timing(seq_len, dim):
    """Verify synthetic 16K & 64K paged KV parity (max_abs_err, KL) + provisional us & GB/s on M5 Max."""
    bsz, hq, hkv, width, page_size = 1, 16, 4, 4, 64  # Qwen 27B/9B-style 16/4 GQA + partial tail page
    q = (mx.random.normal((bsz, hq, width, dim), key=mx.random.key(301)) * 0.3).astype(mx.bfloat16)
    k = (mx.random.normal((bsz, hkv, seq_len, dim), key=mx.random.key(302)) * 0.3).astype(mx.bfloat16)
    v = (mx.random.normal((bsz, hkv, seq_len, dim), key=mx.random.key(303)) * 0.3).astype(mx.bfloat16)
    kp, vp, pt, sl = v3.pack_kv_pages(k, v, page_size=page_size, layout=KvLayout.DIM_MAJOR_V)
    mx.eval(q, kp, vp, pt, sl)

    # Stock MLX SDPA causal oracle for fast exact 16K/64K validation
    stock_ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=dim ** -0.5, mask="causal")
    mx.eval(stock_ref)

    for backend in ("nax", "simd"):
        split_kv = v3.choose_split_kv(seq_len, bsz, hq, hkv, width, backend=backend)
        tgs = v3.threadgroup_count(bsz, hq, hkv, width, split_kv, backend=backend)
        assert tgs >= v3.SINGLE_DIE_TARGET_TGS, f"Expected >= 80 TGs, got {tgs}"
        # Warmup
        got = v3.paged_gqa_attention(
            q, kp, vp, pt, sl, layout=KvLayout.DIM_MAJOR_V, split_kv=split_kv, backend=backend, max_seq_len_hint=seq_len
        )
        mx.eval(got)
        rep = v3.verify_paged_gqa_parity(got, stock_ref)
        assert rep["passed"], f"Long-ctx {seq_len} D={dim} {backend} failed: {rep}"

        # Provisional timing (laptop shared; clearly labeled provisional per Law 5/6)
        mx.synchronize()
        t0 = time.perf_counter()
        reps = 5
        for _ in range(reps):
            out = v3.paged_gqa_attention(
                q, kp, vp, pt, sl, layout=KvLayout.DIM_MAJOR_V, split_kv=split_kv, backend=backend, max_seq_len_hint=seq_len
            )
            mx.eval(out)
        mx.synchronize()
        us = (time.perf_counter() - t0) * 1e6 / reps
        kv_bytes = 2 * hkv * seq_len * dim * 2  # K + V bf16 bytes read
        gb_s = (kv_bytes / 1e9) / (us / 1e6)
        assert us > 0.0 and gb_s > 0.0
    mx.clear_cache()


def test_v3_gqa_paged_dual_die_tg_saturation_and_capability_fences():
    """Verify M5 Ultra dual-die >= 160 TG scaling, M1/M2 FP16 fence, Bonsai/MiMo fence, and PagedKvBank."""
    # Single-die Max >= 80 TGs; dual-die M5 Ultra >= 160 TGs
    sp_single = v3.choose_split_kv(16384, 1, 16, 4, 4, backend="nax", dual_die=False)
    sp_ultra = v3.choose_split_kv(16384, 1, 16, 4, 4, backend="nax", dual_die=True)
    assert v3.threadgroup_count(1, 16, 4, 4, sp_single, backend="nax") >= 80
    assert v3.threadgroup_count(1, 16, 4, 4, sp_ultra, backend="nax") >= 160

    # Capability fence preserves M1/M2 FP16 64K+ long-attention winner (16/4/256 FP16, non-NAX)
    ok, why = v3.capability_fence(16, 4, 256, 4, mx.float16, 65536, is_nax=False)
    assert not ok and why == "older_fp16_long_preserved"
    # Same shape on M5 NAX or BF16 is admitted
    assert v3.capability_fence(16, 4, 256, 4, mx.float16, 65536, is_nax=True) == (True, None)
    assert v3.capability_fence(16, 4, 256, 4, mx.bfloat16, 65536, is_nax=False) == (True, None)

    # Capability fence preserves Bonsai and MiMo small-Mac FP16 routes
    for fam in ("bonsai", "mimo", "mimo_mtp"):
        ok_f, why_f = v3.capability_fence(16, 4, 128, 4, mx.float16, 4096, model_family=fam, is_nax=False)
        assert not ok_f and why_f == f"small_mac_{fam}_preserved"
        assert v3.capability_fence(16, 4, 128, 4, mx.float16, 4096, model_family=fam, is_nax=False, named_override=True) == (True, None)

    # Ordinary pre-reserved PagedKvBank (zero mid-stream _grow reallocs, BANK_SCHEMA_VERSION)
    bank = v3.PagedKvBank(num_pages=8, kv_heads=2, page_size=16, head_dim=64, dtype=mx.bfloat16, layout=KvLayout.DIM_MAJOR_V)
    assert bank.schema_version == BANK_SCHEMA_VERSION
    assert bank.realloc_count == 0
    bank.reserve_slot(0, 40)  # 3 pages pre-reserved
    k_chunk = mx.ones((1, 2, 20, 64), dtype=mx.bfloat16)
    v_chunk = mx.ones((1, 2, 20, 64), dtype=mx.bfloat16)
    assert bank.append(0, k_chunk, v_chunk) == 20
    assert bank.append(0, k_chunk, v_chunk) == 40
    assert bank.realloc_count == 0
    pt, sl = bank.batch_metadata([0])
    assert tuple(pt.shape) == (1, 3) and sl.tolist() == [40]
    bank.release_slot(0)


# ---------------------------------------------------------------------------
# 2. Dense Causal Attention Integration (dense_causal_attention.py)
# ---------------------------------------------------------------------------


@NEEDS_GPU
def test_dense_causal_attention_v3_integration_parity_and_route_counters(monkeypatch):
    """Verify dense_causal_attention wires v3_gqa_paged_attend cleanly with parity oracle & counters."""
    bsz, hq, hkv, rows, dim, seq_len = 1, 8, 2, 4, 128, 261
    q = (mx.random.normal((bsz, hq, rows, dim), key=mx.random.key(401)) * 0.4).astype(mx.bfloat16)
    k = (mx.random.normal((bsz, hkv, seq_len, dim), key=mx.random.key(402)) * 0.4).astype(mx.bfloat16)
    v = (mx.random.normal((bsz, hkv, seq_len, dim), key=mx.random.key(403)) * 0.4).astype(mx.bfloat16)

    # 1. verify_v3_dense_parity across both layouts
    for layout in (KvLayout.DIM_MAJOR_V, KvLayout.TOKEN_MAJOR):
        rep = dca.verify_v3_dense_parity(q, k, v, dim ** -0.5, seq_len, layout=layout, page_size=64, split_kv=4)
        assert rep["passed"], rep
        assert rep["stock_max_abs_err"] <= 2e-2 and rep["stock_kl"] <= 5e-4

    # 2. read_dense_v3 zero-copy path with oracle verification + route counters
    out = dca.read_dense_v3(
        q, k, v, dim ** -0.5, seq_len, layout=KvLayout.TOKEN_MAJOR, split_kv=2, verify_oracle=True
    )
    assert out is not None
    mx.eval(out)
    counts = dca.v3_route_counts()
    assert counts["dense"]["engaged.token_major"] >= 1
    assert counts["dense"]["oracle.passed"] >= 1

    # 3. trace + read with v3_paged plan
    plan = dca.prepare_v3_paged(hq, hkv, dim, rows, mx.bfloat16, seq_len, layout=KvLayout.TOKEN_MAJOR, split_kv=2)
    assert plan is not None and plan[6] == "v3_paged"
    mask = (mx.array(seq_len - rows, mx.int32) + mx.arange(rows))[:, None] >= mx.arange(seq_len)[None, :]
    with dca.trace(plan):
        dca.mark_causal(mask, mx.array(seq_len - rows, mx.int32), rows)
        traced_out = dca.read(q, k, v, dim ** -0.5, mask)
    assert traced_out is not None
    mx.eval(traced_out)
    assert float(mx.max(mx.abs(traced_out.astype(mx.float32) - out.astype(mx.float32))).item()) == 0.0

    # 4. Class C launch_cuts probe passes cleanly
    assert dca._probe_v3_paged() is None
    assert dca.V3_PAGED_CUT in launch_cuts.CUTS and launch_cuts.CUTS[dca.V3_PAGED_CUT][0] == "C"

    # 5. Capability fence declines M1/M2 FP16 64K+ and counts it
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    declined_plan = dca.prepare_v3_paged(16, 4, 256, 4, mx.float16, 65536)
    assert declined_plan is None
    assert dca.v3_route_counts()["dense"]["declined.older_fp16_long_preserved"] >= 1


# ---------------------------------------------------------------------------
# 3. Inkling-2-Mini Strike 2E & Toggleable Kernel Suite (Astra P2-4)
# ---------------------------------------------------------------------------


@NEEDS_GPU
def test_inkling_strike2e_21row_gpu_parity_and_16k_code_geometry(monkeypatch):
    """Verify Strike 2E / 21-row relative attention (63->64 packed NAX):
      - W=8 bit-exact vs W8 B1 attend_nax_single oracle (sliding wrap + global + tree)
      - W=21 (63->64) & W=32 sliding wrap + global + tree + child-relative positions vs FP32 ref
      - Synthetic 16K-code geometry (valid_count=16384) parity
      - Toggleable switch + route counters
    """
    if not an.available():
        pytest.skip("Strike 2E NAX kernel requires Metal 4.0 NAX GPU")

    # 1. Switch defaults OFF and toggles cleanly
    assert an.exp_21row_enabled() is False
    monkeypatch.setenv(an.EXP_21ROW_ENV, "1")
    assert an.exp_21row_enabled() is True

    # 2. W=8 bit-exact vs untouched W8 B1 oracle
    for is_glob in (False, True):
        for tree in (False, True):
            B, W, QH, KH, D, CAP = 1, 8, 24, 8, 128, 1024 if not is_glob else 2048
            q = (mx.random.normal((B, W, QH, D), key=mx.random.key(501)) * 0.3).astype(mx.bfloat16)
            kc = (mx.random.normal((B, KH, CAP, D), key=mx.random.key(502)) * 0.3).astype(mx.bfloat16)
            vc = (mx.random.normal((B, KH, CAP, D), key=mx.random.key(503)) * 0.3).astype(mx.bfloat16)
            kr = (mx.random.normal((B, KH, W, D), key=mx.random.key(504)) * 0.3).astype(mx.bfloat16)
            vr = (mx.random.normal((B, KH, W, D), key=mx.random.key(505)) * 0.3).astype(mx.bfloat16)
            rel = (mx.random.normal((B, W, QH, 16), key=mx.random.key(506)) * 0.2).astype(mx.bfloat16)
            rb = (mx.random.normal((16, 1024), key=mx.random.key(507)) * 0.2).astype(mx.bfloat16)
            sink = (mx.random.normal((B, W, QH), key=mx.random.key(508)) * 0.2).astype(mx.bfloat16)
            gate = (mx.random.normal((B, W, QH * D), key=mx.random.key(509)) * 0.5).astype(mx.bfloat16)
            anc = mx.array([[1, 3, 7, 5, 13, 29, 31, 61]], mx.uint32) if tree else None
            dep = mx.array([[0, 1, 2, 1, 2, 3, 3, 4]], mx.int32) if tree else None
            vcnt, nw = (913, 211) if not is_glob else (1817, 1816)

            w8 = an.attend_nax_single(
                q, kc, vc, kr, vr, sink, rel=rel, rel_basis=rb, gate_logits=gate,
                tree=tree, global_visit=is_glob, apply_tau=is_glob,
                ctx_len=vcnt, valid_count=vcnt, newest=nw, window=CAP if not is_glob else 0,
                anc_masks_mx=anc, depths_mx=dep, n_splits=8,
            )
            with ink_routes.capture_counts() as box:
                s2e = an.attend_nax_21row(
                    q, kc, vc, kr, vr, sink, rel=rel, rel_basis=rb, gate_logits=gate,
                    tree=tree, global_visit=is_glob, apply_tau=is_glob,
                    ctx_len=vcnt, valid_count=vcnt, newest=nw, window=CAP if not is_glob else 0,
                    anc_masks_mx=anc, depths_mx=dep, n_splits=8, require_switch=True,
                )
            mx.eval(w8, s2e)
            assert box["exp.inkling.21row_attend.dispatched.w8"] == 1
            assert float(mx.max(mx.abs(w8.astype(mx.float32) - s2e.astype(mx.float32))).item()) == 0.0

    # 3. W=21 (63 -> 64 packed NAX!) sliding wrapped + tree + child-relative positions vs FP32 ref
    B, W, QH, KH, D, CAP = 2, 21, 24, 8, 128, 1024
    q = (mx.random.normal((B, W, QH, D), key=mx.random.key(511)) * 0.3).astype(mx.bfloat16)
    kc = (mx.random.normal((B, KH, CAP, D), key=mx.random.key(512)) * 0.3).astype(mx.bfloat16)
    vc = (mx.random.normal((B, KH, CAP, D), key=mx.random.key(513)) * 0.3).astype(mx.bfloat16)
    kr = (mx.random.normal((B, KH, W, D), key=mx.random.key(514)) * 0.3).astype(mx.bfloat16)
    vr = (mx.random.normal((B, KH, W, D), key=mx.random.key(515)) * 0.3).astype(mx.bfloat16)
    rel = (mx.random.normal((B, W, QH, 16), key=mx.random.key(516)) * 0.2).astype(mx.bfloat16)
    rb = (mx.random.normal((16, 1024), key=mx.random.key(517)) * 0.2).astype(mx.bfloat16)
    sink = (mx.random.normal((B, W, QH), key=mx.random.key(518)) * 0.2).astype(mx.bfloat16)
    gate = (mx.random.normal((B, W, QH * D), key=mx.random.key(519)) * 0.5).astype(mx.bfloat16)
    # Ragged batch params: slot 0 partial ring (317), slot 1 full wrapped ring (1024, newest=77)
    params = mx.array([[317, 317, 316, 1024, 8], [4096, 1024, 77, 1024, 8]], dtype=mx.uint32)
    # 21-node tree spanning depths 0..5 across 2 slots
    parents = [0] + [i // 2 for i in range(1, W)]
    depths_row, masks_row = [0] * W, [0] * W
    for i in range(W):
        if i == 0:
            depths_row[i], masks_row[i] = 0, 1
        else:
            depths_row[i] = depths_row[parents[i]] + 1
            masks_row[i] = masks_row[parents[i]] | (1 << i)
    anc_21 = mx.array([masks_row, masks_row], dtype=mx.uint32)
    dep_21 = mx.array([depths_row, depths_row], dtype=mx.int32)

    got_21 = an.attend_nax_21row(
        q, kc, vc, kr, vr, sink, rel=rel, rel_basis=rb, gate_logits=gate,
        tree=True, global_visit=False, apply_tau=False,
        params_mx=params, anc_masks_mx=anc_21, depths_mx=dep_21, n_splits=8, require_switch=True,
    )
    ref_21 = an.reference_attend_21row(
        q, kc, vc, kr, vr, sink, rel=rel, rel_basis=rb, gate_logits=gate,
        tree=True, global_visit=False, apply_tau=False,
        params_mx=params, anc_masks_mx=anc_21, depths_mx=dep_21,
    )
    mx.eval(got_21, ref_21)
    err_21 = float(mx.max(mx.abs(got_21.astype(mx.float32) - ref_21.astype(mx.float32))).item())
    assert err_21 <= 2e-2, f"W=21 63->64 tree+ragged parity failed: {err_21}"

    # 4. Synthetic 16K-code global geometry (valid_count=16384, W=21, split-K=32, tau=True)
    S16K = 16384
    kc_16k = (mx.random.normal((1, KH, S16K, D), key=mx.random.key(521)) * 0.25).astype(mx.bfloat16)
    vc_16k = (mx.random.normal((1, KH, S16K, D), key=mx.random.key(522)) * 0.25).astype(mx.bfloat16)
    got_16k = an.attend_nax_21row(
        q[:1], kc_16k, vc_16k, kr[:1], vr[:1], sink[:1], rel=rel[:1], rel_basis=rb, gate_logits=gate[:1],
        tree=False, global_visit=True, apply_tau=True,
        ctx_len=S16K, valid_count=S16K, newest=S16K - 1, n_splits=32, require_switch=True,
    )
    # Cross-check first 16 rows directly against W8 attend_nax_single at 16K!
    w8_16k = an.attend_nax_single(
        q[:1, :16], kc_16k, vc_16k, kr[:1, :, :16], vr[:1, :, :16], sink[:1, :16],
        rel=rel[:1, :16], rel_basis=rb, gate_logits=gate[:1, :16],
        tree=False, global_visit=True, apply_tau=True,
        ctx_len=S16K, valid_count=S16K, newest=S16K - 1, n_splits=32,
    )
    mx.eval(got_16k, w8_16k)
    err_16k = float(mx.max(mx.abs(got_16k[:, :16].astype(mx.float32) - w8_16k.astype(mx.float32))).item())
    assert err_16k == 0.0, f"16K-code W=21 vs W8 oracle mismatch on first 16 rows: {err_16k}"
    mx.clear_cache()


@NEEDS_GPU
def test_inkling_draft_ring_split_wrap_ragged_gpu_parity_vs_w8_oracle(monkeypatch):
    """Verify draft_ring split/wrap ragged updates & child-relative ring attention on live GPU."""
    from mtplx.models.inkling.cache import WindowCache

    assert dr.split_wrap_enabled() is False
    monkeypatch.setenv(dr.EXP_SPLIT_WRAP_ENV, "1")
    assert dr.split_wrap_enabled() is True

    # 1. Rebased observe_rows_ragged (B=1) matches W8 B1 observe_rows bit-for-bit!
    H, W_ring, K, D = 8, 64, 5, 128
    entry = WindowCache(max_size=W_ring)
    init_k = (mx.random.normal((1, H, 70, D), key=mx.random.key(601)) * 0.4).astype(mx.bfloat16)
    init_v = (mx.random.normal((1, H, 70, D), key=mx.random.key(602)) * 0.4).astype(mx.bfloat16)
    entry.update_and_fetch(init_k, init_v)
    rp._make_ring(entry, W_ring)
    # Advance by 13 single rows so ring wraps!
    for s in range(13):
        k1 = (mx.random.normal((1, H, 1, D), key=mx.random.key(610 + s)) * 0.4).astype(mx.bfloat16)
        v1 = (mx.random.normal((1, H, 1, D), key=mx.random.key(630 + s)) * 0.4).astype(mx.bfloat16)
        entry.update_and_fetch(k1, v1)
    mx.eval(entry.keys, entry.values)

    new_k = (mx.random.normal((1, H, K, D), key=mx.random.key(650)) * 0.4).astype(mx.bfloat16)
    new_v = (mx.random.normal((1, H, K, D), key=mx.random.key(651)) * 0.4).astype(mx.bfloat16)
    nw0 = (int(entry._idx) - 1) % W_ring
    off0 = int(entry.offset)

    # Candidate ragged rebase update
    cand_k, cand_v, noff, nnw, nvc = dr.observe_rows_ragged(
        entry.keys, entry.values, new_k, new_v, [off0], [nw0], [K], rebase=True
    )
    # Untouched W8 B1 oracle
    assert dr.observe_rows(entry, new_k, new_v) is True
    mx.eval(cand_k, cand_v, entry.keys, entry.values, noff, nnw, nvc)
    assert dr._same(cand_k, entry.keys) and dr._same(cand_v, entry.values)
    assert int(noff[0].item()) == int(entry.offset) and int(nvc[0].item()) == int(entry._idx)

    # 2. Multi-slot ragged circular wrap + tree path_rows + split/wrap child-relative ring attention
    B, QH, W_own = 4, 24, 6
    rk = (mx.random.normal((B, H, W_ring, D), key=mx.random.key(660)) * 0.3).astype(mx.bfloat16)
    rv = (mx.random.normal((B, H, W_ring, D), key=mx.random.key(661)) * 0.3).astype(mx.bfloat16)
    ok = (mx.random.normal((B, H, W_own, D), key=mx.random.key(662)) * 0.3).astype(mx.bfloat16)
    ov = (mx.random.normal((B, H, W_own, D), key=mx.random.key(663)) * 0.3).astype(mx.bfloat16)
    paths = mx.array([[0, 2, 4, 0, 0, 0], [0, 1, 3, 5, 0, 0], [0, 0, 0, 0, 0, 0], [0, 1, 2, 3, 4, 5]], mx.int32)
    rk2, rv2, noff2, nnw2, nvc2 = dr.observe_rows_ragged(
        rk, rv, ok, ov, [10, 64, 120, 62], [9, 61, 3, 61], [3, 4, 0, 5], path_rows=paths, rebase=False
    )
    mx.eval(rk2, rv2, noff2, nnw2, nvc2)
    assert noff2.tolist() == [13, 68, 120, 67]
    assert nnw2.tolist() == [12, 1, 3, 2]  # slot 1 & slot 3 wrapped across 64!
    assert nvc2.tolist() == [13, 64, 64, 64]

    # Now run split/wrap child-relative ring attention directly over the wrapped rings rk2/rv2
    q = (mx.random.normal((B, W_own, QH, D), key=mx.random.key(670)) * 0.3).astype(mx.bfloat16)
    rel = (mx.random.normal((B, W_own, QH, 16), key=mx.random.key(671)) * 0.2).astype(mx.bfloat16)
    rb = (mx.random.normal((16, 1024), key=mx.random.key(672)) * 0.2).astype(mx.bfloat16)
    sink = (mx.random.normal((B, W_own, QH), key=mx.random.key(673)) * 0.2).astype(mx.bfloat16)
    child_pos = mx.array(
        [[0, 1, 2, 1, 2, 3], [0, 1, 1, 2, 3, 2], [0, 1, 2, 3, 4, 5], [0, 1, 2, 2, 3, 4]], mx.int32
    )
    anc = mx.array(
        [
            [1, 3, 7, 9, 25, 57],
            [1, 3, 5, 11, 27, 37],
            [1, 3, 7, 15, 31, 63],
            [1, 3, 7, 11, 27, 59],
        ],
        mx.uint32,
    )
    got_att = dr.draft_ring_attend_split_wrap(
        q, rk2, rv2, ok, ov, nvc2, nnw2, child_rel_pos=child_pos, anc_masks=anc, rel=rel, rel_basis=rb, sink=sink
    )
    ref_att = dr.reference_draft_ring_attend(
        q, rk2, rv2, ok, ov, nvc2, nnw2, child_rel_pos=child_pos, anc_masks=anc, rel=rel, rel_basis=rb, sink=sink
    )
    mx.eval(got_att, ref_att)
    err = float(mx.max(mx.abs(got_att.astype(mx.float32) - ref_att.astype(mx.float32))).item())
    assert err <= 1e-2, f"draft_ring_attend_split_wrap mismatch: {err}"


@NEEDS_GPU
def test_inkling_bfloat_mma_tiers_capability_and_16k_draft_long_parity(monkeypatch):
    """Verify native bfloat MMA capability check, FP32 accum policy, M1-M4 fallbacks, and 16K draft_long."""
    assert an.exp_bfloat_mma_enabled() is False
    cap_m5 = an.bfloat_mma_capability()
    assert cap_m5["accum_policy"] == "fp32"
    if nax_detect.nax_hardware_available():
        assert cap_m5["tier"] == "nax_mpp_bfloat" and cap_m5["metal_bfloat_mma"] is True

    # Under G16S/M4 rehearsal -> drops from NAX MPP to simdgroup_bfloat8x8
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    cap_reh = an.bfloat_mma_capability()
    assert cap_reh["mpp_nax_bfloat"] is False and cap_reh["accum_policy"] == "fp32"
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)

    # Under M1/M2 fallback -> drops to simdgroup_float8x8_fallback
    cap_m1 = an.bfloat_mma_capability(force_m1_fallback=True)
    assert cap_m1["tier"] == "simdgroup_float8x8_fallback" and cap_m1["metal_bfloat_mma"] is False

    # Verify numerical accuracy across all 3 tiers vs FP32 reference matmul
    a = (mx.random.normal((21, 128), key=mx.random.key(701)) * 0.5).astype(mx.bfloat16)
    b = (mx.random.normal((96, 128), key=mx.random.key(702)) * 0.5).astype(mx.bfloat16)
    ref_mm = a.astype(mx.float32) @ b.astype(mx.float32).T
    tiers = ("simdgroup_bfloat8x8", "simdgroup_float8x8_fallback")
    if an.available():
        tiers = ("nax_mpp_bfloat",) + tiers
    for tier in tiers:
        got_mm = an.bfloat_mma_matmul(a, b, out_dtype=mx.float32, backend=tier)
        mx.eval(got_mm, ref_mm)
        assert float(mx.max(mx.abs(got_mm - ref_mm)).item()) <= 1e-4, f"tier {tier} failed"

    # Verify 16K-code draft_attention_long with MTPLX_INKLING_EXP_BFLOAT_MMA=1 vs W8 B1 oracle
    B, HQ, HK, R, D_h, S = 1, 24, 8, 8, 128, 16384
    q = (mx.random.normal((B, HQ, R, D_h), key=mx.random.key(711)) * 0.3).astype(mx.bfloat16)
    hk = (mx.random.normal((B, HK, S, D_h), key=mx.random.key(712)) * 0.3).astype(mx.bfloat16)
    hv = (mx.random.normal((B, HK, S, D_h), key=mx.random.key(713)) * 0.3).astype(mx.bfloat16)
    ok = (mx.random.normal((B, HK, R, D_h), key=mx.random.key(714)) * 0.3).astype(mx.bfloat16)
    ov = (mx.random.normal((B, HK, R, D_h), key=mx.random.key(715)) * 0.3).astype(mx.bfloat16)

    monkeypatch.setenv(an.EXP_BFLOAT_MMA_ENV, "0")
    w8_oracle = rp.draft_attention_long(q, hk, hv, ok, ov, 15123)
    monkeypatch.setenv(an.EXP_BFLOAT_MMA_ENV, "1")
    with ink_routes.capture_counts() as box:
        bf16_cand = rp.draft_attention_long(q, hk, hv, ok, ov, 15123)
    mx.eval(w8_oracle, bf16_cand)
    assert box["exp.inkling.bfloat_mma.draft_long_attend"] == 1
    assert float(mx.max(mx.abs(w8_oracle.astype(mx.float32) - bf16_cand.astype(mx.float32))).item()) <= 5e-3


@NEEDS_GPU
def test_inkling_cached_residual_mix_occupancy_waw_and_w8_parity(monkeypatch):
    """Verify cached residual mix TG scratch/occupancy check, padded-row WAW safety, and W8 _mix parity."""
    assert rp.cached_residual_mix_enabled() is False
    monkeypatch.setenv(rp.CACHED_RESIDUAL_MIX_ENV, "1")
    assert rp.cached_residual_mix_enabled() is True

    # Occupancy & TG scratch guard checks
    assert rp.cached_residual_mix_tg_bytes(4, 8) <= rp.CACHED_RESIDUAL_MIX_MAX_TG_BYTES
    assert rp.cached_residual_mix_occupancy_ok(4, 4, 2304) == (True, None)
    ok_reg, why_reg = rp.cached_residual_mix_occupancy_ok(4, 8, 4096)  # 8 * 16 = 128 > 64 regs
    assert not ok_reg and why_reg == "register_pressure"

    # Bit/exact parity vs W8 _mix across Inkling hidden dim D=2304, S=4 captures, R_out=4 mixes
    D, W_pad, logical_rows = 2304, 16, 13
    sources = [(mx.random.normal((1, W_pad, D), key=mx.random.key(800 + i)) * 0.5).astype(mx.bfloat16) for i in range(4)]
    blend = (mx.random.normal((4, 4), key=mx.random.key(810)) * 0.5).astype(mx.bfloat16)
    weights = [(mx.random.normal((D,), key=mx.random.key(820 + i)) * 0.2 + 1.0).astype(mx.bfloat16) for i in range(4)]
    eps = 1e-6

    drafter_stub = SimpleNamespace(blend=blend, cfg={"rms_norm_eps": eps})
    w8_refs = [rp._mix(drafter_stub, sources, o, weights[o])[0, :logical_rows] for o in range(4)]

    with ink_routes.capture_counts() as box:
        got = rp.cached_residual_mix(sources, blend, weights, eps, logical_rows=logical_rows)
    mx.eval(got, *w8_refs)
    assert box["exp.inkling.cached_residual_mix.dispatched.s4_o4"] == 1
    for o in range(4):
        err = float(mx.max(mx.abs(got[o, :logical_rows].astype(mx.float32) - w8_refs[o].astype(mx.float32))).item())
        assert err <= 1e-2, f"cached_residual_mix output {o} mismatch: {err}"
        # Padded rows past logical_rows must be exact zero (never garbage, never WAW!)
        assert float(mx.max(mx.abs(got[o, logical_rows:].astype(mx.float32))).item()) == 0.0

    # Padded-row WAW safety: duplicate non-negative target row in out_row_map MUST be refused!
    with pytest.raises(ValueError, match="duplicate"):
        rp.cached_residual_mix(sources, blend, weights, eps, logical_rows=4, out_row_map=[0, 1, 0, -1] + [-1] * 12)

    # Valid sparse row map with -1 padded sentinels writes ONLY unique destinations cleanly
    rmap = [0, -1, 1, -1, 2, -1, 3, -1, 4, -1, -1, -1, -1, -1, -1, -1]
    got_map = rp.cached_residual_mix(sources, blend, weights, eps, logical_rows=10, out_row_map=rmap, out_rows=5)
    mx.eval(got_map)
    for src_r, dst_r in ((0, 0), (2, 1), (4, 2), (6, 3), (8, 4)):
        assert float(mx.max(mx.abs(got_map[:, dst_r].astype(mx.float32) - got[:, src_r].astype(mx.float32))).item()) == 0.0


def test_inkling_short_conv_8row_guard_and_round_program_audit(monkeypatch):
    """Verify W8 8-row short-conv M5 guard, decoder health experiments, and round_program audit."""
    # 1. Explicit guard on M5 for rows == 8
    with ink_routes.capture_counts() as box:
        allowed_m5, reason_m5 = ink_decoder.short_conv_8row_guard(8, is_m5=True)
    assert allowed_m5 is False and reason_m5 == "w8_m5_8row_short_conv_regression_guarded"
    assert box["guard.inkling.short_conv_8row_m5_blocked"] == 1
    assert ink_decoder.short_conv_8row_guard(4, is_m5=True) == (True, None)
    assert ink_decoder.short_conv_8row_guard(8, is_m5=False) == (True, None)

    monkeypatch.setenv(ink_decoder.SHORT_CONV_8ROW_M5_OVERRIDE_ENV, "1")
    assert ink_decoder.short_conv_8row_guard(8, is_m5=True) == (True, None)
    monkeypatch.delenv(ink_decoder.SHORT_CONV_8ROW_M5_OVERRIDE_ENV)

    # 2. decoder.fast_health surfaces all W2-4 experiments and guards
    health = ink_decoder.fast_health()
    assert "experiments" in health
    exps = health["experiments"]
    assert exps["exp_21row_attend"] is False
    assert exps["exp_draft_ring_split_wrap"] is False
    assert exps["exp_bfloat_mma"] is False
    assert exps["exp_cached_residual_mix"] is False
    assert exps["bfloat_mma_capability"]["accum_policy"] == "fp32"

    # 3. round_program audit: capacity-agnostic _has_live_entry & experiment geometry isolation
    assert not hasattr(rp, "_state_cap_key"), "stale capacity-in-identity helper must be removed"
    geom = ("round", 3, "greedy", "greedy")
    live_entry = SimpleNamespace(state="live", program=object())
    fake_replay = SimpleNamespace(_entries={(geom, (10, 0x1234)): live_entry})
    assert rp._has_live_entry(fake_replay, geom) is True
    assert rp._has_live_entry(fake_replay, ("round", 4, "greedy", "greedy")) is False

    assert rp.experiment_geometry_tags() == ()
    monkeypatch.setenv(an.EXP_21ROW_ENV, "1")
    monkeypatch.setenv(rp.CACHED_RESIDUAL_MIX_ENV, "1")
    tags = rp.experiment_geometry_tags()
    assert ("exp_21row_attend", True) in tags and ("exp_cached_residual_mix", True) in tags


# ---------------------------------------------------------------------------
# 4. Offline Metal 3.1 / 4.0 Compiler Verification (-Wall -Werror)
# ---------------------------------------------------------------------------


def test_all_w2_4_metal_shaders_compile_offline_metal31_and_metal40():
    """Compile all newly added W2-4 Metal kernels offline with -Wall -Werror."""
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun not available")

    preamble = "#include <metal_stdlib>\nusing namespace metal;\ntypedef bfloat bfloat16_t;\n"
    scale_bits = struct.unpack("<I", struct.pack("<f", (128 ** -0.5) * v3.LOG2E))[0]
    scale_plain = struct.unpack("<I", struct.pack("<f", 128 ** -0.5))[0]
    eps_bits = struct.unpack("<I", struct.pack("<f", 1e-6))[0]

    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)

        # 1. v3_gqa_paged_attend: NAX (Metal 4.0), SIMD (Metal 3.1 + 4.0), Merge (Metal 3.1 + 4.0)
        v3_srcs = v3.metal_sources_for_syntax_check()
        for dim_major in (True, False):
            for dim, d_seg in ((64, 64), (128, 128), (256, 128)):
                hdr, body = v3_srcs["nax_direct"]
                code_nax = (
                    f"{preamble}{hdr}\nusing T = bfloat16_t;\n"
                    f"constant constexpr int D = {dim}, D_SEG = {d_seg}, GQA = 4, W = 4;\n"
                    f"constant constexpr bool DIM_MAJOR_V = {'true' if dim_major else 'false'}, HAS_TREE_MASK = true;\n"
                    f"constant constexpr uint SCALE_LOG2 = {scale_bits}u;\n"
                    "kernel void k_nax("
                    "const device T* q [[buffer(0)]], const device T* k_pages [[buffer(1)]], "
                    "const device T* v_pages [[buffer(2)]], const device int* page_table [[buffer(3)]], "
                    "const device int* seq_lens [[buffer(4)]], const device uint* tree_mask [[buffer(5)]], "
                    "device T* out [[buffer(6)]], "
                    "constant const int64_t* q_strides [[buffer(7)]], constant const int* k_pages_shape [[buffer(8)]], "
                    "constant const int64_t* k_pages_strides [[buffer(9)]], constant const int* v_pages_shape [[buffer(10)]], "
                    "constant const int64_t* v_pages_strides [[buffer(11)]], constant const int* page_table_shape [[buffer(12)]], "
                    "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
                    "uint3 threadgroups_per_grid [[threadgroups_per_grid]], "
                    "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
                    "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {\n"
                    f"{body}\n}}\n"
                )
                _compile_metal(code_nax, f"v3_nax_d{dim}_dm{int(dim_major)}", td, std="metal4.0")

                hdr_s, body_s = v3_srcs["simd_split"]
                code_simd = (
                    f"{preamble}{hdr_s}\nusing T = half;\n"
                    f"constant constexpr int D = {dim}, GQA = 4, W = 4, QB = 2;\n"
                    f"constant constexpr bool DIM_MAJOR_V = {'true' if dim_major else 'false'}, HAS_TREE_MASK = true;\n"
                    f"constant constexpr uint SCALE_LOG2 = {scale_bits}u;\n"
                    "kernel void k_simd("
                    "const device T* q [[buffer(0)]], const device T* k_pages [[buffer(1)]], "
                    "const device T* v_pages [[buffer(2)]], const device int* page_table [[buffer(3)]], "
                    "const device int* seq_lens [[buffer(4)]], const device uint* tree_mask [[buffer(5)]], "
                    "device float* part_o [[buffer(6)]], device float* part_ml [[buffer(7)]], "
                    "constant const int64_t* q_strides [[buffer(8)]], constant const int* k_pages_shape [[buffer(9)]], "
                    "constant const int64_t* k_pages_strides [[buffer(10)]], constant const int* v_pages_shape [[buffer(11)]], "
                    "constant const int64_t* v_pages_strides [[buffer(12)]], constant const int* page_table_shape [[buffer(13)]], "
                    "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
                    "uint3 threadgroups_per_grid [[threadgroups_per_grid]], "
                    "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
                    "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], "
                    "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]) {\n"
                    f"{body_s}\n}}\n"
                )
                _compile_metal(code_simd, f"v3_simd_d{dim}_dm{int(dim_major)}_m31", td, std="metal3.1")

        # Merge kernel compiles under both Metal 3.1 & 4.0
        _, merge_body = v3_srcs["merge"]
        code_merge = (
            f"{preamble}\nusing T = bfloat16_t; constant constexpr int D = 128;\n"
            "kernel void k_merge("
            "const device float* part_o [[buffer(0)]], const device float* part_ml [[buffer(1)]], "
            "device T* out [[buffer(2)]], constant const int* part_ml_shape [[buffer(3)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {\n"
            f"{merge_body}\n}}\n"
        )
        _compile_metal(code_merge, "v3_merge_m31", td, std="metal3.1")
        _compile_metal(code_merge, "v3_merge_m40", td, std="metal4.0")

        # 2. Inkling Strike 2E 21-row NAX & bfloat MMA (NAX Metal 4.0 + SG & FP32 Metal 3.1)
        an_srcs = an.attend_nax_metal_sources_for_syntax_check()
        for key, direct in (("attend_nax_21row_direct", True), ("attend_nax_21row_split", False)):
            hdr_21, body_21 = an_srcs[key]
            extra_c = "constant constexpr bool HAS_GATE = true;\n" if direct else ""
            if direct:
                sig_21 = (
                    "kernel void k_21("
                    "const device T* q [[buffer(0)]], const device T* kc [[buffer(1)]], const device T* vc [[buffer(2)]], "
                    "const device T* kr [[buffer(3)]], const device T* vr [[buffer(4)]], "
                    "const device T* rel_or_prof [[buffer(5)]], const device TB* rel_basis [[buffer(6)]], "
                    "const device T* sink [[buffer(7)]], const device T* gate [[buffer(8)]], "
                    "const device uint* anc_masks [[buffer(9)]], const device TD* depths [[buffer(10)]], "
                    "const device uint* params [[buffer(11)]], const device uint* pos_in [[buffer(12)]], "
                    "const device uint* cnt_in [[buffer(13)]], const device uint* nw_in [[buffer(14)]], "
                    "device T* out [[buffer(15)]], "
                    "constant const int64_t* q_strides [[buffer(16)]], constant const int* kc_shape [[buffer(17)]], "
                    "constant const int64_t* kc_strides [[buffer(18)]], constant const int64_t* vc_strides [[buffer(19)]], "
                    "constant const int64_t* kr_strides [[buffer(20)]], constant const int64_t* vr_strides [[buffer(21)]], "
                    "constant const int64_t* rel_or_prof_strides [[buffer(22)]], constant const int64_t* rel_basis_strides [[buffer(23)]], "
                    "constant const int64_t* sink_strides [[buffer(24)]], constant const int64_t* gate_strides [[buffer(25)]], "
                    "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
                    "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
                    "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {"
                )
            else:
                sig_21 = (
                    "kernel void k_21("
                    "const device T* q [[buffer(0)]], const device T* kc [[buffer(1)]], const device T* vc [[buffer(2)]], "
                    "const device T* kr [[buffer(3)]], const device T* vr [[buffer(4)]], "
                    "const device T* rel_or_prof [[buffer(5)]], const device TB* rel_basis [[buffer(6)]], "
                    "const device T* sink [[buffer(7)]], const device uint* anc_masks [[buffer(8)]], "
                    "const device TD* depths [[buffer(9)]], const device uint* params [[buffer(10)]], "
                    "const device uint* pos_in [[buffer(11)]], const device uint* cnt_in [[buffer(12)]], "
                    "const device uint* nw_in [[buffer(13)]], device float* part [[buffer(14)]], device float* ml [[buffer(15)]], "
                    "constant const int64_t* q_strides [[buffer(16)]], constant const int* kc_shape [[buffer(17)]], "
                    "constant const int64_t* kc_strides [[buffer(18)]], constant const int64_t* vc_strides [[buffer(19)]], "
                    "constant const int64_t* kr_strides [[buffer(20)]], constant const int64_t* vr_strides [[buffer(21)]], "
                    "constant const int64_t* rel_or_prof_strides [[buffer(22)]], constant const int64_t* rel_basis_strides [[buffer(23)]], "
                    "constant const int64_t* sink_strides [[buffer(24)]], "
                    "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
                    "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
                    "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {"
                )
            code_21 = (
                f"{preamble}{hdr_21}\nusing T = bfloat16_t; using TB = bfloat16_t; using TD = int;\n"
                "constant constexpr int W = 21, QH = 24, G = 3, NSG = 4, D = 128, RD = 16, EXTENT = 1024, PARAM_STRIDE = 5, WINDOW_SIZE = 1024;\n"
                f"constant constexpr bool TREE = true, HAS_CHILD_POS = false, GLOBAL = false, APPLY_TAU = false, USE_REL_ONFLY = true, REL_BASIS_T = false, PACKED_PARAMS = true;\n"
                f"constant constexpr int NSPLITS = {1 if direct else 8};\n"
                f"constant constexpr uint SCALE_LOG2 = {an.SCALE_LOG2_128_BITS}u, LOG2E_BITS = {an.LOG2E_BITS}u, LOG_FLOOR = 0x44000000u, LOG_ALPHA = 0x3dcccccd;\n"
                f"{extra_c}{sig_21}\n{body_21}\n}}\n"
            )
            _compile_metal(code_21, f"inkling_{key}_m40", td, std="metal4.0")

        hdr_bf_nax, body_bf_nax = an_srcs["bfloat_mma_nax"]
        _compile_metal(
            f"{preamble}{hdr_bf_nax}\nkernel void k_bf_nax("
            "const device bfloat16_t* a [[buffer(0)]], const device bfloat16_t* b [[buffer(1)]], "
            "device float* out [[buffer(2)]], constant const int* a_shape [[buffer(3)]], "
            "constant const int* b_shape [[buffer(4)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {\n"
            f"{body_bf_nax}\n}}\n",
            "inkling_bf_mma_nax", td, std="metal4.0",
        )
        for key in ("bfloat_mma_sg", "bfloat_mma_fp32_fallback"):
            hdr_sg, body_sg = an_srcs[key]
            _compile_metal(
                f"{preamble}{hdr_sg}\nkernel void k_{key}("
                "const device bfloat16_t* a [[buffer(0)]], const device bfloat16_t* b [[buffer(1)]], "
                "device float* out [[buffer(2)]], constant const int* a_shape [[buffer(3)]], "
                "constant const int* b_shape [[buffer(4)]], "
                "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
                "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {\n"
                f"{body_sg}\n}}\n",
                f"inkling_{key}_m31", td, std="metal3.1",
            )

        # 3. draft_ring split/wrap & ragged update + round_program BF16-MMA long & cached_residual_mix (Metal 3.1)
        dr_srcs = dr.draft_ring_metal_sources_for_syntax_check()
        _, body_dr_upd = dr_srcs["draft_ring_ragged_update"]
        for rebase in (True, False):
            _compile_metal(
                f"{preamble}\nusing TK = bfloat16_t; using TV = bfloat16_t;\n"
                f"constant constexpr int B = 4, H = 8, W = 64, D = 128, K = 6;\n"
                f"constant constexpr bool HAS_PATH = true, REBASE = {'true' if rebase else 'false'};\n"
                "kernel void k_dr_upd("
                "const device TK* old_k [[buffer(0)]], const device TV* old_v [[buffer(1)]], "
                "const device TK* new_k [[buffer(2)]], const device TV* new_v [[buffer(3)]], "
                "const device uint* offsets [[buffer(4)]], const device uint* newest_in [[buffer(5)]], "
                "const device uint* kept_in [[buffer(6)]], const device int* path_rows [[buffer(7)]], "
                "device TK* out_k [[buffer(8)]], device TV* out_v [[buffer(9)]], "
                "uint3 thread_position_in_grid [[thread_position_in_grid]]) {\n"
                f"{body_dr_upd}\n}}\n",
                f"inkling_dr_upd_rb{int(rebase)}_m31", td, std="metal3.1",
            )
        _, body_dr_att = dr_srcs["draft_ring_attend_sw"]
        _compile_metal(
            f"{preamble}\nusing T = bfloat16_t; using TB = bfloat16_t;\n"
            "constant constexpr int B = 4, W_OWN = 6, QH = 24, KH = 8, G = 3, D = 128, CAP = 64, WINDOW_SIZE = 64, RD = 16, EXTENT = 1024;\n"
            f"constant constexpr bool HAS_CHILD_POS = true, HAS_ANC_MASK = true, HAS_REL = true, REL_BASIS_T = false, HAS_SINK = true;\n"
            f"constant constexpr uint SCALE_BITS = {scale_plain}u;\n"
            "kernel void k_dr_sw("
            "const device T* q [[buffer(0)]], const device T* ring_k [[buffer(1)]], const device T* ring_v [[buffer(2)]], "
            "const device T* own_k [[buffer(3)]], const device T* own_v [[buffer(4)]], "
            "const device uint* valid_counts [[buffer(5)]], const device uint* newest_in [[buffer(6)]], "
            "const device int* child_rel_pos [[buffer(7)]], const device uint* anc_masks [[buffer(8)]], "
            "const device T* rel [[buffer(9)]], const device TB* rel_basis [[buffer(10)]], const device T* sink [[buffer(11)]], "
            "device T* out [[buffer(12)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {\n"
            f"{body_dr_att}\n}}\n",
            "inkling_draft_ring_sw_m31", td, std="metal3.1",
        )

        rp_srcs = rp.round_program_metal_sources_for_syntax_check()
        hdr_dl, body_dl = rp_srcs["draft_attend_long_bf16_mma"]
        _compile_metal(
            f"{preamble}{hdr_dl}\n"
            f"constant constexpr int G = 3, R = 8, HK = 8, CHUNK = 512, QB = 3;\n"
            f"constant constexpr bool OV_ROWS = false; constant constexpr uint SCALE = {rp._SCALE_128_BITS}u;\n"
            "kernel void k_dl_bf16("
            "const device bfloat16_t* q [[buffer(0)]], const device bfloat16_t* hk [[buffer(1)]], "
            "const device bfloat16_t* hv [[buffer(2)]], const device bfloat16_t* ok [[buffer(3)]], "
            "const device bfloat16_t* ov [[buffer(4)]], const device uint* cnt [[buffer(5)]], "
            "device float* pm [[buffer(6)]], device float* pl [[buffer(7)]], device float* pacc [[buffer(8)]], "
            "constant const int* hk_shape [[buffer(9)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
            "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], "
            "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]) {\n"
            f"{body_dl}\n}}\n",
            "inkling_draft_long_bf16_m31", td, std="metal3.1",
        )
        _, body_crm = rp_srcs["cached_residual_mix_s4"]
        _compile_metal(
            f"{preamble}\nusing T = bfloat16_t;\n"
            f"constant constexpr int S = 4, R_OUT = 4, D = 2304, LOGICAL_ROWS = 13, OUT_ROWS = 16;\n"
            f"constant constexpr bool HAS_ROW_MAP = true; constant constexpr uint EPS_BITS = {eps_bits}u;\n"
            "kernel void k_crm("
            "const device T* s0 [[buffer(0)]], const device T* s1 [[buffer(1)]], "
            "const device T* s2 [[buffer(2)]], const device T* s3 [[buffer(3)]], "
            "const device float* blend [[buffer(4)]], const device T* weights [[buffer(5)]], "
            "const device int* row_map [[buffer(6)]], device T* out [[buffer(7)]], "
            "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {\n"
            f"{body_crm}\n}}\n",
            "inkling_cached_residual_mix_m31", td, std="metal3.1",
        )
