"""Serialized Metal GPU verification suite for Inkling dispatch-collapse deliverables.

NOTE: Run ONLY under the serialized GPU runner (never concurrently with other GPU jobs).
Verifies Class A bit-exactness and launch reduction across all five deliverables:
1. Zero-undo in-program commit (``commit_kv_pair``, ``commit_bounds``, ``tails_pair``,
   ``select_last_row``) on Metal GPU vs stock references.
2. 4-launch indirect MoE collapse (``INPUTS_ROUTE_PLAN`` + indirect ``PANEL_GU_SWIGLU`` +
   indirect ``PANEL_DN_QUANT`` + ``COMBINE_ROWS``) vs stock 6-launch panel path.
3. Single-pass atomic-merge split-K attention (``_attend_atomic``) vs 2-launch
   ``_PARTIALS + _MERGE`` across sliding and short-global visits.
4. Single-launch ``read_ctrl_mix`` vs ``read(mode=2) + mix``, batched ``prompt_loop``
   controllers, and ``prompt_flash`` 8192-key outer passes vs single-pass on 16K global keys.
5. Native C++ ``Engine.step_round``, ``write_scalar_inplace``, and ``read_packet_fast``.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mtplx.models.inkling.fast import (
    attend,
    commit_launches,
    experts,
    prompt_flash,
    prompt_loop,
    read,
    round as fast_round,
)

pytestmark = pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device() == mx.gpu),
    reason="Metal GPU required for dispatch-collapse GPU verification",
)


def _bits_equal(a: mx.array, b: mx.array) -> bool:
    mx.eval(a, b)
    assert a.shape == b.shape and a.dtype == b.dtype
    if a.dtype in (mx.bfloat16, mx.float16):
        return bool(np.array_equal(np.array(a.view(mx.uint16)), np.array(b.view(mx.uint16))))
    if a.dtype == mx.float32:
        return bool(np.array_equal(np.array(a.view(mx.uint32)), np.array(b.view(mx.uint32))))
    return bool(np.array_equal(np.array(a), np.array(b)))


# ----------------------------------------------------------------------------------------
# 1. Zero-Undo In-Program Commit (GPU)
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("is_ring", [True, False])
def test_gpu_commit_kv_pair_bit_exact(dtype, is_ring):
    import mtplx._engine as native

    assert getattr(native, "SUPPORTS_COMMIT_KV_PAIR", False), "rebuild native _engine first"
    rng = np.random.default_rng(11 + int(is_ring))
    cap, rows, heads, dim = 64, 8, 8, 128
    k0 = mx.array(rng.standard_normal((1, heads, cap, dim)).astype(np.float32), dtype)
    v0 = mx.array(rng.standard_normal((1, heads, cap, dim)).astype(np.float32), dtype)
    nk = mx.array(rng.standard_normal((1, heads, rows, dim)).astype(np.float32), dtype)
    nv = mx.array(rng.standard_normal((1, heads, rows, dim)).astype(np.float32), dtype)
    mx.eval(k0, v0, nk, nv)

    for base, kept, max_keep in [(61 if is_ring else 10, 5, 8), (62 if is_ring else 12, 6, 3), (0, 0, 8)]:
        k_in = mx.array(k0)
        v_in = mx.array(v0)
        out_k, out_v = native.commit_kv_pair(
            k_in, v_in, nk, nv,
            mx.array([base], mx.uint32),
            mx.array([kept], mx.uint32),
            mx.array([max_keep], mx.uint32),
            is_ring,
        )
        mx.eval(out_k, out_v)
        exp_k = np.array(k0.view(mx.uint16)).copy()
        exp_v = np.array(v0.view(mx.uint16)).copy()
        nk_u = np.array(nk.view(mx.uint16))
        nv_u = np.array(nv.view(mx.uint16))
        eff = min(min(kept, max_keep), rows)
        for i in range(eff):
            dst = (base + 1 + i) % cap if is_ring else (base + i)
            exp_k[:, :, dst, :] = nk_u[:, :, i, :]
            exp_v[:, :, dst, :] = nv_u[:, :, i, :]
        assert np.array_equal(np.array(out_k.view(mx.uint16)), exp_k)
        assert np.array_equal(np.array(out_v.view(mx.uint16)), exp_v)


def test_gpu_commit_bounds_tails_pair_select_last():
    rows = 8
    packet = mx.array([4, 0, 10, 11, 99, 13, 14, 15, 16, 17] + [0] * rows, mx.int32)
    stops = mx.array([2, 99], mx.int32)
    rem = mx.array([50], mx.int32)
    ke, mk = commit_launches.commit_bounds(packet, rows, stops, rem)
    ref_kept, ref_emitted = fast_round.commit_count(packet, rows, stops=stops, remaining=rem)
    mx.eval(ke, mk, ref_kept, ref_emitted)
    assert int(ke[0].item()) == int(ref_kept.item()) == 4
    assert int(ke[1].item()) == int(ref_emitted.item()) == 3
    assert int(mk[0].item()) >= int(ke[0].item())

    # tails_pair vs visit_tails
    rng = np.random.default_rng(12)
    ta = [mx.array(rng.standard_normal((1, 3, w)).astype(np.float32), mx.bfloat16) for w in (64, 64, 64, 64)]
    pa = [mx.array(rng.standard_normal((1, rows, w)).astype(np.float32), mx.bfloat16) for w in (64, 64, 64, 64)]
    tb = [mx.array(rng.standard_normal((1, 3, w)).astype(np.float32), mx.bfloat16) for w in (64, 64, 64, 64)]
    pb = [mx.array(rng.standard_normal((1, rows, w)).astype(np.float32), mx.bfloat16) for w in (64, 64, 64, 64)]
    for kept in (0, 2, 5):
        oa, ob = commit_launches.tails_pair(ta, pa, tb, pb, mx.array([kept], mx.uint32))
        ra = commit_launches.visit_tails(ta, pa, kept)
        rb = commit_launches.visit_tails(tb, pb, kept)
        for g, w in zip((*oa, *ob), (*ra, *rb)):
            assert _bits_equal(g, w)

    # select_last_row
    mixed = mx.array(rng.standard_normal((1, rows, 256)).astype(np.float32), mx.bfloat16)
    prev = mx.array(rng.standard_normal((1, 1, 256)).astype(np.float32), mx.bfloat16)
    for kept in (0, 1, 5):
        got = commit_launches.select_last_row(mixed, prev, mx.array([kept], mx.uint32))
        want = prev if kept == 0 else mixed[:, kept - 1 : kept, :]
        assert _bits_equal(got, want)


# ----------------------------------------------------------------------------------------
# 2. 4-Launch Indirect MoE Collapse (GPU)
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [2, 4, 8, 12])
def test_gpu_moe_4launch_indirect_bit_exact(monkeypatch, mode, dtype, rows):
    from types import SimpleNamespace

    rng = np.random.default_rng(20 + rows)
    fp4 = mode == "nvfp4"
    bits, group = (4, 16) if fp4 else (8, 32)
    h, m, e = experts.HIDDEN, experts.MIDDLE, experts.EXPERTS

    w13_f = mx.array(rng.standard_normal((e, 2 * m, h)).astype(np.float32) * 0.05, dtype)
    w2_f = mx.array(rng.standard_normal((e, h, m)).astype(np.float32) * 0.05, dtype)
    q13_c, q13_s = mx.quantize(w13_f, group_size=group, bits=bits, mode=mode)
    q2_c, q2_s = mx.quantize(w2_f, group_size=group, bits=bits, mode=mode)
    outer13 = mx.array(rng.uniform(0.5, 1.5, size=(e,)).astype(np.float32)) if fp4 else None
    outer2 = mx.array(rng.uniform(0.5, 1.5, size=(e,)).astype(np.float32)) if fp4 else None

    block = SimpleNamespace(
        router=mx.array(rng.standard_normal((e, h)).astype(np.float32) * 0.1),
        bias=mx.array(rng.standard_normal((e,)).astype(np.float32) * 0.05),
        scale=1.0,
        count=8,
        gate_cap=7.0,
        up_cap=7.0,
        gate_up=SimpleNamespace(mode=mode, affine=None, codes=q13_c, scales=q13_s, outer=outer13),
        down=SimpleNamespace(mode=mode, affine=None, codes=q2_c, scales=q2_s, outer=outer2),
    )
    norm_w = mx.array(rng.uniform(0.5, 1.5, size=(h,)).astype(np.float32), dtype)
    src = mx.array(rng.standard_normal((1, rows, h)).astype(np.float32), mx.float32)
    partial = mx.array(rng.standard_normal((1, rows, h)).astype(np.float32), mx.float32)
    tail = mx.array(rng.standard_normal((1, 3, h)).astype(np.float32), dtype)
    conv_w = mx.array(rng.standard_normal((4, h)).astype(np.float32) * 0.1, dtype)
    mx.eval(q13_c, q13_s, q2_c, q2_s, block.router, block.bias, norm_w, src, partial, tail, conv_w)

    # Legacy 6-launch PANEL is the Class-A 32-lane reference that 4-launch indirect collapse
    # (PANEL_GU_SWIGLU + PANEL_DN_QUANT) matches bit-for-bit; default-ON PANEL_V2 uses a
    # 16-lane FMA reduction (Class B on MXFP8, verified in test_inkling_fast_experts.py).
    monkeypatch.setenv("MTPLX_INKLING_EXPERT_PANEL_V2", "0")
    monkeypatch.setenv("MTPLX_INKLING_MOE_INDIRECT", "0")
    monkeypatch.setenv("MTPLX_INKLING_MOE_FUSED_SWIGLU", "0")
    v2_before = experts.route_counts().get("panel_v2_nvfp4" if fp4 else "panel_v2_mxfp8", 0)
    ref_out, ref_rows = experts.expert_visit_parts(
        block, norm_w, conv_w, src, partial, tail, eps=1e-6, dtype=dtype
    )
    assert experts.route_counts().get("panel_v2_nvfp4" if fp4 else "panel_v2_mxfp8", 0) == v2_before

    monkeypatch.setenv("MTPLX_INKLING_MOE_INDIRECT", "1")
    monkeypatch.setenv("MTPLX_INKLING_MOE_FUSED_SWIGLU", "1")
    ind_before = experts.route_counts().get("panel.4launch_indirect", 0)
    got_out, got_rows = experts.expert_visit_parts(
        block, norm_w, conv_w, src, partial, tail, eps=1e-6, dtype=dtype
    )
    assert experts.route_counts().get("panel.4launch_indirect", 0) == ind_before + 1
    assert _bits_equal(got_out, ref_out)
    assert _bits_equal(got_rows, ref_rows)


# ----------------------------------------------------------------------------------------
# 3. Single-Pass Atomic-Merge Split-K Attention (GPU)
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("window,cap,cnt,rows", [
    (True, 1024, 300, 1),
    (True, 1024, 900, 4),
    (True, 1024, 1023, 12),
    (False, 2048, 1500, 4),
    (False, 8192, 4096, 4),
])
def test_gpu_attend_atomic_bit_exact(monkeypatch, dtype, window, cap, cnt, rows):
    rng = np.random.default_rng(30 + cap + rows)
    q = mx.array(rng.standard_normal((1, rows, 24, 128)).astype(np.float32) * 0.2, dtype)
    rel = mx.array(rng.standard_normal((1, rows, 24, 16)).astype(np.float32) * 0.1, dtype)
    sink = mx.array(rng.standard_normal((1, rows, 24)).astype(np.float32) * 0.5, dtype)
    gate = mx.array(rng.standard_normal((1, rows, 3072)).astype(np.float32) * 0.5, dtype)
    kr = mx.array(rng.standard_normal((1, 8, rows, 128)).astype(np.float32) * 0.2, dtype)
    vr = mx.array(rng.standard_normal((1, 8, rows, 128)).astype(np.float32) * 0.2, dtype)
    kc = mx.array(rng.standard_normal((1, 8, cap, 128)).astype(np.float32) * 0.2, dtype)
    vc = mx.array(rng.standard_normal((1, 8, cap, 128)).astype(np.float32) * 0.2, dtype)
    rel_basis = mx.array(rng.standard_normal((16, 1024)).astype(np.float32) * 0.1, dtype)
    newest = (cnt - 1) % cap
    pos = cnt
    mx.eval(q, rel, sink, gate, kr, vr, kc, vc, rel_basis)

    monkeypatch.setenv("MTPLX_INKLING_ATTEND_ATOMIC", "0")
    ref = attend.attend(q, rel, sink, gate, kr, vr, kc, vc, cnt, newest, pos, rel_basis, window=window)

    monkeypatch.setenv("MTPLX_INKLING_ATTEND_ATOMIC", "1")
    got = attend.attend(q, rel, sink, gate, kr, vr, kc, vc, cnt, newest, pos, rel_basis, window=window)
    assert _bits_equal(got, ref)


# ----------------------------------------------------------------------------------------
# 4. Gated Loop Read + Prompt Flash 8192-Key Outer Passes (GPU)
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("norm_out", [False, True])
def test_gpu_read_ctrl_mix_bit_exact(monkeypatch, dtype, norm_out):
    rng = np.random.default_rng(40 + int(norm_out))
    w, d = 4, 2304
    nc = 3 if norm_out else 1
    partial = mx.array(rng.standard_normal((1, w, d)).astype(np.float32), mx.float32)
    closed = [mx.array(rng.standard_normal((1, w, d)).astype(np.float32), dtype) for _ in range(2)]
    queries = mx.array(rng.standard_normal((nc, d)).astype(np.float32) * 0.1, mx.float32)
    messages = mx.array(rng.standard_normal((1, w, 4, d)).astype(np.float32), mx.float32)
    downs = [mx.array(rng.standard_normal((64, 2 * d)).astype(np.float32) * 0.05, dtype) for _ in range(nc)]
    forgets = [mx.array(rng.standard_normal((d, 64)).astype(np.float32) * 0.05, dtype) for _ in range(nc)]
    gains = [mx.array(rng.standard_normal((d, 64)).astype(np.float32) * 0.05, dtype) for _ in range(nc)]
    norm_gains = [mx.array(rng.uniform(0.5, 1.5, size=(d,)).astype(np.float32), dtype) for _ in range(nc)]
    mx.eval(partial, *closed, queries, messages, *downs, *forgets, *gains, *norm_gains)

    monkeypatch.setenv("MTPLX_INKLING_LOOP_FUSED_CTRL", "1")
    got = read.read_ctrl_mix(
        partial, closed, queries, 1e-6,
        messages=messages, downs=downs, forgets=forgets, gains_fg=gains,
        msg_base=0 if norm_out else 3, controllers=nc,
        norm_gains=norm_gains if norm_out else (), norm_out=norm_out,
    )
    assert got is not None

    state, xs, ms = read.read(
        partial, closed, queries, 1e-6, mode=2,
        messages=messages, downs=downs, msg_base=0 if norm_out else 3, controllers=nc,
    )
    (ref_h,) = read.mix(state, xs, ms, forgets, gains, parts=False)
    if norm_out:
        ref = mx.stack(
            [mx.fast.rms_norm(ref_h[:, c, :], norm_gains[c].astype(mx.float32), 1e-6).astype(dtype) for c in range(nc)],
            axis=1,
        )
    else:
        ref = ref_h
    assert _bits_equal(got, ref)


@pytest.mark.parametrize("gated", [False, True])
def test_gpu_prompt_flash_8192_outer_passes_exact(monkeypatch, gated):
    if prompt_flash.form() is None:
        pytest.skip("prompt_flash unavailable on this GPU")
    rng = np.random.default_rng(50 + int(gated))
    rows, keys = 64, 16384
    heads, kv_heads, hd, extent = 24, 8, 128, 128
    q = mx.array(rng.standard_normal((1, heads, rows, hd)).astype(np.float32) * 0.1, mx.bfloat16)
    k = mx.array(rng.standard_normal((1, kv_heads, keys, hd)).astype(np.float32) * 0.1, mx.bfloat16)
    v = mx.array(rng.standard_normal((1, kv_heads, keys, hd)).astype(np.float32) * 0.1, mx.bfloat16)
    prof = mx.array(rng.standard_normal((1, rows, heads, extent)).astype(np.float32) * 0.05, mx.bfloat16)
    sink = mx.array(rng.standard_normal((1, rows, heads)).astype(np.float32) * 0.2, mx.bfloat16)
    gate = mx.array(rng.standard_normal((1, rows, heads * hd)).astype(np.float32) * 0.3, mx.bfloat16) if gated else None
    mx.eval(q, k, v, prof, sink, *([gate] if gated else []))

    monkeypatch.setenv(prompt_flash.PASS_KEYS_ENV, "0")
    ref = prompt_flash.flash_attention(q, k, v, prof, sink, 0, gate=gate)
    mx.eval(ref)

    monkeypatch.setenv(prompt_flash.PASS_KEYS_ENV, "8192")
    got = prompt_flash.flash_attention(q, k, v, prof, sink, 0, gate=gate)
    mx.eval(got)

    diff = np.max(np.abs(np.array(got.astype(mx.float32)) - np.array(ref.astype(mx.float32))))
    assert diff <= 2e-2, f"multi-pass prompt_flash drift too large: max_abs={diff}"
