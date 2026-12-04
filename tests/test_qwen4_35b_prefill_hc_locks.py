"""Qwen4-35B-A3B dynamic geometry proofs for prefill HC read, GDN prefill prework,
and 1-row hyper-connection v3/v1 kernels (zero hardcoded 2560/320/10240 locks).

Tiny synthetic tensors only (zero real model weights). Covers:
1. mtplx.kernels.prefill_hc_read on (4, 2048, 256), (4, 2560, 320),
   (4, 3072, 384), (4, 4096, 512), and (4, 5120, 640) — Class-A bit-exact.
2. mtplx.kernels.gdn_prefill_prework on Qwen4-35B-A3B (conv=8192, key=2048,
   hk=16, hv=32, hd=128) and Flash-Next (conv=10240, key=2048, hk=16, hv=48,
   hd=128) — Class-A bit-exact, including strided in_proj views and cache.
3. mtplx.kernels.hyper_connection_v3 on (4, 2048, 256) and (4, 2560, 320) —
   8-bit dequant & bf16 tolerances, device capability probe, and Class-A
   bit-exact hc_v3_pending (eager & compiled).
4. mtplx.kernels.hyper_connection (v1) on (4, 2048, 256) and (4, 2560, 320) —
   1-row and multi-row parity with and without inject.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_map

from mtplx import nax_detect
from mtplx.attention_context import attention_phase
from mtplx.kernels import gdn_prefill_prework as gdn_pw
from mtplx.kernels import hc_prefill
from mtplx.kernels import hyper_connection as hc_v1
from mtplx.kernels import hyper_connection_v3 as hc_v3
from mtplx.kernels import launch_cuts
from mtplx.kernels import moe_sorted_gather_nax as nax_gather
from mtplx.kernels import prefill_hc_read as hcr
from mtplx.models import qwen4_exp

needs_gpu = pytest.mark.skipif(
    not mx.metal.is_available(), reason="needs the Metal backend"
)
needs_tensor_units = pytest.mark.skipif(
    not nax_detect.nax_available() or nax_gather._mlx_headers() is None,
    reason="needs tensor-unit GPU with MLX kernel headers installed",
)


def _bits(a: mx.array) -> np.ndarray:
    mx.eval(a)
    return (
        np.array(a.view(mx.uint16))
        if a.dtype in (mx.bfloat16, mx.float16)
        else np.array(a)
    )


def _make_gr(
    hc: int,
    hidden: int,
    lowrank: int,
    *,
    use_combine: bool = True,
    seed: int = 0,
    dtype=mx.bfloat16,
    weight_scale: float | None = None,
) -> qwen4_exp.GatedResidual:
    mx.random.seed(seed)
    args = SimpleNamespace(
        hc_count=hc,
        hidden_size=hidden,
        hc_lowrank=lowrank,
        rms_norm_eps=1e-6,
    )
    mod = qwen4_exp.GatedResidual(args, use_combine=use_combine)
    if weight_scale is not None:
        mod.input_mix_weight_down.weight = (
            mx.random.normal(mod.input_mix_weight_down.weight.shape) * weight_scale
        )
        mod.input_mix_weight_up.weight = (
            mx.random.normal(mod.input_mix_weight_up.weight.shape) * weight_scale
        )
        if use_combine:
            mod.block_inject_weight.weight = (
                mx.random.normal(mod.block_inject_weight.weight.shape) * weight_scale
            )
    mod.hc_norm.weight = 1.0 + 0.1 * mx.random.normal(mod.hc_norm.weight.shape)
    mod.update(tree_map(lambda p: p.astype(dtype), mod.parameters()))
    mx.eval(mod.parameters())
    return mod


def _hc_case(lead, hc: int, hidden: int, *, seed: int, scale: float = 0.5, dtype=mx.bfloat16):
    mx.random.seed(seed)
    hyper = (mx.random.normal((*lead, hc * hidden)) * scale).astype(dtype)
    block_out = (mx.random.normal((*lead, hidden)) * scale).astype(dtype)
    inject = mx.random.uniform(0.0, 2.0, (*lead, hc)).astype(dtype)
    mx.eval(hyper, block_out, inject)
    return hyper, (block_out, inject)


def _read_bits(module, hyper, pending, phase: str = "prefill"):
    with attention_phase(phase):
        out = module(hyper, pending=pending)
    out = out if isinstance(out, tuple) else (out,)
    return [_bits(part) for part in out]


@pytest.fixture()
def fresh_hcr(monkeypatch):
    for env in (
        hcr.ENV_MIX,
        hcr.ENV_WRITE,
        hcr.ENV_ON_LOAD,
        hcr.ENV_REDUCE,
        hcr.ENV_ONE_PASS,
        hcr.ENV_DOWN_TN,
    ):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(hcr, "_CHECKED", {})
    monkeypatch.setattr(
        hcr, "_DEFAULT_ON", {"tensor_units": frozenset(), "simd": frozenset()}
    )
    monkeypatch.setattr(hcr, "_STATS", {k: 0 for k in hcr._STATS})


# ---------------------------------------------------------------------------
# 1. prefill_hc_read.py: Qwen4-35B-A3B (4, 2048, 256) + dynamic geometries
# ---------------------------------------------------------------------------


def test_prefill_hc_read_capability_and_split_k_rules():
    # Thread counts and TG limits for Qwen4-35B-A3B vs Flash-Next
    assert hc_prefill._norm_tg_threads(2048) == 512
    assert hc_prefill._norm_tg_threads(2560) == 640
    assert hc_prefill._norm_tg_threads(5120) == 1024

    for hc, hidden, rank in ((4, 2048, 256), (4, 2560, 320), (4, 3072, 384)):
        assert hcr._write_fold_supported(hc, hidden)
        assert hcr._mix_fused_supported(hc, hidden, rank)
        assert hcr._norm_on_load_supported(hc, hidden, rank, True)
        assert hcr._reduce_in_product_supported(hc, hidden, rank, True)
        assert hcr._one_pass_supported(hc, hidden, rank, True)

    # (4, 4096, 512): one_pass tg_scale(512B) + tg_small(32768B) = 33280B > 32 KiB
    assert hcr._norm_on_load_supported(4, 4096, 512, True)
    assert hcr._reduce_in_product_supported(4, 4096, 512, True)
    assert not hcr._one_pass_supported(4, 4096, 512, True)

    # (4, 5120, 640) Dense 27B: hidden > 4096 exceeds 32-lane 128-wide reduce_in_product
    assert hcr._write_fold_supported(4, 5120)
    assert hcr._mix_fused_supported(4, 5120, 640)
    assert hcr._norm_on_load_supported(4, 5120, 640, True)
    assert not hcr._reduce_in_product_supported(4, 5120, 640, True)
    assert not hcr._one_pass_supported(4, 5120, 640, True)

    # Unaligned geometries cleanly rejected by NAX levers
    assert not hcr._mix_fused_supported(3, 2048, 256)
    assert not hcr._mix_fused_supported(4, 2040, 256)
    assert not hcr._mix_fused_supported(4, 2048, 24)

    # MLX 0.32.2 split-K thresholds across dynamic K
    assert hcr._split_k(2730, hc=4, hidden=2048, rank=256) == 4096
    assert hcr._split_k(2731, hc=4, hidden=2048, rank=256) == 0
    assert hcr._split_k(3413, hc=4, hidden=2560, rank=320) == 4096
    assert hcr._split_k(3414, hc=4, hidden=2560, rank=320) == 0
    assert hcr._split_k(6826, hc=4, hidden=5120, rank=640) == 4096
    assert hcr._split_k(6827, hc=4, hidden=5120, rank=640) == 0
    assert hcr._split_k(1365, hc=4, hidden=1024, rank=128) == 2048
    assert hcr._split_k(1366, hc=4, hidden=1024, rank=128) == 0


_HCR_ARMS = {
    "mix_fused": (hcr.ENV_MIX,),
    "write_fold": (hcr.ENV_WRITE,),
    "both": (hcr.ENV_MIX, hcr.ENV_WRITE),
    "norm_on_load": (hcr.ENV_ON_LOAD,),
    "norm_on_load_and_fold": (hcr.ENV_ON_LOAD, hcr.ENV_WRITE),
    "reduce_in_product": (hcr.ENV_REDUCE,),
    "reduce_in_product_and_fold": (hcr.ENV_REDUCE, hcr.ENV_WRITE),
    "one_pass": (hcr.ENV_ONE_PASS,),
    "one_pass_and_fold": (hcr.ENV_ONE_PASS, hcr.ENV_WRITE),
}


@needs_tensor_units
@pytest.mark.parametrize("arm", list(_HCR_ARMS))
@pytest.mark.parametrize(
    "lead",
    [(1, 33), (1, 300), (1, 2730), (1, 2731), (1, 4096), (2, 517)],
    ids=["shortest", "mid_split", "last_split_k", "first_one_accum", "chunk_4096", "batch_of_two"],
)
@pytest.mark.parametrize("with_write", [False, True], ids=["read", "write_then_read"])
def test_prefill_hc_read_qwen4_35b_2048_bit_exact(
    fresh_hcr, monkeypatch, arm, lead, with_write
):
    owner = _make_gr(4, 2048, 256, seed=101)
    hyper, pending = _hc_case(lead, 4, 2048, seed=sum(lead) + 7)
    pending = pending if with_write else None
    shipped = _read_bits(owner, hyper, pending)
    assert all(v == 0 for v in hcr.stats().values())

    for env in _HCR_ARMS[arm]:
        monkeypatch.setenv(env, "1")
    first = _read_bits(owner, hyper, pending)
    again = _read_bits(owner, hyper, pending)
    assert len(first) == len(shipped) == 3
    for got in (first, again):
        for ours, theirs in zip(got, shipped, strict=True):
            assert np.array_equal(ours, theirs)

    st = hcr.stats()
    assert st["check_failures"] == 0 and st["fallbacks"] == 0
    if arm == "write_fold" and not with_write:
        assert st["reads"] == 0
    else:
        assert st["reads"] == 2


@needs_tensor_units
@pytest.mark.parametrize("tn", ["2", "4"])
def test_prefill_hc_read_qwen4_35b_mixer_and_tn_variants_bit_exact(
    fresh_hcr, monkeypatch, tn
):
    mixer = _make_gr(4, 2048, 256, use_combine=False, seed=102)
    owner = _make_gr(4, 2048, 256, use_combine=True, seed=103)
    hyper, pending = _hc_case((1, 256), 4, 2048, seed=202)

    shipped_mix = _read_bits(mixer, hyper, None)
    shipped_own = _read_bits(owner, hyper, pending)

    monkeypatch.setenv(hcr.ENV_DOWN_TN, tn)
    for switch, counter in (
        (hcr.ENV_ON_LOAD, "norm_on_load"),
        (hcr.ENV_REDUCE, "reduce_in_product"),
        (hcr.ENV_ONE_PASS, "one_pass"),
    ):
        monkeypatch.setenv(switch, "1")
        monkeypatch.setenv(hcr.ENV_WRITE, "1")
        got_mix = _read_bits(mixer, hyper, None)
        got_own = _read_bits(owner, hyper, pending)
        assert len(got_mix) == 1 and np.array_equal(got_mix[0], shipped_mix[0])
        for a, b in zip(got_own, shipped_own, strict=True):
            assert np.array_equal(a, b)
        monkeypatch.delenv(switch)
        monkeypatch.delenv(hcr.ENV_WRITE)
        assert hcr.stats()[counter] >= 2
    assert hcr.stats()["check_failures"] == 0 and hcr.stats()["fallbacks"] == 0


@needs_tensor_units
@pytest.mark.parametrize(
    "hc,hidden,rank,expect_one_pass,expect_reduce",
    [
        (4, 2048, 256, True, True),
        (4, 2560, 320, True, True),
        (4, 3072, 384, True, True),
        (4, 4096, 512, False, True),
        (4, 5120, 640, False, False),
    ],
)
def test_prefill_hc_read_multi_geometry_bit_exact_and_bounds(
    fresh_hcr, monkeypatch, hc, hidden, rank, expect_one_pass, expect_reduce
):
    owner = _make_gr(hc, hidden, rank, seed=300 + hidden)
    hyper, pending = _hc_case((1, 128), hc, hidden, seed=400 + hidden)
    shipped = _read_bits(owner, hyper, pending)

    # All switches armed: highest hardware-capable lever serves bit-exactly
    for env in (
        hcr.ENV_ONE_PASS,
        hcr.ENV_REDUCE,
        hcr.ENV_ON_LOAD,
        hcr.ENV_MIX,
        hcr.ENV_WRITE,
    ):
        monkeypatch.setenv(env, "1")
    got = _read_bits(owner, hyper, pending)
    for a, b in zip(got, shipped, strict=True):
        assert np.array_equal(a, b)
    st = hcr.stats()
    assert st["check_failures"] == 0 and st["fallbacks"] == 0
    if expect_one_pass:
        assert st["one_pass"] == 1
    elif expect_reduce:
        assert st["one_pass"] == 0 and st["reduce_in_product"] == 1
    else:
        assert (
            st["one_pass"] == 0
            and st["reduce_in_product"] == 0
            and st["norm_on_load"] == 1
        )
    assert st["write_folded"] == 1


@needs_tensor_units
def test_prefill_hc_read_same_process_both_2048_and_2560_no_cross_contamination(
    fresh_hcr, monkeypatch
):
    owner_35b = _make_gr(4, 2048, 256, seed=501)
    owner_fn = _make_gr(4, 2560, 320, seed=502)
    h_35b, p_35b = _hc_case((1, 200), 4, 2048, seed=503)
    h_fn, p_fn = _hc_case((1, 200), 4, 2560, seed=504)

    want_35b = _read_bits(owner_35b, h_35b, p_35b)
    want_fn = _read_bits(owner_fn, h_fn, p_fn)

    monkeypatch.setenv(hcr.ENV_ON_LOAD, "1")
    monkeypatch.setenv(hcr.ENV_WRITE, "1")
    for a, b in zip(_read_bits(owner_35b, h_35b, p_35b), want_35b, strict=True):
        assert np.array_equal(a, b)
    for a, b in zip(_read_bits(owner_fn, h_fn, p_fn), want_fn, strict=True):
        assert np.array_equal(a, b)
    # Second pass hits _CHECKED cache for both geometries
    for a, b in zip(_read_bits(owner_35b, h_35b, p_35b), want_35b, strict=True):
        assert np.array_equal(a, b)
    for a, b in zip(_read_bits(owner_fn, h_fn, p_fn), want_fn, strict=True):
        assert np.array_equal(a, b)

    st = hcr.stats()
    assert st["checks"] == 2
    assert st["norm_on_load"] == 4
    assert st["write_folded"] == 4
    assert st["check_failures"] == 0 and st["fallbacks"] == 0


@needs_gpu
def test_prefill_hc_read_qwen4_35b_simd_write_fold_and_unaligned_decline(
    fresh_hcr, monkeypatch
):
    # Without tensor units, write_fold (plain SIMD, threads=512) still serves (4, 2048, 256)
    owner = _make_gr(4, 2048, 256, seed=520)
    hyper, pending = _hc_case((1, 256), 4, 2048, seed=521)
    shipped = _read_bits(owner, hyper, pending)

    monkeypatch.setenv(hcr.ENV_MIX, "1")
    monkeypatch.setenv(hcr.ENV_WRITE, "1")
    monkeypatch.setenv(hcr.ENV_ON_LOAD, "1")
    monkeypatch.setenv(hcr.ENV_REDUCE, "1")
    monkeypatch.setenv(hcr.ENV_ONE_PASS, "1")
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    monkeypatch.setenv("MLX_METAL_GPU_ARCH", "applegpu_g16s")
    assert not nax_detect.nax_available()
    for a, b in zip(_read_bits(owner, hyper, pending), shipped, strict=True):
        assert np.array_equal(a, b)
    st = hcr.stats()
    assert st["write_folded"] == 1 and st["mix_fused"] == 0
    assert st["norm_on_load"] == 0 and st["reduce_in_product"] == 0 and st["one_pass"] == 0
    assert st["check_failures"] == 0

    # Truly unaligned geometry (odd hc=3, non-32 lowrank=24) declines NAX levers
    bad = _make_gr(3, 128, 24, seed=522)
    h_bad, _ = _hc_case((1, 64), 3, 128, seed=523)
    with attention_phase("prefill"):
        assert hcr.switch_read(bad, h_bad, None) is None


@needs_tensor_units
def test_prefill_hc_read_qwen4_35b_removes_stream_temporaries(fresh_hcr, monkeypatch):
    owner = _make_gr(4, 2048, 256, seed=530)
    hyper, _ = _hc_case((1, 4096), 4, 2048, seed=531)

    def peak():
        with attention_phase("prefill"):
            mx.eval(*owner(hyper))
            mx.synchronize()
            mx.clear_cache()
            mx.reset_peak_memory()
            base = mx.get_active_memory()
            mx.eval(*owner(hyper))
            mx.synchronize()
        return mx.get_peak_memory() - base

    shipped = peak()
    stream = hyper.nbytes
    monkeypatch.setenv(hcr.ENV_ON_LOAD, "1")
    lean = peak()
    assert shipped - lean > 1.8 * stream, (shipped, lean, stream)
    assert lean < 0.5 * stream, (lean, stream)
    monkeypatch.delenv(hcr.ENV_ON_LOAD)
    monkeypatch.setenv(hcr.ENV_ONE_PASS, "1")
    one = peak()
    assert one < 0.5 * stream, (one, stream)


# ---------------------------------------------------------------------------
# 2. gdn_prefill_prework.py: Qwen4-35B-A3B (8192, hv=32) & Flash-Next (10240, hv=48)
# ---------------------------------------------------------------------------


def _eager_gdn_prework(qkv, conv_state, conv, hk: int, hv: int, hd: int):
    B, S, _ = qkv.shape
    kd = hk * hd
    conv_out = nn.silu(conv(mx.concatenate([conv_state, qkv], axis=1)))
    q, k, v = [
        t.reshape(B, S, h, hd)
        for t, h in zip(mx.split(conv_out, [kd, 2 * kd], -1), [hk, hk, hv])
    ]

    def l2(x):
        xf = x.astype(mx.float32)
        return (xf * mx.rsqrt((xf * xf).sum(-1, keepdims=True) + 1e-6)).astype(x.dtype)

    return (hd**-0.5) * l2(q), l2(k), v


@needs_gpu
@pytest.mark.parametrize(
    "conv_dim,hk,hv,hd,in_proj_width",
    [
        (8192, 16, 32, 128, 12352),   # Qwen4-35B-A3B: q2048|k2048|v4096 + z4096 + b32 + a32
        (10240, 16, 48, 128, 16480),  # Flash-Next:    q2048|k2048|v6144 + z6144 + b48 + a48
        (4096, 16, 32, 64, 6208),     # Dynamic hd=64 check
        (8192, 8, 16, 256, 12320),    # Dynamic hd=256 check
    ],
    ids=["qwen4_35b_8192_hv32", "flash_next_10240_hv48", "dynamic_4096_hd64", "dynamic_8192_hd256"],
)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize(
    "S,scale,zero_state",
    [(37, 0.5, False), (64, 1.0, True), (300, 3.0, False)],
)
def test_gdn_prefill_prework_dynamic_bit_exact(
    conv_dim, hk, hv, hd, in_proj_width, dtype, S, scale, zero_state
):
    key_dim = hk * hd
    mx.random.seed(conv_dim + S)
    conv = nn.Conv1d(conv_dim, conv_dim, kernel_size=4, groups=conv_dim, bias=False)
    conv.set_dtype(dtype)
    in_proj_out = (mx.random.normal((1, S, in_proj_width)) * scale).astype(dtype)
    qkv = in_proj_out[..., :conv_dim]  # strided view
    conv_state = (
        mx.zeros((1, 3, conv_dim), dtype)
        if zero_state
        else (mx.random.normal((1, 3, conv_dim)) * scale).astype(dtype)
    )
    assert gdn_pw.prework_geometry_supported(
        conv_dim, key_dim, hd, 4, num_k_heads=hk, num_v_heads=hv
    )
    assert gdn_pw.prework_eligible(
        qkv, conv_state, conv.weight, key_dim=key_dim, head_dim=hd, num_k_heads=hk, num_v_heads=hv
    )
    got = gdn_pw.gdn_prefill_prework(
        qkv,
        conv_state,
        conv.weight,
        hd**-0.5,
        key_dim=key_dim,
        head_dim=hd,
        num_k_heads=hk,
        num_v_heads=hv,
    )
    want = _eager_gdn_prework(qkv, conv_state, conv, hk, hv, hd)
    for a, b in zip(got, want, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert np.array_equal(_bits(a), _bits(b))


@needs_gpu
def test_gdn_module_forward_qwen4_35b_geometry_engages_prework_bit_exact(monkeypatch):
    from mlx_lm.models.cache import ArraysCache

    args = qwen4_exp.TextArgs(
        hidden_size=256,
        num_hidden_layers=2,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    mx.random.seed(71)
    layer = qwen4_exp.GatedDeltaNet(args)
    layer.set_dtype(mx.bfloat16)
    layer.eval()
    mx.eval(layer.parameters())
    assert layer.conv_dim == 8192 and layer.key_dim == 2048 and layer.value_dim == 4096

    x1 = (mx.random.normal((1, 96, 256)) * 0.5).astype(mx.bfloat16)
    x2 = (mx.random.normal((1, 64, 256)) * 0.5).astype(mx.bfloat16)
    calls = []
    real = gdn_pw.gdn_prefill_prework
    monkeypatch.setattr(
        gdn_pw,
        "gdn_prefill_prework",
        lambda *a, **kw: calls.append(int(a[0].shape[-1])) or real(*a, **kw),
    )

    def run():
        cache = ArraysCache(size=2)
        with attention_phase("prefill"):
            y1 = layer(x1, cache=cache)
            y2 = layer(x2, cache=cache)
        mx.eval(y1, y2, cache[0], cache[1])
        return y1, y2, cache[0], cache[1]

    monkeypatch.delenv(gdn_pw.ENV, raising=False)
    fused = run()
    assert calls == [8192, 8192]

    monkeypatch.setenv(gdn_pw.ENV, "0")
    stock = run()
    assert calls == [8192, 8192]
    for a, b in zip(fused, stock, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert np.array_equal(_bits(a), _bits(b))


def test_gdn_prefill_prework_validation_rejects_bad_geometry():
    assert not gdn_pw.prework_geometry_supported(8192, 2048, 128, num_v_heads=48)
    assert not gdn_pw.prework_geometry_supported(8192, 2048, 48)
    assert not gdn_pw.prework_geometry_supported(4096, 2048, 128)  # val_dim == 0
    if mx.metal.is_available():
        qkv = mx.zeros((1, 0, 8192), dtype=mx.bfloat16)
        state = mx.zeros((1, 3, 8192), dtype=mx.bfloat16)
        w = mx.zeros((8192, 4, 1), dtype=mx.bfloat16)
        assert not gdn_pw.prework_eligible(qkv, state, w, key_dim=2048, head_dim=128)
        # Wrong weight layout (4, 8192, 1) rejected
        qkv_ok = mx.zeros((1, 32, 8192), dtype=mx.bfloat16)
        w_bad = mx.zeros((4, 8192, 1), dtype=mx.bfloat16)
        assert not gdn_pw.prework_eligible(qkv_ok, state, w_bad, key_dim=2048, head_dim=128)


# ---------------------------------------------------------------------------
# 3. hyper_connection_v3.py: 1-row 8-bit HC v3 & hc_v3_pending on (4, 2048, 256)
# ---------------------------------------------------------------------------


def _eager_v3_dequant_ref(module, x_row, hc: int, hidden: int, lowrank: int):
    pack = hc_v3.prepare_v3_pack(module)
    w1 = mx.dequantize(pack[0], pack[1], pack[2], group_size=64, bits=8)
    w2 = mx.dequantize(pack[3], pack[4], pack[5], group_size=64, bits=8)
    grouped = x_row.reshape(hc, hidden).astype(mx.float32)
    rms = mx.rsqrt((grouped * grouped).mean(axis=-1, keepdims=True) + 1e-6)
    normed = (grouped * rms).reshape(-1) * module.hc_norm.weight.astype(mx.float32)
    z1 = (w1.astype(mx.float32) @ normed) / float(hc)
    mix = mx.sigmoid(w2.astype(mx.float32) @ (z1[:lowrank] * mx.sigmoid(z1[:lowrank])))
    inject = 2.0 * mx.sigmoid(z1[lowrank:])
    mixed = (mix.reshape(hc, hidden) * normed.reshape(hc, hidden)).mean(axis=0)
    return mixed, inject


@needs_gpu
@pytest.mark.parametrize(
    "hc,hidden,lowrank",
    [(4, 2048, 256), (4, 2560, 320)],
    ids=["qwen4_35b_2048", "flash_next_2560"],
)
def test_hyper_v3_device_probe_and_read_parity(monkeypatch, hc, hidden, lowrank):
    assert hc_v3.hyper_v3_supported(hc, hidden, lowrank)
    assert hc_v3.device_supports_hyper_v3(hc=hc, hidden=hidden, lowrank=lowrank)

    mod = _make_gr(hc, hidden, lowrank, seed=600 + hidden, weight_scale=0.02)
    mx.random.seed(601 + hidden)
    x = (mx.random.normal((hc * hidden,)) * 0.5).astype(mx.bfloat16)
    pack = hc_v3.prepare_v3_pack(mod)

    # Both inferred geometry (no kwargs) and explicit geometry match
    mixed_inf, inj_inf = hc_v3.fused_hyper_read_v3(x, mod.hc_norm.weight, pack)
    mixed_exp, inj_exp = hc_v3.fused_hyper_read_v3(
        x, mod.hc_norm.weight, pack, hc=hc, hidden=hidden, lowrank=lowrank
    )
    mixed_r, inj_r = _eager_v3_dequant_ref(mod, x, hc, hidden, lowrank)
    mx.eval(mixed_inf, inj_inf, mixed_exp, inj_exp, mixed_r, inj_r)

    assert np.array_equal(_bits(mixed_inf), _bits(mixed_exp))
    assert np.array_equal(_bits(inj_inf), _bits(inj_exp))

    scale = mx.abs(mixed_r).max().item() + 1e-6
    err = (mx.abs(mixed_inf.astype(mx.float32) - mixed_r) / scale).max().item()
    assert err < 2e-2, f"mixed rel err {err}"
    ierr = mx.abs(inj_inf.astype(mx.float32) - inj_r).max().item()
    assert ierr < 2e-2, f"inject err {ierr}"

    # Module path engages v3 and stays within quantization tolerance of bf16 eager
    x3 = x.reshape(1, 1, hc * hidden)
    monkeypatch.setenv("MTPLX_FUSED_HC_V3", "1")
    assert mod._v3_read_applies(x3)
    m_v3, h_v3, i_v3 = mod(x3)
    monkeypatch.setenv("MTPLX_FUSED_HC_V3", "0")
    m_bf, h_bf, i_bf = mod(x3)
    mx.eval(m_v3, i_v3, m_bf, i_bf)
    assert h_v3 is x3 and h_bf is x3
    bscale = mx.abs(m_bf.astype(mx.float32)).max().item() + 1e-6
    berr = (mx.abs(m_v3.astype(mx.float32) - m_bf.astype(mx.float32)) / bscale).max().item()
    assert berr < 5e-2, f"mixed vs bf16 rel err {berr}"
    bierr = mx.abs(i_v3.astype(mx.float32) - i_bf.astype(mx.float32)).max().item()
    assert bierr < 5e-2, f"inject vs bf16 err {bierr}"


@needs_gpu
@pytest.mark.parametrize(
    "hc,hidden,lowrank",
    [(4, 2048, 256), (4, 2560, 320)],
    ids=["qwen4_35b_2048", "flash_next_2560"],
)
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_hyper_v3_pending_probe_and_module_bit_exact(
    monkeypatch, hc, hidden, lowrank, compiled
):
    # Direct parameterized self-check probe passes cleanly
    assert hc_v3._pending_probe(hc=hc, hidden=hidden, lowrank=lowrank) is None

    monkeypatch.setenv("MTPLX_FUSED_HC_V3", "1")
    monkeypatch.setenv(launch_cuts.ENV, f"a,+{hc_v3.PENDING_CUT}")
    launch_cuts.reset_for_tests()
    try:
        assert launch_cuts.serves(hc_v3.PENDING_CUT), launch_cuts.report()[
            hc_v3.PENDING_CUT
        ]["off_reason"]
        mod = _make_gr(hc, hidden, lowrank, seed=700 + hidden)
        hyper, (block, gates) = _hc_case((1, 1), hc, hidden, seed=701 + hidden, scale=3.0)

        def run(h, b, g):
            def call(hi, bi, gi):
                with launch_cuts.traced_body():
                    return mod(hi, pending=(bi, gi))

            with attention_phase("ar_decode"):
                out = mx.compile(call)(h, b, g) if compiled else mod(h, pending=(b, g))
                mx.eval(*out)
            return out

        monkeypatch.setenv(launch_cuts.ENV, f"a,-{hc_v3.PENDING_CUT}")
        want = run(hyper, block, gates)
        assert launch_cuts.report()[hc_v3.PENDING_CUT]["engaged"] == 0

        monkeypatch.setenv(launch_cuts.ENV, f"a,+{hc_v3.PENDING_CUT}")
        got = run(hyper, block, gates)
        assert launch_cuts.report()[hc_v3.PENDING_CUT]["engaged"] == 1
        for a, b in zip(want, got, strict=True):
            assert launch_cuts.bits_equal(a, b)
    finally:
        launch_cuts.reset_for_tests()


# ---------------------------------------------------------------------------
# 4. hyper_connection.py (v1): dynamic (4, 2048, 256) and (4, 2560, 320)
# ---------------------------------------------------------------------------


@needs_gpu
@pytest.mark.parametrize(
    "hc,hidden,lowrank",
    [(4, 2048, 256), (4, 2560, 320)],
    ids=["qwen4_35b_2048", "flash_next_2560"],
)
@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("use_combine", [True, False], ids=["with_inject", "mixer_only"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_hyper_v1_dynamic_parity(monkeypatch, hc, hidden, lowrank, rows, use_combine, dtype):
    assert hc_v1.hyper_read_supported(hc, hidden, lowrank, elem_bytes=2)
    mod = _make_gr(
        hc, hidden, lowrank, use_combine=use_combine, seed=800 + hidden, dtype=dtype, weight_scale=0.02
    )
    mx.random.seed(801 + hidden + rows)
    x = (mx.random.normal((1, rows, hc * hidden)) * 0.5).astype(dtype)
    mx.eval(x)

    # Direct kernel call (also verifies inference when hc/hidden omitted on combine)
    x2d = x.reshape(rows, hc * hidden)
    wi = mod.block_inject_weight.weight if use_combine else None
    k_mixed, k_inj = hc_v1.fused_hyper_read(
        x2d,
        mod.hc_norm.weight,
        mod.input_mix_weight_down.weight,
        mod.input_mix_weight_up.weight,
        wi,
        hc=None if use_combine else hc,
        hidden=None,
    )

    # Eager module reference
    monkeypatch.setenv("MTPLX_FUSED_HC", "0")
    monkeypatch.setenv("MTPLX_FUSED_HC_V3", "0")
    eager_out = mod(x)

    # Module fused-v1 path
    monkeypatch.setenv("MTPLX_FUSED_HC", "1")
    assert mod._fused_read_applies(x)
    mod_out = mod(x)

    if use_combine:
        e_mixed, _, e_inj = eager_out
        m_mixed, _, m_inj = mod_out
        mx.eval(k_mixed, k_inj, e_mixed, e_inj, m_mixed, m_inj)
        assert np.array_equal(_bits(k_mixed.reshape(m_mixed.shape)), _bits(m_mixed))
        assert np.array_equal(_bits(k_inj.reshape(m_inj.shape)), _bits(m_inj))
        ierr = mx.abs(m_inj.astype(mx.float32) - e_inj.astype(mx.float32)).max().item()
        assert ierr < 2e-2, f"v1 inject err {ierr}"
    else:
        e_mixed = eager_out
        m_mixed = mod_out
        mx.eval(k_mixed, e_mixed, m_mixed)
        assert np.array_equal(_bits(k_mixed.reshape(m_mixed.shape)), _bits(m_mixed))

    scale = mx.abs(e_mixed.astype(mx.float32)).max().item() + 1e-6
    err = (
        mx.abs(m_mixed.astype(mx.float32) - e_mixed.astype(mx.float32)) / scale
    ).max().item()
    assert err < 2e-2, f"v1 mixed rel err {err}"


def test_hyper_v1_shape_validation_and_tg_bounds():
    assert hc_v1.hyper_read_supported(4, 2048, 256, elem_bytes=2)
    assert hc_v1.hyper_read_supported(4, 2560, 320, elem_bytes=2)
    assert not hc_v1.hyper_read_supported(4, 4096, 512, elem_bytes=2)
    with pytest.raises(ValueError):
        hc_v1.fused_hyper_read(
            mx.zeros((1, 8192), dtype=mx.bfloat16),
            mx.ones((8192,), dtype=mx.bfloat16),
            mx.zeros((256, 8192), dtype=mx.bfloat16),
            mx.zeros((10240, 256), dtype=mx.bfloat16),  # mismatched wu shape
            mx.zeros((4, 8192), dtype=mx.bfloat16),
        )


@needs_gpu
def test_hyper_v3_default_pending_probe_covers_both_geometries():
    # Default zero-arg probe registered with launch_cuts proves both (4, 2048, 256) and (4, 2560, 320)
    assert hc_v3._pending_probe() is None
    assert hc_v3.device_supports_hyper_v3(4, 2048, 256)
    assert hc_v3.device_supports_hyper_v3(4, 2560, 320)
    assert not hc_v3.device_supports_hyper_v3(4, 2048, 48)  # not divisible by qgs=64
