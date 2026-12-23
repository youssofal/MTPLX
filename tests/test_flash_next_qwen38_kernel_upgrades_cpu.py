"""CPU-only unit tests for Flash-Next and Qwen 3.8 M1-M5 kernel upgrades.

Every test here executes strictly on the CPU stream / host Python (zero Metal
dispatches, zero model loads) so it can run safely while the GPU is locked.
GPU parity tests live alongside each kernel's GPU suite for the serialized
verification slot.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from tests.metal_source import function_source


@pytest.fixture(autouse=True)
def _force_cpu_stream():
    """Guarantee zero GPU dispatches in this entire module."""
    with mx.stream(mx.cpu):
        yield


class _ArraySpec:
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
        return _ArraySpec(shape, self.dtype)


# ---------------------------------------------------------------------------
# 1. MoE NAX sorted gather: fused routing weights in SwiGLU epilogue
# ---------------------------------------------------------------------------


def test_moe_sorted_gather_nax_source_fuses_row_weights_into_swiglu_epilogue():
    from mtplx.kernels import moe_sorted_gather_nax as nax_gather

    src = nax_gather._SOURCE
    assert "if constexpr (WEIGHTED)" in src
    assert "if constexpr (WT_F32)" in src
    assert "row_weights[row0 + tm + row]" in src
    assert "static_cast<T>(float(glu) * rw_f)" in src
    assert "Multiply()(glu, rw_t)" in src


def test_moe_sorted_gather_nax_applies_and_launch_handle_row_weights(monkeypatch):
    from mtplx.kernels import moe_sorted_gather_nax as nax_gather

    monkeypatch.setattr(nax_gather.nax_detect, "nax_available", lambda: True)
    monkeypatch.setattr(nax_gather, "_mlx_headers", lambda: "// stub")
    monkeypatch.delenv("MTPLX_MOE_SORTED_GATHER_KERNEL", raising=False)

    rows = nax_gather.min_rows()
    tok = _ArraySpec((512, 1, 256), mx.bfloat16)
    row_map = _ArraySpec((rows,), mx.uint32)
    idx = _ArraySpec((rows,), mx.uint32)
    w = _ArraySpec((64, 128, 32), mx.uint32)
    s = _ArraySpec((64, 128, 8), mx.bfloat16)
    b = _ArraySpec((64, 128, 8), mx.bfloat16)

    assert nax_gather.applies(
        tok, row_map, w, s, b, idx, group_size=32, bits=4, mode="affine",
        row_weights=_ArraySpec((rows,), mx.bfloat16),
    )
    assert nax_gather.applies(
        tok, row_map, w, s, b, idx, group_size=32, bits=4, mode="affine",
        row_weights=_ArraySpec((rows,), mx.float32),
    )
    # Wrong dtype, shape, or ndim rejected cleanly.
    assert not nax_gather.applies(
        tok, row_map, w, s, b, idx, group_size=32, bits=4, mode="affine",
        row_weights=_ArraySpec((rows,), mx.float16),
    )
    assert not nax_gather.applies(
        tok, row_map, w, s, b, idx, group_size=32, bits=4, mode="affine",
        row_weights=_ArraySpec((rows - 1,), mx.bfloat16),
    )
    assert not nax_gather.applies(
        tok, row_map, w, s, b, idx, group_size=32, bits=4, mode="affine",
        row_weights=_ArraySpec((rows, 1), mx.bfloat16),
    )

    launches = []

    def fake_kernel():
        def run(**kwargs):
            launches.append(kwargs)
            return (_ArraySpec(kwargs["output_shapes"][0], kwargs["output_dtypes"][0]),)

        return run

    monkeypatch.setattr(nax_gather, "_kernel", fake_kernel)
    monkeypatch.setattr(
        nax_gather,
        "_schedule",
        lambda _idx, _e: (_ArraySpec((65,), mx.int32), _ArraySpec((65,), mx.int32)),
    )

    # Unweighted launch passes WEIGHTED=False and reuses scales as dummy buffer.
    out0 = nax_gather._launch(
        tok, row_map, w, s, b, idx, group_size=32, bits=4, swiglu=True, row_weights=None
    )
    assert out0.shape == (rows, 1, 64)
    tpl0 = dict(launches[-1]["template"])
    assert tpl0["SWIGLU"] is True
    assert tpl0["WEIGHTED"] is False
    assert tpl0["WT_F32"] is False
    assert launches[-1]["inputs"][-1] is s

    # Float32 weighted launch passes WEIGHTED=True, WT_F32=True.
    rw_f32 = _ArraySpec((rows,), mx.float32)
    out1 = nax_gather._launch(
        tok, row_map, w, s, b, idx, group_size=32, bits=4, swiglu=True, row_weights=rw_f32
    )
    assert out1.shape == (rows, 1, 64)
    tpl1 = dict(launches[-1]["template"])
    assert tpl1["WEIGHTED"] is True and tpl1["WT_F32"] is True
    assert launches[-1]["inputs"][-1] is rw_f32

    # Activation-dtype weighted launch passes WEIGHTED=True, WT_F32=False.
    rw_bf16 = _ArraySpec((rows,), mx.bfloat16)
    out2 = nax_gather._launch(
        tok, row_map, w, s, b, idx, group_size=32, bits=4, swiglu=True, row_weights=rw_bf16
    )
    assert out2.shape == (rows, 1, 64)
    tpl2 = dict(launches[-1]["template"])
    assert tpl2["WEIGHTED"] is True and tpl2["WT_F32"] is False
    assert launches[-1]["inputs"][-1] is rw_bf16


def test_qwen4_moe_prefill_combine_supports_preweighted_mode_on_cpu(monkeypatch):
    from mtplx.kernels import qwen4_moe_prefill_combine as combine

    monkeypatch.setattr(combine, "_on_metal_device", lambda: True)
    rows, top_k, hidden = 8, 4, 32
    mx.random.seed(101)
    y_sorted = mx.random.normal((rows * top_k, hidden)).astype(mx.bfloat16)
    inv_order = mx.arange(rows * top_k, dtype=mx.uint32)
    shared = mx.random.normal((rows, hidden)).astype(mx.bfloat16)
    scores = mx.full((rows, top_k), 0.25, dtype=mx.bfloat16)

    assert combine.combine_eligible(y_sorted, inv_order, scores, shared)
    assert combine.combine_eligible(y_sorted, inv_order, None, shared)
    # Non-divisible row count rejected when scores is None.
    assert not combine.combine_eligible(y_sorted[:-1], inv_order[:-1], None, shared)

    # CPU reference parity between pre-weighted combine and weighted combine.
    weighted_y = (y_sorted.reshape(rows, top_k, hidden) * scores[..., None]).reshape(
        rows * top_k, hidden
    )
    ref_pre = combine.moe_prefill_combine_reference(weighted_y, inv_order, None, shared)
    ref_wt = combine.moe_prefill_combine_reference(y_sorted, inv_order, scores, shared)
    mx.eval(ref_pre, ref_wt)
    assert np.array_equal(
        np.array(ref_pre.view(mx.uint16)), np.array(ref_wt.view(mx.uint16))
    )

    # Verify _launch uses the 3-input pre-weighted kernel when scores is None.
    captured = {}

    def fake_metal_kernel(**kwargs):
        captured.update(kwargs)

        def run(**launch):
            captured["launch"] = launch
            return (_ArraySpec(launch["output_shapes"][0], launch["output_dtypes"][0]),)

        return run

    combine._kernel.cache_clear()
    monkeypatch.setattr(combine.mx.fast, "metal_kernel", fake_metal_kernel)
    try:
        out = combine._launch(weighted_y, inv_order, None, shared)
        assert out.shape == (rows, hidden)
        assert captured["input_names"] == ["y_sorted", "inv_order", "shared"]
        assert "scores" not in captured["source"]
        assert len(captured["launch"]["inputs"]) == 3
    finally:
        combine._kernel.cache_clear()


# ---------------------------------------------------------------------------
# 2. GDN pipelined 12-token prefill kernel (M1-M5 SIMD, bf16/fp16/fp32)
# ---------------------------------------------------------------------------


def test_gdn_pipelined_prefill_kernel_structure_and_routing(monkeypatch):
    from mtplx.kernels import gdn_blocked_prefill as gbp

    src = gbp._KERNEL_PIPELINED_SRC
    assert "constexpr int TB = 12;" in src
    assert "constexpr int DB = 16;" in src
    assert "constexpr int NT = 128;" in src
    assert "float2 st[8];" in src
    assert "simd_shuffle_xor(" in src
    assert "vec<InT, 4>" in src
    # No NAX/MPP instructions: runs on M1, M2, M3, M4, and M5.
    assert "MetalPerformancePrimitives" not in src
    assert "mpp::" not in src

    # Default selection is pipelined; explicit block_t or env selects blocked rollback.
    monkeypatch.delenv("MTPLX_GDN_BLOCKED_PREFILL_IMPL", raising=False)
    monkeypatch.delenv("MTPLX_GDN_BLOCKED_PREFILL_TB", raising=False)
    assert gbp._selected_impl() == "pipelined"
    assert gbp._selected_impl(block_t=32) == "blocked"

    monkeypatch.setenv("MTPLX_GDN_BLOCKED_PREFILL_IMPL", "blocked")
    assert gbp._selected_impl() == "blocked"
    monkeypatch.setenv("MTPLX_GDN_BLOCKED_PREFILL_IMPL", "invalid")
    with pytest.raises(ValueError, match="MTPLX_GDN_BLOCKED_PREFILL_IMPL"):
        gbp._selected_impl()
    monkeypatch.delenv("MTPLX_GDN_BLOCKED_PREFILL_IMPL", raising=False)

    # Dv=48 (multiple of 16, not 32) is eligible under pipelined and rejected under blocked.
    q = _ArraySpec((1, 64, 16, 128), mx.bfloat16)
    v16 = _ArraySpec((1, 64, 48, 48), mx.bfloat16)
    g_bf16 = _ArraySpec((1, 64, 48), mx.bfloat16)
    state = _ArraySpec((1, 48, 48, 128), mx.float32)
    assert gbp.blocked_prefill_eligible(q, v16, g_bf16, None, state)
    monkeypatch.setenv("MTPLX_GDN_BLOCKED_PREFILL_IMPL", "blocked")
    assert not gbp.blocked_prefill_eligible(q, v16, g_bf16, None, state)
    monkeypatch.delenv("MTPLX_GDN_BLOCKED_PREFILL_IMPL", raising=False)

    # Verify dispatch avoids redundant float32 casts on g/beta in pipelined mode.
    launches = []

    def fake_pipelined():
        def run(**kwargs):
            launches.append(kwargs)
            return tuple(
                _ArraySpec(s, dt)
                for s, dt in zip(kwargs["output_shapes"], kwargs["output_dtypes"])
            )

        return run

    monkeypatch.setattr(gbp, "_get_pipelined_kernel", fake_pipelined)
    k = _ArraySpec((1, 64, 16, 128), mx.bfloat16)
    v = _ArraySpec((1, 64, 48, 128), mx.bfloat16)
    beta_bf16 = _ArraySpec((1, 64, 48), mx.bfloat16)
    st = _ArraySpec((1, 48, 128, 128), mx.float32)
    y, s_out = gbp.gated_delta_blocked_prefill(q, k, v, g_bf16, beta_bf16, st)
    assert y.shape == (1, 64, 48, 128) and y.dtype == mx.bfloat16
    assert s_out.shape == (1, 48, 128, 128) and s_out.dtype == mx.float32
    assert launches[-1]["grid"] == (128 * (128 // 16), 48, 1)
    assert launches[-1]["threadgroup"] == (128, 1, 1)
    # Exact input objects passed through without float32 cast dispatches.
    assert launches[-1]["inputs"][3] is g_bf16
    assert launches[-1]["inputs"][4] is beta_bf16


def test_gdn_blocked_prefill_patch_preimports_qwen3_5_moe():
    import inspect
    from mtplx.kernels import gdn_blocked_prefill as gbp

    src = inspect.getsource(gbp.install_gdn_blocked_prefill_patch)
    assert '"mlx_lm.models.qwen3_5_moe"' in src


# ---------------------------------------------------------------------------
# 3. FP16 fast paths in gdn_prefill_prework and gdn_gated_norm (M1/M2 packs)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_gdn_prefill_prework_supports_bf16_and_fp16_luts_and_eligibility(monkeypatch, dtype):
    from mtplx.kernels import gdn_prefill_prework as pw

    monkeypatch.setattr(pw.mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(pw.mx, "default_device", lambda: pw.mx.gpu)

    qkv = _ArraySpec((1, 64, 10240), dtype)
    state = _ArraySpec((1, 3, 10240), dtype)
    cw = _ArraySpec((10240, 4, 1), dtype)
    assert pw.prework_eligible(qkv, state, cw)

    other = mx.float16 if dtype == mx.bfloat16 else mx.bfloat16
    assert not pw.prework_eligible(qkv, _ArraySpec((1, 3, 10240), other), cw)
    assert not pw.prework_eligible(qkv, state, _ArraySpec((10240, 4, 1), other))
    assert not pw.prework_eligible(_ArraySpec((1, 64, 10240), mx.float32), state, cw)

    # Validate LUT bits on CPU against nn.silu across representative values.
    pw.silu_table.cache_clear()
    table = pw.silu_table(dtype)
    assert table.shape == (65536,) and table.dtype == dtype
    samples = mx.array([-6.0, -1.5, -0.0, 0.0, 0.25, 1.0, 4.5], dtype=dtype)
    expected = nn.silu(samples)
    looked_up = table[samples.view(mx.uint16).astype(mx.uint32)]
    mx.eval(expected, looked_up)
    assert np.array_equal(
        np.array(looked_up.view(mx.uint16)), np.array(expected.view(mx.uint16))
    )
    pw.silu_table.cache_clear()


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_gdn_gated_norm_supports_bf16_and_fp16_luts_and_dispatch(monkeypatch, dtype):
    from mtplx.kernels import gdn_gated_norm as gn

    assert "out[i] = OutT(g * float(x[i]));" in gn._SOURCE
    assert "bfloat(" not in gn._SOURCE

    monkeypatch.setattr(gn.mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(gn.mx, "default_device", lambda: gn.mx.gpu)

    x_same = _ArraySpec((1, 64, 48, 128), dtype)
    x_f32 = _ArraySpec((1, 64, 48, 128), mx.float32)
    gate = _ArraySpec((1, 64, 48, 128), dtype)
    other = mx.float16 if dtype == mx.bfloat16 else mx.bfloat16

    assert gn.gated_eligible(x_same, gate)
    assert gn.gated_eligible(x_f32, gate)
    assert not gn.gated_eligible(_ArraySpec((1, 64, 48, 128), other), gate)

    gn.sigmoid_table.cache_clear()
    table = gn.sigmoid_table(dtype)
    assert table.shape == (65536,) and table.dtype == mx.float32
    samples = mx.array([-8.0, -1.0, 0.0, 0.5, 3.0, 7.5], dtype=dtype)
    expected = mx.sigmoid(samples.astype(mx.float32))
    looked_up = table[samples.view(mx.uint16).astype(mx.uint32)]
    mx.eval(expected, looked_up)
    assert np.array_equal(np.array(looked_up), np.array(expected))

    launches = []
    monkeypatch.setattr(
        gn,
        "_kernel",
        lambda: (lambda **kw: (launches.append(kw), (_ArraySpec(kw["output_shapes"][0], kw["output_dtypes"][0]),))[1]),
    )
    out = gn.sigmoid_gate(x_f32, gate)
    assert out.dtype == dtype and out.shape == gate.shape
    tpl = dict(launches[-1]["template"])
    assert tpl["T"] == mx.float32 and tpl["OutT"] == dtype
    gn.sigmoid_table.cache_clear()


# ---------------------------------------------------------------------------
# 4. G14 (M2/M3) threadgroup safety: gdn_conv_norm (256T) & gdn_out_fused (512T)
# ---------------------------------------------------------------------------


def test_gdn_conv_norm_uses_256_threads_across_40_tgs_below_g14_cap(monkeypatch):
    from mtplx.kernels import gdn_conv_norm as gcn

    assert gcn.TG_THREADS == 256
    assert gcn.NUM_THREADGROUPS == 40
    assert gcn.TG_THREADS <= 896
    assert gcn.NUM_THREADGROUPS * gcn.TG_THREADS == 10240
    assert "constexpr int TG = 256;" in gcn._SRC
    assert "constexpr int TG = 256;" in gcn._SRC_ROWS
    assert "tg_vals[1024]" not in gcn._SRC and "* 1024" not in gcn._SRC
    assert "tg_vals[1024]" not in gcn._SRC_ROWS and "* 1024" not in gcn._SRC_ROWS

    launches = []

    def fake_kernel():
        def run(**kw):
            launches.append(kw)
            return tuple(
                _ArraySpec(s, dt)
                for s, dt in zip(kw["output_shapes"], kw["output_dtypes"])
            )

        return run

    monkeypatch.setattr(gcn, "_kernel", fake_kernel)
    monkeypatch.setattr(gcn, "_rows_kernel", fake_kernel)

    gcn.fused_gdn_conv_norm(
        _ArraySpec((10240,), mx.float16),
        _ArraySpec((3, 10240), mx.float16),
        _ArraySpec((10240, 4), mx.float16),
    )
    assert launches[-1]["grid"] == (40 * 256, 1, 1)
    assert launches[-1]["threadgroup"] == (256, 1, 1)

    gcn.fused_gdn_conv_norm_rows(
        _ArraySpec((4, 10240), mx.float16),
        _ArraySpec((3, 10240), mx.float16),
        _ArraySpec((10240, 4), mx.float16),
    )
    assert launches[-1]["grid"] == (40 * 256, 1, 1)
    assert launches[-1]["threadgroup"] == (256, 1, 1)


def test_gdn_out_fused_uses_512_threads_below_g14_cap(monkeypatch):
    from mtplx.kernels import gdn_out_fused as gof

    assert gof.TG_SIMDGROUPS == 16
    assert gof.TG_THREADS == 512
    assert gof.TG_THREADS <= 896
    assert 48 % gof.TG_SIMDGROUPS == 0
    assert 6144 % gof.TG_THREADS == 0
    assert 2560 % gof.TG_SIMDGROUPS == 0
    assert "tg_part" not in gof._SRC  # dead threadgroup array removed

    launches = []
    monkeypatch.setattr(
        gof,
        "_kernel",
        lambda: (lambda **kw: (launches.append(kw), (_ArraySpec(kw["output_shapes"][0], kw["output_dtypes"][0]),))[1]),
    )
    gof.fused_gdn_out(
        _ArraySpec((6144,), mx.float16),
        _ArraySpec((6144,), mx.float16),
        _ArraySpec((128,), mx.float32),
        _ArraySpec((2560, 768), mx.uint32),
        _ArraySpec((2560, 96), mx.float16),
        _ArraySpec((2560, 96), mx.float16),
        group_size=64,
    )
    assert launches[-1]["grid"] == (160 * 512, 1, 1)
    assert launches[-1]["threadgroup"] == (512, 1, 1)


# ---------------------------------------------------------------------------
# 5. SDPA packed-quant D=64/128/256 bounds fix + NAX flash D=128 unlock
# ---------------------------------------------------------------------------


def test_sdpa_gqa_packed_quant_fixes_d64_d128_bounds_and_unlocks_q4(monkeypatch):
    import inspect
    from mtplx.kernels import sdpa_gqa_packed_quant as sq

    src = function_source(sq._quant_partials_kernel)
    # No hardcoded out-of-bounds p4[1] / qbank[7] for D<256.
    assert "if constexpr (qk_per_thread >= 4)" in src
    assert "if constexpr (k_bytes_per_thread == 4)" in src
    assert "else if constexpr (k_bytes_per_thread == 2)" in src
    assert "if constexpr (v_per_thread >= 4)" in src
    assert "q4_head_dim_envelope" not in inspect.getsource(sq.sdpa_gqa_packed_tail_quant)

    launches = []

    def fake_partials():
        def run(**kw):
            launches.append(("partials", kw))
            return tuple(
                _ArraySpec(s, dt)
                for s, dt in zip(kw["output_shapes"], kw["output_dtypes"])
            )

        return run

    def fake_reduce():
        def run(**kw):
            launches.append(("reduce", kw))
            return (_ArraySpec(kw["output_shapes"][0], kw["output_dtypes"][0]),)

        return run

    monkeypatch.setattr(sq, "_quant_partials_kernel", fake_partials)
    monkeypatch.setattr(sq, "_paged_reduce_kernel", fake_reduce)

    for head_dim in (64, 128, 256):
        for bits in (4, 8):
            packed = head_dim if bits == 8 else head_dim // 2
            kv_dtype = mx.int8 if bits == 8 else mx.uint8
            q = _ArraySpec((1, 24, 4, head_dim), mx.bfloat16)
            k_q = mx.zeros((1, 4, 640, packed), dtype=kv_dtype)
            v_q = mx.zeros((1, 4, 640, packed), dtype=kv_dtype)
            k_s = _ArraySpec((1, 4, 640, 1), mx.float32)
            v_s = _ArraySpec((1, 4, 640, 1), mx.float32)
            out = sq.sdpa_gqa_packed_tail_quant(
                queries=q, k_q=k_q, k_scale=k_s, v_q=v_q, v_scale=v_s,
                offset=512, scale=head_dim**-0.5, bits=bits,
            )
            assert out is not None, (head_dim, bits)
            assert out.shape == (1, 24, 4, head_dim)
            ptpl = dict(launches[-2][1]["template"])
            assert ptpl["D"] == head_dim and ptpl["KBITS"] == bits


@pytest.mark.parametrize("head_dim", [128, 256])
def test_sdpa_nax_flash_and_dsplit_accept_d128_and_d256(monkeypatch, head_dim):
    from mtplx.kernels import sdpa_nax_flash as nf
    from mtplx.kernels import sdpa_nax_flash_dsplit as nfd

    def fake_partials():
        def run(**kw):
            return tuple(
                _ArraySpec(s, dt)
                for s, dt in zip(kw["output_shapes"], kw["output_dtypes"])
            )

        return run

    def fake_reduce():
        def run(**kw):
            return (_ArraySpec(kw["output_shapes"][0], kw["output_dtypes"][0]),)

        return run

    for mod, fn_name, kernel_attr in (
        (nf, "sdpa_nax_flash", "_nax_flash_kernel"),
        (nfd, "sdpa_nax_flash_dsplit", "_nax_flash_dsplit_kernel"),
    ):
        monkeypatch.setattr(mod, "nax_available", lambda: True)
        monkeypatch.setattr(mod.mx.metal, "is_available", lambda: True)
        monkeypatch.setattr(mod, kernel_attr, fake_partials)
        monkeypatch.setattr(mod, "_paged_reduce_kernel", fake_reduce)
        q = _ArraySpec((1, 24, 4, head_dim), mx.bfloat16)
        k = _ArraySpec((1, 4, 512, head_dim), mx.bfloat16)
        v = _ArraySpec((1, 4, 512, head_dim), mx.bfloat16)
        out = getattr(mod, fn_name)(queries=q, keys=k, values=v, offset=256, scale=0.1)
        assert out is not None and out.shape == (1, 24, 4, head_dim)

        # Unsupported D=64 still fails closed.
        q64 = _ArraySpec((1, 24, 4, 64), mx.bfloat16)
        k64 = _ArraySpec((1, 4, 512, 64), mx.bfloat16)
        assert getattr(mod, fn_name)(queries=q64, keys=k64, values=k64, offset=256, scale=0.1) is None


# ---------------------------------------------------------------------------
# 6. qwen4_m4_routed_down 1-dispatch shared tail + qwen4_m4_route 20-barrier tail
# ---------------------------------------------------------------------------


def test_qwen4_m4_routed_down_bind_is_one_parallel_dispatch(monkeypatch):
    from mtplx.kernels import qwen4_m4_routed_down as down

    definitions = []
    launches = []

    def fake_metal_kernel(**kwargs):
        definitions.append(kwargs)

        def run(**launch):
            launches.append(launch)
            return (_ArraySpec(launch["output_shapes"][0], launch["output_dtypes"][0]),)

        return run

    monkeypatch.setattr(down, "_KERNELS", {})
    monkeypatch.setattr(down.mx.fast, "metal_kernel", fake_metal_kernel)

    fn = down.bind()
    routed_h = _ArraySpec((4, 10, 640), mx.bfloat16)
    rest = tuple(object() for _ in range(7))
    out = fn(routed_h, *rest)

    assert len(definitions) == 1 and len(launches) == 1
    assert definitions[0]["name"] == "mtplx_qwen4_m4_routed_down_parallel_shared_tail"
    assert (launches[0]["grid"], launches[0]["threadgroup"]) == down.parallel_launch_geometry()
    assert launches[0]["threadgroup"][0] == 160 <= 256
    assert out.shape == (4, 2560) and out.dtype == mx.bfloat16

    src = down.parallel_source()
    assert "bfloat gated_shared = bfloat(" in src
    assert "output[index] = bfloat(\n        float(routed_value) + float(gated_shared));" in src
    assert "hyper" not in src and "inject" not in src


def test_qwen4_m4_route_tail_uses_two_barriers_per_topk_round():
    from mtplx.kernels import qwen4_m4_route as route

    src = route.tail_source()
    loop_start = src.index("for (int s = 0; s < TTOPK; ++s)")
    loop_end = src.index("// ---- gather, bf16 renormalise", loop_start)
    loop_body = src[loop_start:loop_end]
    assert loop_body.count("threadgroup_barrier(") == 2
    assert "selected[TTOPK - 1 - s] = winner;" in loop_body
    assert "keys[winner & 0xFFFFu] = 0u;" in loop_body
