"""Tests for independent routed ``down_proj`` quantization in native Metal MoE verify.

Covers:
1. CPU-only tests (``test_cpu_*``; zero Metal compilation, zero GPU allocation):
   - ``GroupedMoePacking`` default inheritance (``None -> routed_bits/routed_group``),
     explicit asymmetric packings (``4b/g32 + 8b/g64``, ``4b/g64 + 8b/g64``,
     ``4b/g32 + 4b/g64``, ``8b/g64 + 4b/g32``), ``_replace`` preservation, hashing.
   - ``packing_of`` / ``geometry_of`` / ``supported`` / ``_block_contract_reason``
     for uniform and asymmetric blocks, including independent ``inter % rdg == 0``
     and ``down_proj`` tensor shape validation.
   - Metal kernel function names and ``lru_cache`` keys never colliding across
     ``(routed_bits, routed_group, routed_down_bits, routed_down_group)`` for
     ``moe_grouped_verify`` and ``moe_persistent_m27``, while uniform packings keep
     their exact existing kernel tags and cache entries.
   - Threadgroup size ceiling (``<= 704`` threads for M1 safety) and ``WBYTES`` /
     ``GPROW`` / ``BPT`` / ``GROUP_SIZE`` code-generation formulas.
   - ``moe_grouped_verify.forward`` dispatching ``gate_up`` with ``(routed_bits,
     routed_group)`` and ``down_proj`` with ``(eff_routed_down_bits,
     eff_routed_down_group)`` across ``M = 1, 4, 8, 16``.
2. GPU bit-exact Class-A parity tests (``test_gpu_*``):
   - ``gate_up = (4, 32), down = (8, 64)`` and ``gate_up = (4, 64), down = (8, 64)``
     across ``float16`` and ``bfloat16`` and widths ``M = 1, 4, 8, 16``.
   - ``install`` / ``serves`` binding 100% natively on homogeneous asymmetric and
     mixed uniform + asymmetric layers (zero declines, zero cache collisions).
   - Flash-Next plain-down geometry (``H=2560, I=640, K=10``, non-fast ``qmv_impl``).

Run CPU-only subset:
    pytest -rs -k test_cpu tests/test_moe_asymmetric_down_bits.py

Run full suite (CPU + GPU bit-exact parity):
    pytest -rs tests/test_moe_asymmetric_down_bits.py
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import pytest

from mtplx.kernels import launch_cuts
from mtplx.kernels import moe_grouped_verify as mgv
from mtplx.kernels import moe_persistent_m27 as m27


# ---------------------------------------------------------------------------
# Pure-Python CPU mock helpers (zero mx.array allocation, zero GPU execution)
# ---------------------------------------------------------------------------


class _ArraySpec:
    """Lightweight shape/dtype stand-in for CPU contract & routing tests."""

    def __init__(self, shape: tuple[int, ...], dtype: Any):
        self.shape = tuple(int(d) for d in shape)
        self.dtype = dtype
        self.ndim = len(self.shape)
        self.size = math.prod(self.shape) if self.shape else 1

    def reshape(self, *shape: int) -> "_ArraySpec":
        target = shape[0] if (len(shape) == 1 and isinstance(shape[0], tuple)) else shape
        return _ArraySpec(tuple(int(d) for d in target), self.dtype)


def _mock_linear(out_dim: int, in_dim: int, bits: int, group: int, dtype: Any, *, mode: str = "affine"):
    return SimpleNamespace(
        weight=_ArraySpec((out_dim, in_dim * bits // 32), mx.uint32),
        scales=_ArraySpec((out_dim, in_dim // group), dtype),
        biases=_ArraySpec((out_dim, in_dim // group), dtype),
        bits=bits,
        group_size=group,
        mode=mode,
        bias=None,
    )


def _mock_switch_down(
    num_experts: int, out_dim: int, in_dim: int, bits: int, group: int, dtype: Any, *, mode: str = "affine"
):
    return SimpleNamespace(
        weight=_ArraySpec((num_experts, out_dim, in_dim * bits // 32), mx.uint32),
        scales=_ArraySpec((num_experts, out_dim, in_dim // group), dtype),
        biases=_ArraySpec((num_experts, out_dim, in_dim // group), dtype),
        bits=bits,
        group_size=group,
        mode=mode,
        bias=None,
    )


def _mock_layer(
    *,
    hidden: int = 2048,
    inter: int = 512,
    shared_inter: int = 512,
    num_experts: int = 256,
    top_k: int = 8,
    routed_bits: int = 4,
    routed_group: int = 32,
    down_bits: int = 8,
    down_group: int = 64,
    shared_bits: int = 8,
    shared_group: int = 64,
    router_bits: int = 8,
    router_group: int = 64,
    hc_count: int = 4,
    dtype: Any = mx.float16,
    has_shared: bool = True,
):
    switch_mlp = SimpleNamespace(
        gu_weight=_ArraySpec((num_experts, 2 * inter, hidden * routed_bits // 32), mx.uint32),
        gu_scales=_ArraySpec((num_experts, 2 * inter, hidden // routed_group), dtype),
        gu_biases=_ArraySpec((num_experts, 2 * inter, hidden // routed_group), dtype),
        down_proj=_mock_switch_down(num_experts, hidden, inter, down_bits, down_group, dtype),
        bits=routed_bits,
        group_size=routed_group,
        mode="affine",
        bias=None,
    )
    if has_shared:
        shared_expert = SimpleNamespace(
            gu_weight=_ArraySpec((2 * shared_inter, hidden * shared_bits // 32), mx.uint32),
            gu_scales=_ArraySpec((2 * shared_inter, hidden // shared_group), dtype),
            gu_biases=_ArraySpec((2 * shared_inter, hidden // shared_group), dtype),
            down_proj=_mock_linear(hidden, shared_inter, shared_bits, shared_group, dtype),
            bits=shared_bits,
            group_size=shared_group,
            mode="affine",
            bias=None,
        )
        shared_gate = _mock_linear(1, hidden, shared_bits, shared_group, dtype)
    else:
        shared_expert = None
        shared_gate = None

    block = SimpleNamespace(
        num_experts=num_experts,
        top_k=top_k,
        norm_topk_prob=True,
        sharding_group=None,
        gate=_mock_linear(num_experts, hidden, router_bits, router_group, dtype),
        switch_mlp=switch_mlp,
        shared_expert=shared_expert,
        shared_expert_gate=shared_gate,
    )
    layer = SimpleNamespace(
        mlp=block,
        mlp_hyper_connection=SimpleNamespace(hc_count=hc_count),
    )
    return layer


# ---------------------------------------------------------------------------
# 1. CPU-only tests
# ---------------------------------------------------------------------------


def test_cpu_grouped_moe_packing_defaults_and_asymmetric_fields() -> None:
    # Existing presets remain backwards-compatible and inherit gate_up packing.
    assert mgv.OPTIMIZED_SPEED.routed_down_bits is None
    assert mgv.OPTIMIZED_SPEED.routed_down_group is None
    assert mgv.OPTIMIZED_SPEED.eff_routed_down_bits == 4
    assert mgv.OPTIMIZED_SPEED.eff_routed_down_group == 32
    assert mgv.BARE_SPEED.eff_routed_down_bits == 4
    assert mgv.BARE_SPEED.eff_routed_down_group == 64
    assert mgv.OPTIMIZED_QUALITY.eff_routed_down_bits == 8
    assert mgv.OPTIMIZED_QUALITY.eff_routed_down_group == 64

    # Positional construction of the original 9 fields still works.
    legacy = mgv.GroupedMoePacking(4, 32, 8, 64, 8, 64, 0, 0, True)
    assert legacy == mgv.OPTIMIZED_SPEED

    asym_g32 = mgv.GroupedMoePacking(
        routed_bits=4,
        routed_group=32,
        shared_bits=8,
        shared_group=64,
        router_bits=8,
        router_group=64,
        routed_down_bits=8,
        routed_down_group=64,
    )
    assert asym_g32.eff_routed_down_bits == 8
    assert asym_g32.eff_routed_down_group == 64
    assert asym_g32 != mgv.OPTIMIZED_SPEED
    assert hash(asym_g32) != hash(mgv.OPTIMIZED_SPEED)

    # S-Mode shared_expert Q4 swap preserves asymmetric routed down fields.
    swapped = asym_g32._replace(shared_bits=4, shared_group=64)
    assert swapped.shared_bits == 4
    assert swapped.routed_bits == 4
    assert swapped.routed_group == 32
    assert swapped.eff_routed_down_bits == 8
    assert swapped.eff_routed_down_group == 64


@pytest.mark.parametrize("dtype", (mx.float16, mx.bfloat16))
@pytest.mark.parametrize(
    ("rb", "rg", "db", "dg", "expect_db", "expect_dg"),
    [
        (4, 32, 4, 32, None, None),
        (4, 64, 4, 64, None, None),
        (8, 64, 8, 64, None, None),
        (4, 32, 8, 64, 8, 64),
        (4, 64, 8, 64, 8, None),
        (4, 32, 4, 64, None, 64),
        (8, 64, 4, 32, 4, 32),
        (4, 32, 8, 32, 8, None),
    ],
)
def test_cpu_packing_of_and_contract_accept_uniform_and_asymmetric(
    dtype: Any, rb: int, rg: int, db: int, dg: int, expect_db: int | None, expect_dg: int | None
) -> None:
    layer = _mock_layer(routed_bits=rb, routed_group=rg, down_bits=db, down_group=dg, dtype=dtype)
    packing = mgv.packing_of(layer.mlp)
    assert packing.routed_bits == rb
    assert packing.routed_group == rg
    assert packing.routed_down_bits is expect_db
    assert packing.routed_down_group is expect_dg
    assert packing.eff_routed_down_bits == db
    assert packing.eff_routed_down_group == dg
    assert packing.has_shared is True

    geom = mgv.geometry_of(layer.mlp, layer=layer)
    assert geom == mgv.GroupedMoeGeometry(
        hidden=2048, num_experts=256, top_k=8, inter=512, shared_inter=512, hc_count=4, norm_topk_prob=True
    )

    for rows in (1, 2, 4, 8, 9, 13, 16):
        assert mgv._block_contract_reason(layer.mlp, layer=layer, rows=rows) is None

    # Flash-Next (I=640, plain down path) also passes cleanly.
    fn_layer = _mock_layer(
        hidden=2560,
        inter=640,
        shared_inter=640,
        num_experts=512,
        top_k=10,
        routed_bits=rb,
        routed_group=rg,
        down_bits=db,
        down_group=dg,
        dtype=dtype,
    )
    assert mgv._block_contract_reason(fn_layer.mlp, layer=fn_layer, rows=4) is None


def test_cpu_supported_and_contract_reject_invalid_down_packing_and_shapes() -> None:
    # Supported gate checks down bits/groups and inter % down_group independently of h % routed_group.
    assert mgv.supported(
        2048, 512, 256, 8, rows=4, routed_bits=4, routed_group=32, routed_down_bits=8, routed_down_group=64, dtype=mx.float16
    )
    assert mgv.supported(
        2048, 512, 256, 8, rows=16, routed_bits=4, routed_group=64, routed_down_bits=8, routed_down_group=64, dtype=mx.bfloat16
    )
    # inter=96 is divisible by 32 (gate_up group) but NOT 64 (down group).
    assert not mgv.supported(
        2048, 96, 256, 8, rows=4, routed_bits=4, routed_group=32, routed_down_bits=8, routed_down_group=64, has_shared=False
    )
    # Conversely, inter=96 IS divisible by 32 (down group) while h=2048 is divisible by 64 (gate_up group).
    assert mgv.supported(
        2048, 96, 256, 8, rows=4, routed_bits=4, routed_group=64, routed_down_bits=8, routed_down_group=32, has_shared=False
    )
    for bad_bits in (0, 2, 3, 5, 6, 16):
        assert not mgv.supported(
            2048, 512, 256, 8, routed_bits=4, routed_group=32, routed_down_bits=bad_bits, routed_down_group=64
        )
    for bad_group in (0, 16, 48, 128):
        assert not mgv.supported(
            2048, 512, 256, 8, routed_bits=4, routed_group=32, routed_down_bits=8, routed_down_group=bad_group
        )

    # Unsupported down_proj bits/group or dense down_proj fail packing_of cleanly.
    bad_bits_layer = _mock_layer(routed_bits=4, routed_group=32, down_bits=4, down_group=64)
    bad_bits_layer.mlp.switch_mlp.down_proj.bits = 6
    with pytest.raises(ValueError, match="unsupported routed/down/router packing"):
        mgv.packing_of(bad_bits_layer.mlp)
    reason = mgv._block_contract_reason(bad_bits_layer.mlp, layer=bad_bits_layer, rows=4)
    assert reason is not None and "down affine 6b/g64" in reason

    dense_down = _mock_layer(routed_bits=4, routed_group=32, down_bits=4, down_group=32)
    dense_down.mlp.switch_mlp.down_proj = SimpleNamespace(weight=_ArraySpec((256, 2048, 512), mx.float16))
    with pytest.raises(ValueError, match="unsupported routed/down/router packing"):
        mgv.packing_of(dense_down.mlp)

    # Wrong down_proj weight word count (4-bit width 64 instead of 8-bit width 128) is rejected.
    bad_w = _mock_layer(routed_bits=4, routed_group=32, down_bits=8, down_group=64, dtype=mx.float16)
    bad_w.mlp.switch_mlp.down_proj.weight = _ArraySpec((256, 2048, 64), mx.uint32)
    w_reason = mgv._block_contract_reason(bad_w.mlp, layer=bad_w, rows=4)
    assert w_reason is not None and "routed.down.weight" in w_reason and "(256, 2048, 128)" in w_reason

    # Wrong down_proj scales shape (g32 width 16 instead of g64 width 8) is rejected.
    bad_s = _mock_layer(routed_bits=4, routed_group=32, down_bits=8, down_group=64, dtype=mx.float16)
    bad_s.mlp.switch_mlp.down_proj.scales = _ArraySpec((256, 2048, 16), mx.float16)
    s_reason = mgv._block_contract_reason(bad_s.mlp, layer=bad_s, rows=4)
    assert s_reason is not None and "routed.down.scales" in s_reason and "(256, 2048, 8)" in s_reason


def test_cpu_kernel_cache_keys_names_and_metal_constants_distinct(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Metal kernel names, cache keys, word/group constants, and M1 <=704 TG cap."""

    built: dict[str, dict[str, Any]] = {}

    def _fake_metal_kernel(*, name: str, input_names, output_names, header: str, source: str, **_kw):
        rec = {
            "name": name,
            "input_names": list(input_names),
            "output_names": list(output_names),
            "header": header,
            "source": source,
        }
        built[name] = rec
        return rec

    monkeypatch.setattr(mx.fast, "metal_kernel", _fake_metal_kernel)
    mgv._fused_routed_down_shared_kernel.cache_clear()
    mgv._grouped_routed_down_kernel.cache_clear()
    mgv._grouped_routed_glu_kernel.cache_clear()
    m27._persistent_moe_kernel.cache_clear()

    try:
        # 1. Fused routed down + shared down distinguishes all 4 (bits, group) pairs.
        fused_names = {}
        for db, dg in ((4, 32), (4, 64), (8, 32), (8, 64)):
            rec, threads = mgv._fused_routed_down_shared_kernel(
                4, 2048, 512, 8, db, dg, True, 512, 8, 64, 4, True, False, mx.float16, False
            )
            assert threads == 160 <= 704  # M1 threadgroup cap
            assert f"_b{db}g{dg}_" in rec["name"]
            assert f"WBYTES = {512 * db // 8}u;" in rec["header"]
            assert f"GPROW = {512 // dg}u;" in rec["header"]
            assert f"GROUP_SIZE = {dg}u;" in rec["header"]
            fused_names[(db, dg)] = rec["name"]
        assert len(set(fused_names.values())) == 4
        # 8b/g64 down must use uint2 fast Q8 streaming helper (not Q4 load_q4_16).
        hdr_q8 = built[fused_names[(8, 64)]]["header"]
        assert "r_qdot_quad(" in hdr_q8 and "r_load_q4_16" not in hdr_q8
        assert "BLK = 256u;" in hdr_q8 and "VPT = 8u;" in hdr_q8 and "BPT = 8u;" in hdr_q8

        # 2. Flash-Next K=10 threadgroup stays well under M1 704-thread limit.
        fn_rec, fn_threads = mgv._fused_routed_down_shared_kernel(
            4, 2560, 640, 10, 8, 64, True, 640, 8, 64, 4, True, False, mx.float16, False
        )
        assert fn_threads == 192 <= 704
        assert "WBYTES = 640u;" in fn_rec["header"]
        assert "GPROW = 10u;" in fn_rec["header"]
        assert "BLK = 128u;" in fn_rec["header"] and "VPT = 4u;" in fn_rec["header"]

        # 3. Coalesced grouped_routed_down (M >= 11) distinguishes all 4 (bits, group) pairs.
        grp_names = {}
        for db, dg in ((4, 32), (4, 64), (8, 32), (8, 64)):
            rec = mgv._grouped_routed_down_kernel(2048, 512, db, dg, mx.float16, False)
            assert f"_b{db}_g{dg}" in rec["name"]
            assert f"WBYTES = {512 * db // 8}u;" in rec["header"]
            assert f"GPROW = {512 // dg}u;" in rec["header"]
            grp_names[(db, dg)] = rec["name"]
        assert len(set(grp_names.values())) == 4

        # 4. Persistent single-dispatch kernel omits _rd* tag for uniform packings and
        #    appends _rd{rdb}g{rdg} for asymmetric packings (zero collision, zero extra compile).
        common_args = (4, 2048, 512, 256, 8, 20, True, 4, 32, 8, 64, True, 512, 8, 64, 8, 64, 4, True, False, mx.float16)
        u_default = m27._persistent_moe_kernel(*common_args)
        u_explicit = m27._persistent_moe_kernel(*common_args, 4, 32)
        a_8_64 = m27._persistent_moe_kernel(*common_args, 8, 64)
        a_4_64 = m27._persistent_moe_kernel(*common_args, 4, 64)
        assert "_rd" not in u_default["name"]
        assert u_default["name"] == u_explicit["name"]
        assert "_rb4g32_rd8g64_" in a_8_64["name"]
        assert "_rb4g32_rd4g64_" in a_4_64["name"]
        assert len({u_default["name"], a_8_64["name"], a_4_64["name"]}) == 3
        assert "row_base * 512u + lane * 8u" in a_8_64["source"]
        assert "row_base * 8u + lane / 8u" in a_8_64["source"]
        assert "dw_p += 256u;" in a_8_64["source"]
        assert "ds_p += 4u;" in a_8_64["source"]
        assert m27.persistent_moe_supported(
            2048, 512, 256, 8, rows=4, routed_bits=4, routed_group=32, routed_down_bits=8, routed_down_group=64
        )
        assert not m27.persistent_moe_supported(
            2048, 96, 256, 8, rows=4, routed_bits=4, routed_group=32, routed_down_bits=8, routed_down_group=64, has_shared=False
        )
        assert not m27.persistent_moe_supported(
            2048, 512, 256, 8, rows=4, routed_bits=4, routed_group=32, routed_down_bits=6, routed_down_group=64
        )
    finally:
        mgv._fused_routed_down_shared_kernel.cache_clear()
        mgv._grouped_routed_down_kernel.cache_clear()
        mgv._grouped_routed_glu_kernel.cache_clear()
        m27._persistent_moe_kernel.cache_clear()


@pytest.mark.parametrize("rows", (1, 4, 8, 16))
def test_cpu_forward_passes_distinct_gate_up_and_down_packings(
    monkeypatch: pytest.MonkeyPatch, rows: int
) -> None:
    """Confirm forward() sends (4, 32) to gate_up and (8, 64) to down_proj and m27."""

    layer = _mock_layer(routed_bits=4, routed_group=32, down_bits=8, down_group=64, dtype=mx.float16)
    block = layer.mlp
    calls: dict[str, tuple[int, int]] = {}

    monkeypatch.setattr(mgv, "_tables_for_context", lambda _dt, _ctx: ("silu_tbl", "gate_tbl"))
    monkeypatch.setattr(
        mgv,
        "_cached_routed_views",
        lambda b, **_kw: (
            (b.switch_mlp.gu_weight, b.switch_mlp.gu_scales, b.switch_mlp.gu_biases),
            (b.switch_mlp.down_proj.weight, b.switch_mlp.down_proj.scales, b.switch_mlp.down_proj.biases),
        ),
    )

    def _fake_m27_avail(*_a, **kw):
        calls["m27_gu"] = (kw["routed_bits"], kw["routed_group"])
        calls["m27_dn"] = (kw["routed_down_bits"], kw["routed_down_group"])
        return False

    monkeypatch.setattr(m27, "persistent_moe_available", _fake_m27_avail)
    monkeypatch.setattr(mgv, "route_logits", lambda *_a, **_kw: ("logits", "slogits"))
    monkeypatch.setattr(mgv, "route_tail_grouped", lambda *_a, **_kw: ("eids", "scores", "sfactor", "groups"))

    def _fake_folded(*_a, **kw):
        calls["glu"] = (kw["routed_bits"], kw["routed_group"])
        return ("rh", "eids", "scores", "sh", "sfactor")

    def _fake_grouped_glu(*_a, **kw):
        calls["glu"] = (kw["routed_bits"], kw["routed_group"])
        return ("rh", "sh")

    def _fake_fused_down(*_a, **kw):
        calls["down_fused"] = (kw["routed_bits"], kw["routed_group"])
        return _ArraySpec((1, rows, 4 * 2048), mx.float16)

    def _fake_grouped_down(*_a, **kw):
        calls["down_grouped"] = (kw["bits"], kw["group_size"])
        return "down_buf"

    monkeypatch.setattr(mgv, "folded_route_glu_shared", _fake_folded)
    monkeypatch.setattr(mgv, "grouped_routed_glu_shared", _fake_grouped_glu)
    monkeypatch.setattr(mgv, "fused_routed_down_shared", _fake_fused_down)
    monkeypatch.setattr(mgv, "grouped_routed_down", _fake_grouped_down)
    monkeypatch.setattr(
        mgv,
        "reduce_shared_residual",
        lambda *_a, **_kw: _ArraySpec((1, rows, 4 * 2048), mx.float16),
    )

    x = _ArraySpec((1, rows, 2048), mx.float16)
    hyper = _ArraySpec((1, rows, 4 * 2048), mx.float16)
    inject = _ArraySpec((1, rows, 4), mx.float16)
    out = mgv.forward(block, x, hyper, inject, context=launch_cuts.COMPILED, down_mode="auto")

    assert out.shape == hyper.shape
    assert calls["m27_gu"] == (4, 32)
    assert calls["m27_dn"] == (8, 64)
    assert calls["glu"] == (4, 32)
    if rows <= 10:
        assert calls["down_fused"] == (8, 64)
        assert "down_grouped" not in calls
    else:
        assert calls["down_grouped"] == (8, 64)
        assert "down_fused" not in calls


# ---------------------------------------------------------------------------
# 2. GPU Class-A bit-exact parity tests (run only after GPU lock is free)
# ---------------------------------------------------------------------------


def _require_gpu() -> None:
    if not mx.metal.is_available():
        pytest.skip("Metal kernels require GPU")


def _fast_qpack(key, shape_prefix: tuple[int, ...], cols: int, *, bits: int, group: int, spread: float, dtype: Any):
    k1, k2, k3 = mx.random.split(key, 3)
    weights = mx.random.randint(
        -(2**31), 2**31 - 1, (*shape_prefix, cols * bits // 32), dtype=mx.int32, key=k1
    ).view(mx.uint32)
    span = spread * (0.7 + 0.6 * mx.random.uniform(shape=(*shape_prefix, cols // group), key=k2))
    scales = (2.0 * span / float((1 << bits) - 1)).astype(dtype)
    biases = (-span * (0.9 + 0.2 * mx.random.uniform(shape=(*shape_prefix, cols // group), key=k3))).astype(dtype)
    mx.eval(weights, scales, biases)
    return weights, scales, biases


def _qlinear(key, out_dims: int, in_dims: int, *, bits: int, group: int, spread: float, dtype: Any):
    w, s, b = _fast_qpack(key, (out_dims,), in_dims, bits=bits, group=group, spread=spread, dtype=dtype)
    proj = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
    nn.Module.__init__(proj)
    proj.weight, proj.scales, proj.biases = w, s, b
    proj.group_size, proj.bits, proj.mode = int(group), int(bits), "affine"
    return proj


def _qswitch_linear(key, experts: int, out_dims: int, in_dims: int, *, bits: int, group: int, spread: float, dtype: Any):
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear

    w, s, b = _fast_qpack(key, (experts, out_dims), in_dims, bits=bits, group=group, spread=spread, dtype=dtype)
    proj = QuantizedSwitchLinear.__new__(QuantizedSwitchLinear)
    nn.Module.__init__(proj)
    proj.weight, proj.scales, proj.biases = w, s, b
    proj.group_size, proj.bits, proj.mode = int(group), int(bits), "affine"
    return proj


def _synthetic_layer(
    packing: mgv.GroupedMoePacking,
    seed: int,
    *,
    hidden: int = 2048,
    num_experts: int = 128,
    top_k: int = 8,
    inter: int = 512,
    shared_inter: int = 512,
    hc_count: int = 4,
    dtype: Any = mx.float16,
):
    from mtplx.models.qwen4_exp import DecoderLayer, SparseMoeBlock, _FusedGateUpMLP, _FusedGateUpSwitchGLU

    keys = mx.random.split(mx.random.key(seed), 6)
    block = SparseMoeBlock.__new__(SparseMoeBlock)
    nn.Module.__init__(block)
    block.num_experts = int(num_experts)
    block.top_k = int(top_k)
    block.norm_topk_prob = True
    block.sharding_group = None

    block.gate = _qlinear(
        keys[0], num_experts, hidden, bits=packing.router_bits, group=packing.router_group, spread=0.05, dtype=dtype
    )
    rgu_w, rgu_s, rgu_b = _fast_qpack(
        keys[2],
        (num_experts, 2 * inter),
        hidden,
        bits=packing.routed_bits,
        group=packing.routed_group,
        spread=0.04,
        dtype=dtype,
    )
    rdown = _qswitch_linear(
        keys[3],
        num_experts,
        hidden,
        inter,
        bits=packing.eff_routed_down_bits,
        group=packing.eff_routed_down_group,
        spread=0.05,
        dtype=dtype,
    )
    block.switch_mlp = _FusedGateUpSwitchGLU(
        rdown, rgu_w, rgu_s, rgu_b, group_size=packing.routed_group, bits=packing.routed_bits, mode="affine"
    )
    block.shared_expert_gate = _qlinear(
        keys[1],
        1,
        hidden,
        bits=packing.eff_shared_gate_bits,
        group=packing.eff_shared_gate_group,
        spread=0.05,
        dtype=dtype,
    )
    sgu_w, sgu_s, sgu_b = _fast_qpack(
        keys[4],
        (2 * shared_inter,),
        hidden,
        bits=packing.shared_bits,
        group=packing.shared_group,
        spread=0.03,
        dtype=dtype,
    )
    sdown = _qlinear(
        keys[5], hidden, shared_inter, bits=packing.shared_bits, group=packing.shared_group, spread=0.05, dtype=dtype
    )
    block.shared_expert = _FusedGateUpMLP(
        sdown, sgu_w, sgu_s, sgu_b, group_size=packing.shared_group, bits=packing.shared_bits, mode="affine"
    )

    layer = DecoderLayer.__new__(DecoderLayer)
    nn.Module.__init__(layer)
    layer.is_linear = False
    layer.mlp = block
    layer.mlp_hyper_connection = SimpleNamespace(hc_count=int(hc_count))
    return layer


def _assert_bits_equal(want: mx.array, got: mx.array, label: str) -> None:
    mx.eval(want, got)
    assert want.shape == got.shape and want.dtype == got.dtype, f"{label}: {want.shape}/{want.dtype} vs {got.shape}/{got.dtype}"
    assert launch_cuts.bits_equal(want, got), f"{label}: bit mismatch against stock SparseMoeBlock"


@pytest.mark.parametrize(
    ("label", "routed_bits", "routed_group", "down_bits", "down_group"),
    [
        ("gu4g32_dn8g64", 4, 32, 8, 64),
        ("gu4g64_dn8g64", 4, 64, 8, 64),
    ],
)
@pytest.mark.parametrize("dtype", (mx.float16, mx.bfloat16))
def test_gpu_asymmetric_down_bit_exact_across_widths(
    label: str, routed_bits: int, routed_group: int, down_bits: int, down_group: int, dtype: Any
) -> None:
    """Bit-identical parity vs stock SparseMoeBlock at M=1, 4, 8, 16 (fused + grouped)."""
    from mtplx.attention_context import attention_phase
    from mtplx.models.qwen4_exp import SparseMoeBlock

    _require_gpu()
    packing = mgv.GroupedMoePacking(
        routed_bits=routed_bits,
        routed_group=routed_group,
        shared_bits=8,
        shared_group=64,
        router_bits=8,
        router_group=64,
        routed_down_bits=down_bits,
        routed_down_group=down_group,
    )
    seed = 41000 + routed_group * 17 + (0 if dtype == mx.float16 else 101)
    layer = _synthetic_layer(packing, seed=seed, hidden=2048, num_experts=128, top_k=8, inter=512, shared_inter=512, dtype=dtype)
    block = layer.mlp

    try:
        report = mgv.install([layer], rows=(1, 4, 8, 16), down_mode="auto")
        assert report["bound"] == 1
        assert report["shared_fused"] == 1
        assert report["declined"] == {}
        for m in (1, 4, 8, 16):
            assert mgv.serves(block, rows=m, dtype=dtype) is True

        for m in (1, 4, 8, 16):
            keys = mx.random.split(mx.random.key(seed + m * 31), 3)
            x = (mx.random.normal((1, m, 2048), key=keys[0]) * 2.0).astype(dtype)
            hyper = mx.random.normal((1, m, 4 * 2048), key=keys[1]).astype(dtype)
            inject = mx.random.normal((1, m, 4), key=keys[2]).astype(dtype)
            mx.eval(x, hyper, inject)

            want_res = mgv._run_in_context(
                launch_cuts.COMPILED, lambda a, b, c: mgv._stock_block_forward(block, a, b, c), x, hyper, inject
            )
            for mode in ("auto", "fused", "grouped"):
                got_res = mgv._run_in_context(
                    launch_cuts.COMPILED,
                    lambda a, b, c, _m=mode: mgv.forward(block, a, b, c, context=launch_cuts.COMPILED, down_mode=_m),
                    x,
                    hyper,
                    inject,
                )
                _assert_bits_equal(want_res, got_res, f"{label} {dtype} M={m} mode={mode} compiled res")

            want_blk = mgv._run_in_context(launch_cuts.COMPILED, lambda a: SparseMoeBlock.__call__(block, a), x)
            got_blk = mgv._run_in_context(
                launch_cuts.COMPILED,
                lambda a: mgv.forward(block, a, context=launch_cuts.COMPILED, down_mode="auto"),
                x,
            )
            _assert_bits_equal(want_blk, got_blk, f"{label} {dtype} M={m} compiled no-res")

        # Eager plain ar_decode parity at M=1.
        x1 = (mx.random.normal((1, 1, 2048), key=mx.random.key(seed + 999)) * 2.0).astype(dtype)
        mx.eval(x1)
        with attention_phase("ar_decode"):
            want_m1 = SparseMoeBlock.__call__(block, x1)
            got_m1 = mgv.forward(block, x1, context=launch_cuts.EAGER_PLAIN, down_mode="auto")
        _assert_bits_equal(want_m1, got_m1, f"{label} {dtype} M=1 eager ar_decode")
    finally:
        del layer, block
        mx.clear_cache()


def test_gpu_mixed_uniform_and_asymmetric_layers_no_cache_collision() -> None:
    """Install uniform 4b/g64 alongside asymmetric 4b/g64+8b/g64 and Qwen4 E=256."""
    _require_gpu()
    uniform_p = mgv.GroupedMoePacking(routed_bits=4, routed_group=64, shared_bits=8, shared_group=64)
    asym_p = mgv.GroupedMoePacking(
        routed_bits=4,
        routed_group=64,
        shared_bits=8,
        shared_group=64,
        routed_down_bits=8,
        routed_down_group=64,
    )
    l_uni = _synthetic_layer(uniform_p, seed=42001, num_experts=128, dtype=mx.float16)
    l_asym = _synthetic_layer(asym_p, seed=42002, num_experts=256, dtype=mx.float16)
    l_fn = _synthetic_layer(
        mgv.GroupedMoePacking(
            routed_bits=4,
            routed_group=32,
            shared_bits=8,
            shared_group=64,
            routed_down_bits=8,
            routed_down_group=64,
        ),
        seed=42003,
        hidden=2560,
        inter=640,
        shared_inter=640,
        num_experts=64,
        top_k=10,
        dtype=mx.float16,
    )
    try:
        rep = mgv.install([l_uni, l_asym, l_fn], rows=(1, 4, 16), down_mode="auto")
        assert rep["bound"] == 3
        assert rep["shared_fused"] == 3
        assert rep["declined"] == {}
        assert mgv.packing_of(l_uni.mlp).eff_routed_down_bits == 4
        assert mgv.packing_of(l_asym.mlp).eff_routed_down_bits == 8
        assert mgv.packing_of(l_fn.mlp).eff_routed_down_bits == 8
    finally:
        del l_uni, l_asym, l_fn
        mx.clear_cache()
