"""The expert-lane kernels at Bare Speed's packing, bit for bit with the stock products.

Bare Speed packs its routed experts at 4 bits, group 64, and its shared expert
and the shared expert's gate at 4 bits, group 64, beside an 8-bit group-64
router (``mtplx.kernels.expert_packing.BARE_SPEED``).  Before these kernels
the expert lane served Optimized Speed's packing only (routed group 32,
shared 8-bit), so Bare Speed ran the stock block: about 16 more launches a
layer in the verify forward.  Every kernel here is checked against the
library's own product at the same packing; Optimized Speed's cases run beside
them so a change that moves either shows here.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from mtplx.kernels import expert_packing as packing_module
from mtplx.kernels import qwen4_m4_route as route_kernel
from mtplx.kernels import qwen4_m4_routed_down as down_kernel
from mtplx.kernels import qwen4_m4_routed_glu as glu_kernel

gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")

HIDDEN = 2560
INTERMEDIATE = 640
TOP_K = 10


def _same_bits(a: mx.array, b: mx.array) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    view = {2: mx.uint16, 4: mx.uint32}.get(a.dtype.size)
    if view is None:
        return bool(mx.array_equal(a, b).item())
    return bool(mx.array_equal(mx.view(a, view), mx.view(b, view)).item())


def _quantized(rows: int, cols: int, *, bits: int, group: int, seed: int, scale: float = 0.05):
    dense = mx.random.normal((rows, cols), key=mx.random.key(seed)) * scale
    weight, scales, biases = mx.quantize(dense, group_size=group, bits=bits)
    return weight, scales.astype(mx.bfloat16), biases.astype(mx.bfloat16)


def _experts(experts: int, rows: int, cols: int, *, group: int, seed: int):
    weight, scales, biases = _quantized(experts * rows, cols, bits=4, group=group, seed=seed)
    return (
        weight.reshape(experts, rows, -1),
        scales.reshape(experts, rows, -1),
        biases.reshape(experts, rows, -1),
    )


# ---------------------------------------------------------------------------
# What the kernels are built for, and the sources Optimized Speed runs.
# ---------------------------------------------------------------------------


def test_the_two_shipped_packings_are_served():
    assert packing_module.supported(packing_module.OPTIMIZED_SPEED)
    assert packing_module.supported(packing_module.BARE_SPEED)
    assert packing_module.suffix(packing_module.OPTIMIZED_SPEED) == ""
    assert packing_module.suffix(packing_module.BARE_SPEED) == "_g64_s4"
    assert not packing_module.supported(packing_module.ExpertPacking(128, 4))
    assert not packing_module.supported(packing_module.ExpertPacking(64, 6))


def test_optimized_speeds_sources_and_names_are_the_shipped_ones():
    # The group-32 / 8-bit sources are the shipped text plus the stream-load
    # helper snippet; only the group-size line or the 4-bit decode differs in
    # the other packings.
    from mtplx.kernels.moe_persistent_m27 import (
        stream_load_metal_header,
        stream_weight_hint_enabled,
    )

    def _with_stream_helper(raw_header: str, enabled: bool) -> str:
        return raw_header.replace(
            "    using namespace metal;\n",
            "    using namespace metal;\n" + stream_load_metal_header(enabled),
            1,
        )

    default_hint = stream_weight_hint_enabled()
    assert glu_kernel.header(32) == _with_stream_helper(glu_kernel._HEADER, default_hint)
    assert down_kernel.header(32) == _with_stream_helper(down_kernel._HEADER, default_hint)
    assert route_kernel.logits_body(8) == route_kernel._LOGITS_SOURCE
    assert glu_kernel.kernel_name(32) == "mtplx_qwen4_m4_paired_routed_glu"
    assert route_kernel.logits_kernel_name(8) == "mtplx_qwen4_m4_route_logits"
    for hint in (False, True):
        glu32 = glu_kernel.header(32, stream_hint=hint)
        down32 = down_kernel.header(32, stream_hint=hint)
        assert glu32 == _with_stream_helper(glu_kernel._HEADER, hint)
        assert down32 == _with_stream_helper(down_kernel._HEADER, hint)
        g64 = glu_kernel.header(64, stream_hint=hint)
        assert g64.replace("GROUP_SIZE = 64;", "GROUP_SIZE = 32;") == glu32
        d64 = down_kernel.header(64, stream_hint=hint)
        assert d64.replace("GROUP_SIZE = 64;", "GROUP_SIZE = 32;") == down32
    with pytest.raises(ValueError):
        glu_kernel.header(128)
    with pytest.raises(ValueError):
        route_kernel.logits_body(6)


# ---------------------------------------------------------------------------
# Routed experts at group 64.
# ---------------------------------------------------------------------------


@gpu
@pytest.mark.parametrize("group", [32, 64])
@pytest.mark.parametrize("seed,scale", [(1, 1.0), (2, 0.05), (3, 12.0)])
def test_paired_routed_glu_equals_the_library_product(group, seed, scale):
    experts = 4
    weights, scales, biases = _experts(experts, 2 * INTERMEDIATE, HIDDEN, group=group, seed=seed)
    value = (mx.random.normal((1, 4, HIDDEN), key=mx.random.key(seed + 50)) * scale).astype(mx.bfloat16)
    expert_ids = mx.random.randint(0, experts, (1, 4, TOP_K), key=mx.random.key(seed + 60)).astype(mx.uint32)
    gu = mx.gather_qmm(
        mx.expand_dims(value, (-2, -3)),
        weights,
        scales,
        biases,
        rhs_indices=expert_ids,
        transpose=True,
        group_size=group,
        bits=4,
        mode="affine",
        sorted_indices=False,
    )
    gate, up = mx.split(gu, 2, axis=-1)
    want = (nn.silu(gate) * up).reshape(4, TOP_K, INTERMEDIATE)
    got = glu_kernel.bind(group)(value.reshape(4, HIDDEN), weights, scales, biases, expert_ids.reshape(4, TOP_K))
    mx.eval(want, got)
    assert _same_bits(want, got)


@gpu
@pytest.mark.parametrize("group", [32, 64])
@pytest.mark.parametrize("seed,scale", [(4, 1.0), (5, 0.1), (6, 9.0)])
def test_routed_down_residual_tail_equals_the_library_product_and_the_stock_combine(group, seed, scale):
    from mtplx.kernels.qwen4_m4_stage3 import bind as bind_combine

    experts = 4
    weights, scales, biases = _experts(experts, HIDDEN, INTERMEDIATE, group=group, seed=seed)
    keys = mx.random.split(mx.random.key(seed + 70), 6)
    routed_h = (mx.random.normal((4, TOP_K, INTERMEDIATE), key=keys[0]) * scale).astype(mx.bfloat16)
    expert_ids = mx.random.randint(0, experts, (4, TOP_K), key=keys[1]).astype(mx.uint32)
    scores = mx.softmax(mx.random.normal((4, TOP_K), key=keys[2]), axis=-1).astype(mx.bfloat16)
    shared_down = (mx.random.normal((4, HIDDEN), key=keys[3]) * scale).astype(mx.bfloat16)
    shared_factor = mx.sigmoid(mx.random.normal((4,), key=keys[4])).astype(mx.bfloat16)
    hyper = mx.random.normal((1, 4, 4 * HIDDEN), key=keys[5]).astype(mx.bfloat16)
    inject = mx.sigmoid(mx.arange(16, dtype=mx.float32) * 0.0625).reshape(1, 4, 4).astype(mx.bfloat16)

    # The stock form: the library's routed down product, the shipped combine
    # (the block's bf16 reduction order) and the hyper residual write.
    routed_down = mx.gather_qmm(
        routed_h.reshape(4, TOP_K, 1, INTERMEDIATE),
        weights,
        scales,
        biases,
        rhs_indices=expert_ids.reshape(4, TOP_K),
        transpose=True,
        group_size=group,
        bits=4,
        mode="affine",
        sorted_indices=False,
    ).reshape(4, TOP_K, HIDDEN)
    block_out = bind_combine()(routed_down, shared_down, scores, shared_factor).reshape(1, 4, HIDDEN)
    want = hyper + (block_out[..., None, :] * inject[..., :, None]).reshape(*hyper.shape)
    tail = down_kernel.bind_residual_tail(group)
    got = tail(routed_h, weights, scales, biases, expert_ids, scores, shared_down, shared_factor, hyper, inject)
    two = down_kernel.bind_residual_tail_two_dispatch(group)(
        routed_h, weights, scales, biases, expert_ids, scores, shared_down, shared_factor, hyper, inject
    )
    mx.eval(want, got, two)
    assert _same_bits(want, got)
    assert _same_bits(want, two)


# ---------------------------------------------------------------------------
# The routing head with Bare Speed's 4-bit shared-expert gate folded in.
# ---------------------------------------------------------------------------


def _route_block(shared_gate_bits: int, seed: int):
    def linear(out_dims, bits, s):
        mx.random.seed(s)
        layer = nn.QuantizedLinear(HIDDEN, out_dims, bias=False, group_size=64, bits=bits)
        layer.scales = layer.scales.astype(mx.bfloat16)
        layer.biases = layer.biases.astype(mx.bfloat16)
        return layer

    return SimpleNamespace(
        num_experts=route_kernel.NUM_EXPERTS,
        top_k=TOP_K,
        norm_topk_prob=True,
        gate=linear(route_kernel.NUM_EXPERTS, 8, seed),
        shared_expert_gate=linear(1, shared_gate_bits, seed + 1),
    )


def test_the_route_contract_takes_a_4_bit_shared_gate_and_refuses_others():
    route_kernel.check_contract(_route_block(4, 3), index=0)
    route_kernel.check_contract(_route_block(8, 3), index=0)
    block = _route_block(4, 3)
    block.shared_expert_gate.bits = 6
    with pytest.raises(ValueError, match="shared_expert_gate bits"):
        route_kernel.check_contract(block, index=1)


@gpu
@pytest.mark.parametrize("shared_gate_bits", [8, 4])
@pytest.mark.parametrize("vec_lanes", route_kernel.VEC_LANES_CHOICES)
@pytest.mark.parametrize("seed,scale", [(21, 1.0), (22, 0.02), (23, 40.0)])
def test_route_kernel_equals_the_stock_routing_head(shared_gate_bits, vec_lanes, seed, scale):
    block = _route_block(shared_gate_bits, seed)
    x = (mx.random.normal((1, 4, HIDDEN), key=mx.random.key(seed + 5)) * scale).astype(mx.bfloat16)
    want = route_kernel.stock_route(block, x)
    got = route_kernel.bind(vec_lanes=vec_lanes, shared_gate_bits=shared_gate_bits)(
        x.reshape(4, HIDDEN),
        block.gate.weight,
        block.gate.scales,
        block.gate.biases,
        block.shared_expert_gate.weight,
        block.shared_expert_gate.scales,
        block.shared_expert_gate.biases,
    )
    mx.eval(*want, *got)
    for name, left, right in zip(("expert ids", "route scores", "shared factor"), want, got):
        assert _same_bits(left, right), name


# ---------------------------------------------------------------------------
# The shared expert inside the router-logits and routed-down launches
# (launch cut moe_shared), and the one-row joined launch (moe_one_row).
# ---------------------------------------------------------------------------


@gpu
@pytest.mark.parametrize(
    "packing",
    [
        packing_module.OPTIMIZED_SPEED,
        packing_module.BARE_SPEED,
        packing_module.ExpertPacking(32, 4),  # Bare Speed's draft head
        packing_module.ExpertPacking(64, 8),
    ],
    ids=lambda p: f"g{p.routed_group}_s{p.shared_bits}",
)
def test_shared_expert_kernels_equal_the_seven_launch_form(packing):
    from mtplx.kernels import moe_shared

    assert moe_shared._random_pack_cases(packing) is None


def test_shared_sources_change_only_the_decode_at_4_bits():
    from mtplx.kernels import moe_shared

    assert moe_shared.pair_source(8) == moe_shared._PAIR_SOURCE
    assert moe_shared.shared_pass(8) == moe_shared._SHARED_PASS
    assert moe_shared.down_edits(8) == moe_shared._DOWN_EDITS
    four = moe_shared.pair_source(4)
    assert "(wc[i] & 0x0f)" not in four  # the routed decode is not touched
    assert "gate_sc4[0] * (gate_wc[i] & 0x0f)" in four and "(SK / 2)" in four
    assert "d_sc4[1] * (d_wc[i] & 0xf0)" in moe_shared.shared_pass(4)


@gpu
def test_the_joined_one_row_launch_is_proven_with_an_8_bit_router_beside_a_4_bit_shared_expert():
    from mtplx.kernels import moe_rows

    assert moe_rows._joined_probe() is None


def test_the_joined_launch_takes_bare_speeds_router_and_refuses_other_mixes():
    from mtplx.kernels import moe_rows

    class Pack(SimpleNamespace):
        def __contains__(self, name):
            return False

    def block(router, shared):
        gate = Pack(group_size=router[0], bits=router[1], mode="affine", weight=mx.zeros((512, 4), dtype=mx.uint32))
        sgate = Pack(group_size=shared[0], bits=shared[1], mode="affine", weight=mx.zeros((1, 4), dtype=mx.uint32))
        sexp = Pack(group_size=shared[0], bits=shared[1], mode="affine", gu_weight=mx.zeros((1280, 4), dtype=mx.uint32))
        return SimpleNamespace(gate=gate, shared_expert_gate=sgate, shared_expert=sexp)

    assert moe_rows._joined_reason(block((64, 8), (64, 8))) is None
    assert moe_rows._joined_reason(block((64, 8), (64, 4))) is None
    assert "differ in quantization" in moe_rows._joined_reason(block((64, 4), (64, 8)))
    assert "differ in quantization" in moe_rows._joined_reason(block((32, 8), (64, 4)))


# ---------------------------------------------------------------------------
# The stage-3 contracts.
# ---------------------------------------------------------------------------


def _contract_block(monkeypatch, packing):
    from mtplx import qwen4_m4_stage3 as stage3_module

    class Routed:
        pass

    class Shared:
        pass

    monkeypatch.setattr(stage3_module, "SparseMoeBlock", SimpleNamespace)
    monkeypatch.setattr(stage3_module, "_FusedGateUpSwitchGLU", Routed)
    monkeypatch.setattr(stage3_module, "_FusedGateUpMLP", Shared)

    def spec(shape, dtype):
        return SimpleNamespace(shape=tuple(shape), dtype=dtype)

    def projection(bits, group, weight_shape, groups_shape):
        return SimpleNamespace(
            bits=bits, group_size=group, mode="affine",
            weight=spec(weight_shape, mx.uint32),
            scales=spec(groups_shape, mx.bfloat16),
            biases=spec(groups_shape, mx.bfloat16),
        )

    rg, sb = packing
    routed = Routed()
    routed.bits, routed.group_size, routed.mode = 4, rg, "affine"
    routed.gu_weight = spec((512, 1280, 320), mx.uint32)
    routed.gu_scales = spec((512, 1280, 2560 // rg), mx.bfloat16)
    routed.gu_biases = spec((512, 1280, 2560 // rg), mx.bfloat16)
    routed.down_proj = projection(4, rg, (512, 2560, 80), (512, 2560, 640 // rg))
    shared = Shared()
    shared.bits, shared.group_size, shared.mode = sb, 64, "affine"
    shared.gu_weight = spec((1280, 2560 * sb // 32), mx.uint32)
    shared.gu_scales = spec((1280, 40), mx.bfloat16)
    shared.gu_biases = spec((1280, 40), mx.bfloat16)
    shared.down_proj = projection(sb, 64, (2560, 640 * sb // 32), (2560, 10))
    return SimpleNamespace(
        num_experts=512, top_k=10, norm_topk_prob=True, sharding_group=None,
        gate=projection(8, 64, (512, 640), (512, 40)),
        shared_expert_gate=projection(sb, 64, (1, 2560 * sb // 32), (1, 40)),
        switch_mlp=routed, shared_expert=shared,
    )


@pytest.mark.parametrize(
    "packing", [packing_module.OPTIMIZED_SPEED, packing_module.BARE_SPEED, packing_module.ExpertPacking(32, 4)]
)
def test_the_stage3_contract_returns_the_blocks_packing(monkeypatch, packing):
    from mtplx import qwen4_m4_stage3 as stage3_module

    assert stage3_module._validate_block_contract(_contract_block(monkeypatch, packing), index=3) == packing


def test_the_stage3_contract_refuses_a_shared_pack_of_the_other_width(monkeypatch):
    from mtplx import qwen4_m4_stage3 as stage3_module

    block = _contract_block(monkeypatch, packing_module.BARE_SPEED)
    block.shared_expert.down_proj.bits = 8
    with pytest.raises(ValueError, match="shared down mismatch"):
        stage3_module._validate_block_contract(block, index=5)
    block = _contract_block(monkeypatch, packing_module.BARE_SPEED)
    block.shared_expert_gate.bits = 8
    with pytest.raises(ValueError, match="shared gate mismatch"):
        stage3_module._validate_block_contract(block, index=6)
