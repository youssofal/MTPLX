"""Class-A bit-exact expert-lane tests for Qwen4-35B-A3B geometry.

Geometry:
    hidden = 2048, num_experts = 256, top_k = 8,
    inter = 512, shared_inter = 512, hc_count = 4, dtype = bfloat16.

Covers BOTH shipped packings on tiny synthetic tensors (ZERO real model loads):
- Optimized Speed: routed Q4/g32, router Q8/g64, shared Q8/g64
- Bare Speed:      routed Q4/g64, router Q8/g64, shared Q4/g64
- Draft head mix:  routed Q4/g32, router Q8/g64, shared Q4/g64

Proves bit-exact Class-A parity against MLX's stock chain for:
- ``mtplx/kernels/qwen4_m4_stage3.py`` (combine tail + fast q4 routed-down)
- ``mtplx/kernels/moe_shared.py`` (4-launch verify expert lane)
- ``mtplx/kernels/moe_rows.py`` (``moe_one_row``, ``moe_draft_row``, M=1..7)
- ``mtplx/qwen4_m4_stage3.py`` (full construction validation, self-checks, and bind)
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.switch_layers import QuantizedSwitchLinear

from mtplx import qwen4_m4_stage3 as stage3_module
from mtplx.attention_context import attention_phase
from mtplx.kernels import expert_packing as packing_module
from mtplx.kernels import launch_cuts
from mtplx.kernels import moe_rows
from mtplx.kernels import moe_shared
from mtplx.kernels import qwen4_m4_stage3 as stage3_kernel
from mtplx.kernels.expert_block import products as eb_products
from mtplx.kernels.expert_block.geometry import Packing as EbPacking, Product as EbProduct
from mtplx.models.qwen4_exp import (
    DecoderLayer,
    SparseMoeBlock,
    _FusedGateUpMLP,
    _FusedGateUpSwitchGLU,
    _hyper_residual_write,
)

gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")

H_35B = 2048
E_35B = 256
K_35B = 8
I_35B = 512
SI_35B = 512
HC_35B = 4

GEOM_35B = moe_shared.MoeGeometry(
    hidden=H_35B,
    num_experts=E_35B,
    top_k=K_35B,
    inter=I_35B,
    shared_inter=SI_35B,
    hc_count=HC_35B,
)


def _fast_qpack(key, shape_prefix: tuple[int, ...], cols: int, *, bits: int, group: int, spread: float, dtype=mx.bfloat16):
    """Build an affine quantized pack directly in uint32/bf16 (no fp32 dense temporary)."""

    k1, k2, k3 = mx.random.split(key, 3)
    words_per_row = cols * bits // 32
    groups_per_row = cols // group
    weights = mx.random.randint(
        -(2**31), 2**31 - 1, (*shape_prefix, words_per_row), dtype=mx.int32, key=k1
    ).view(mx.uint32)
    span = spread * (0.7 + 0.6 * mx.random.uniform(shape=(*shape_prefix, groups_per_row), key=k2))
    scales = (2.0 * span / float((1 << bits) - 1)).astype(dtype)
    biases = (-span * (0.9 + 0.2 * mx.random.uniform(shape=(*shape_prefix, groups_per_row), key=k3))).astype(dtype)
    mx.eval(weights, scales, biases)
    return weights, scales, biases


def _qlinear(key, out_dims: int, in_dims: int, *, bits: int, group: int, spread: float = 0.05, dtype=mx.bfloat16):
    w, s, b = _fast_qpack(key, (out_dims,), in_dims, bits=bits, group=group, spread=spread, dtype=dtype)
    proj = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
    nn.Module.__init__(proj)
    proj.weight = w
    proj.scales = s
    proj.biases = b
    proj.group_size = int(group)
    proj.bits = int(bits)
    proj.mode = "affine"
    return proj


def _qswitch_linear(
    key, num_experts: int, out_dims: int, in_dims: int, *, bits: int = 4, group: int = 32, spread: float = 0.05, dtype=mx.bfloat16
):
    w, s, b = _fast_qpack(key, (num_experts, out_dims), in_dims, bits=bits, group=group, spread=spread, dtype=dtype)
    proj = QuantizedSwitchLinear.__new__(QuantizedSwitchLinear)
    nn.Module.__init__(proj)
    proj.weight = w
    proj.scales = s
    proj.biases = b
    proj.group_size = int(group)
    proj.bits = int(bits)
    proj.mode = "affine"
    return proj


def _synthetic_35b_layer(
    packing: packing_module.ExpertPacking,
    seed: int,
    *,
    dtype=mx.bfloat16,
    hidden: int = H_35B,
    num_experts: int = E_35B,
    top_k: int = K_35B,
    inter: int = I_35B,
    shared_inter: int = SI_35B,
    hc_count: int = HC_35B,
) -> DecoderLayer:
    """Build a real ``DecoderLayer`` with fused-GU ``SparseMoeBlock`` at Qwen4-35B-A3B geometry."""

    rg, sb = int(packing.routed_group), int(packing.shared_bits)
    keys = mx.random.split(mx.random.key(seed), 6)

    block = SparseMoeBlock.__new__(SparseMoeBlock)
    nn.Module.__init__(block)
    block.num_experts = num_experts
    block.top_k = top_k
    block.norm_topk_prob = True
    block.sharding_group = None

    block.gate = _qlinear(keys[0], num_experts, hidden, bits=8, group=64, spread=0.05, dtype=dtype)
    block.shared_expert_gate = _qlinear(keys[1], 1, hidden, bits=sb, group=64, spread=0.05, dtype=dtype)

    rgu_w, rgu_s, rgu_b = _fast_qpack(
        keys[2], (num_experts, 2 * inter), hidden, bits=4, group=rg, spread=0.04, dtype=dtype
    )
    rdown = _qswitch_linear(keys[3], num_experts, hidden, inter, bits=4, group=rg, spread=0.05, dtype=dtype)
    block.switch_mlp = _FusedGateUpSwitchGLU(rdown, rgu_w, rgu_s, rgu_b, group_size=rg, bits=4, mode="affine")

    sgu_w, sgu_s, sgu_b = _fast_qpack(keys[4], (2 * shared_inter,), hidden, bits=sb, group=64, spread=0.03, dtype=dtype)
    sdown = _qlinear(keys[5], hidden, shared_inter, bits=sb, group=64, spread=0.05, dtype=dtype)
    block.shared_expert = _FusedGateUpMLP(sdown, sgu_w, sgu_s, sgu_b, group_size=64, bits=sb, mode="affine")

    layer = DecoderLayer.__new__(DecoderLayer)
    nn.Module.__init__(layer)
    layer.is_linear = False
    layer.mlp = block
    layer._hc = hc_count
    layer.mlp_hyper_connection = SimpleNamespace(
        hc_count=hc_count,
        hidden_size=hidden,
        hc_norm=SimpleNamespace(weight=mx.ones((hc_count * hidden,), dtype=dtype)),
        block_inject_weight=SimpleNamespace(weight=mx.zeros((hc_count, hc_count * hidden), dtype=dtype)),
    )
    return layer


def _clone_layer_for_install(layer: DecoderLayer) -> DecoderLayer:
    """Shallow-clone a DecoderLayer + SparseMoeBlock sharing the quantized pack arrays."""

    src_block = layer.mlp
    block = SparseMoeBlock.__new__(SparseMoeBlock)
    nn.Module.__init__(block)
    block.num_experts = src_block.num_experts
    block.top_k = src_block.top_k
    block.norm_topk_prob = src_block.norm_topk_prob
    block.sharding_group = src_block.sharding_group
    block.gate = src_block.gate
    block.shared_expert_gate = src_block.shared_expert_gate
    block.switch_mlp = src_block.switch_mlp
    block.shared_expert = src_block.shared_expert

    clone = DecoderLayer.__new__(DecoderLayer)
    nn.Module.__init__(clone)
    clone.is_linear = layer.is_linear
    clone.mlp = block
    clone._hc = layer._hc
    clone.mlp_hyper_connection = layer.mlp_hyper_connection
    return clone


@pytest.fixture(scope="module")
def synth_35b_opt() -> DecoderLayer:
    return _synthetic_35b_layer(packing_module.OPTIMIZED_SPEED, seed=3501)


@pytest.fixture(scope="module")
def synth_35b_bare() -> DecoderLayer:
    return _synthetic_35b_layer(packing_module.BARE_SPEED, seed=3502)


@pytest.fixture(scope="module")
def synth_35b_draft_bare() -> DecoderLayer:
    # Bare Speed draft head: routed Q4/g32 beside shared Q4/g64.
    return _synthetic_35b_layer(packing_module.ExpertPacking(32, 4), seed=3503)


# ---------------------------------------------------------------------------
# 1. Contracts, source generation, and Flash-Next preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "packing",
    [packing_module.OPTIMIZED_SPEED, packing_module.BARE_SPEED, packing_module.ExpertPacking(32, 4)],
    ids=lambda p: f"g{p.routed_group}_s{p.shared_bits}",
)
def test_stage3_contracts_and_validation_accept_qwen4_35b(packing):
    layer = _synthetic_35b_layer(packing, seed=3510 + packing.routed_group + packing.shared_bits)
    assert stage3_module._validate_block_contract(layer.mlp, index=0) == packing
    stage3_module._validate_input_contract(layer, index=0)
    assert stage3_module._validate_residual_tail_contract(layer, index=0) == (HC_35B, H_35B)
    assert stage3_module._block_geometry(layer.mlp) == (H_35B, E_35B, K_35B, I_35B)
    assert stage3_module._block_shared_inter(layer.mlp, I_35B) == SI_35B
    assert moe_shared._contract(layer.mlp) is None
    assert moe_shared.geometry_of(layer.mlp, layer) == GEOM_35B
    assert moe_rows._joined_reason(layer.mlp) is None
    assert moe_rows._joined_down_reason(layer.mlp) is None

    # Verify _contracts helper matches the dynamic shapes.
    contracts = stage3_module._contracts(packing, hidden=H_35B, num_experts=E_35B, inter=I_35B, shared_inter=SI_35B)
    assert contracts["router"][6] == (E_35B, H_35B // 4)
    assert contracts["routed fused GU"][6] == (E_35B, 2 * I_35B, H_35B // 8)
    assert contracts["shared down"][6] == (H_35B, SI_35B * packing.shared_bits // 32)


def test_stage3_contracts_accept_fp16_and_decline_fp32():
    """FP16 35B-A3B packs pass stage3/moe_shared/moe_rows contracts; FP32 is declined."""

    fp16_layer = _synthetic_35b_layer(packing_module.OPTIMIZED_SPEED, seed=4502, dtype=mx.float16)
    assert stage3_module._validate_block_contract(fp16_layer.mlp, index=0) == packing_module.OPTIMIZED_SPEED
    stage3_module._validate_input_contract(fp16_layer, index=0)
    assert stage3_module._validate_residual_tail_contract(fp16_layer, index=0) == (HC_35B, H_35B)
    assert moe_shared._contract(fp16_layer.mlp) is None
    assert moe_rows._joined_reason(fp16_layer.mlp) is None
    assert moe_rows._joined_down_reason(fp16_layer.mlp) is None

    fp32_layer = _synthetic_35b_layer(packing_module.OPTIMIZED_SPEED, seed=4503, dtype=mx.float32)
    reason = moe_shared._contract(fp32_layer.mlp)
    assert reason is not None and "scales dtype" in reason


def test_stage3_contracts_reject_mixed_layer_geometries(synth_35b_opt):
    layer_a = _clone_layer_for_install(synth_35b_opt)
    layer_b = _synthetic_35b_layer(packing_module.OPTIMIZED_SPEED, seed=3519, num_experts=128)
    with pytest.raises(ValueError, match="more than one geometry"):
        stage3_module._build_install_plans(
            (layer_a, layer_b),
            stage3=None,
            routed_down_reduce=None,
            routed_down_residual_tail_enabled=True,
        )


def test_moe_shared_and_moe_rows_sources_keep_flash_next_defaults_and_specialize_35b():
    # Flash-Next defaults stay byte-identical.
    assert moe_shared.pair_source(8) == moe_shared._PAIR_SOURCE
    assert moe_shared.shared_pass(8) == moe_shared._SHARED_PASS
    assert moe_shared.down_edits(8) == moe_shared._DOWN_EDITS
    assert moe_shared.logits_shared_geometry(4) == ((256 * (65 + 80), 1, 1), (256, 1, 1))

    # Qwen4-35B-A3B sources substitute exact dimensions and fast routed-down (k=512).
    for sb in (8, 4):
        lsrc = moe_shared.logits_shared_source(
            sb, hidden=H_35B, num_experts=E_35B, intermediate=SI_35B
        )
        assert "constexpr uint ROUTER_BLOCKS = 33u;" in lsrc
        assert "constexpr int RK = 2048;" in lsrc
        assert "constexpr int RNEXP = 256;" in lsrc
        assert "constexpr int SK = 2048;" in lsrc
        assert "constexpr int SI = 512;" in lsrc
        assert moe_shared.logits_shared_geometry(4, num_experts=E_35B, intermediate=SI_35B) == (
            (256 * (33 + 64), 1, 1),
            (256, 1, 1),
        )
        dsrc = moe_shared.routed_down_shared_source(
            sb, top_k=K_35B, k=I_35B, hidden=H_35B, shared_inter=SI_35B, hc_count=HC_35B
        )
        assert "constexpr uint SHARED_SIMDGROUP = 4u;" in dsrc
        assert "TOP_K / 4" in dsrc
        assert "constexpr int DK = 512;" in dsrc
        assert dsrc.count("threadgroup_barrier(mem_flags::mem_threadgroup);") == 1
        assert "shared_down[index]" not in dsrc

    # Fast routed-down header uses VALUES_PER_THREAD = 16 for K = 512.
    assert stage3_kernel.routed_down_uses_fast(I_35B, H_35B) is True
    assert stage3_kernel.routed_down_uses_fast(640, 2560) is False
    fast_hdr = stage3_kernel.routed_down_header(32, rows=4, top_k=K_35B, k=I_35B, hidden=H_35B)
    assert "constant constexpr uint VALUES_PER_THREAD = 16;" in fast_hdr
    assert "constant constexpr uint K = 512;" in fast_hdr
    assert "constant constexpr uint HIDDEN = 2048;" in fast_hdr
    assert "constant constexpr uint TOP_K = 8;" in fast_hdr

    # One-row shared down uses qmv_fast_impl for shared_inter=512 and qmv_impl for 640.
    assert moe_rows._one_row_shared_down_uses_fast(512, 2048, 8) is True
    assert moe_rows._one_row_shared_down_uses_fast(512, 2048, 4) is True
    assert moe_rows._one_row_shared_down_uses_fast(640, 2560, 8) is False
    assert moe_rows._one_row_shared_down_uses_fast(640, 2560, 4) is False


# ---------------------------------------------------------------------------
# 2. stage3 combine tail + fast routed-down kernels (GPU bit-exact Class A)
# ---------------------------------------------------------------------------


@gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("case", ["random", "neg_zero"])
def test_stage3_combine_and_residual_tail_bit_exact_35b(dtype, case):
    keys = mx.random.split(mx.random.key(3520), 6)
    if case == "neg_zero":
        rd = mx.full((4, K_35B, H_35B), -0.0, dtype=dtype)
        sc = mx.ones((4, K_35B), dtype=dtype)
        sd = mx.zeros((4, H_35B), dtype=dtype)
        sf = mx.ones((4,), dtype=dtype)
    else:
        rd = (mx.random.normal((4, K_35B, H_35B), key=keys[0]) * 3.0).astype(dtype)
        sc = mx.softmax(mx.random.normal((4, K_35B), key=keys[1]), axis=-1).astype(dtype)
        sd = (mx.random.normal((4, H_35B), key=keys[2]) * 2.0).astype(dtype)
        sf = mx.sigmoid(mx.random.normal((4,), key=keys[3])).astype(dtype)
    hyper = mx.random.normal((1, 4, HC_35B * H_35B), key=keys[4]).astype(dtype)
    inject = mx.random.normal((1, 4, HC_35B), key=keys[5]).astype(dtype)

    stock = (rd * sc[..., None]).sum(axis=-2) + sf[:, None] * sd
    got = stage3_kernel.bind(rows=4, hidden=H_35B, top_k=K_35B)(rd, sd, sc, sf)
    want_res = _hyper_residual_write(hyper, stock.reshape(1, 4, H_35B), inject)
    got_res = stage3_kernel.bind_residual_tail(rows=4, hidden=H_35B, top_k=K_35B, hc_count=HC_35B)(
        rd, sd, sc, sf, hyper, inject
    )
    mx.eval(stock, got, want_res, got_res)
    assert launch_cuts.bits_equal(stock, got)
    assert launch_cuts.bits_equal(want_res, got_res)


@gpu
@pytest.mark.parametrize("group", [32, 64])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
def test_stage3_fast_routed_down_bit_exact_35b_normal_and_sharp(group, dtype):
    experts = 8
    keys = mx.random.split(mx.random.key(3530 + group), 7)
    w, s, b = _fast_qpack(keys[0], (experts, H_35B), I_35B, bits=4, group=group, spread=0.05, dtype=dtype)
    rh = (mx.random.normal((4, K_35B, I_35B), key=keys[1]) * 2.0).astype(dtype)
    eids = mx.random.randint(0, experts, (4, K_35B), key=keys[2]).astype(mx.uint32)
    sc = mx.softmax(mx.random.normal((4, K_35B), key=keys[3]), axis=-1).astype(dtype)
    sd = (mx.random.normal((4, H_35B), key=keys[4]) * 2.0).astype(dtype)
    sf = mx.sigmoid(mx.random.normal((4,), key=keys[5])).astype(dtype)
    hyper = mx.random.normal((1, 4, HC_35B * H_35B), key=keys[6]).astype(dtype)
    inject = mx.random.normal((1, 4, HC_35B), key=keys[6]).astype(dtype)

    # Also build sharp rows (cancelling pairs expose any reduction-order mismatch!).
    prod = EbProduct(I_35B, H_35B, EbPacking(group, 4))
    sharp0 = eb_products.sharp_rows((w, s, b), prod, dtype, 4, 3539, [int(eids[r, 0].item()) for r in range(4)])
    rh_sharp = mx.concatenate([sharp0[:, None, :], rh[:, 1:, :]], axis=1)

    reduce_fn = stage3_kernel.bind_routed_down_reduce(group, rows=4, top_k=K_35B, k=I_35B, hidden=H_35B)
    res_fn = stage3_kernel.bind_routed_down_residual_tail(
        group, rows=4, top_k=K_35B, k=I_35B, hidden=H_35B, hc_count=HC_35B
    )
    for label, x_rh in (("normal", rh), ("sharp", rh_sharp)):
        stock_rd = mx.gather_qmm(
            x_rh.reshape(4, K_35B, 1, I_35B),
            w, s, b,
            rhs_indices=eids,
            transpose=True,
            group_size=group,
            bits=4,
            mode="affine",
            sorted_indices=False,
        ).reshape(4, K_35B, H_35B)
        stock_out = (stock_rd * sc[..., None]).sum(axis=-2) + sf[:, None] * sd
        stock_res = _hyper_residual_write(hyper, stock_out.reshape(1, 4, H_35B), inject)
        got_out = reduce_fn(x_rh, w, s, b, eids, sc, sd, sf)
        got_res = res_fn(x_rh, w, s, b, eids, sc, sd, sf, hyper, inject)
        mx.eval(stock_out, got_out, stock_res, got_res)
        assert launch_cuts.bits_equal(stock_out, got_out), f"reduce {label} g{group} {dtype}"
        assert launch_cuts.bits_equal(stock_res, got_res), f"residual {label} g{group} {dtype}"


# ---------------------------------------------------------------------------
# 3. moe_shared & moe_rows kernel-level GPU Class-A parity at 35B-A3B
# ---------------------------------------------------------------------------


@gpu
@pytest.mark.parametrize(
    "packing",
    [
        packing_module.OPTIMIZED_SPEED,
        packing_module.BARE_SPEED,
        packing_module.ExpertPacking(32, 4),
        packing_module.ExpertPacking(64, 8),
    ],
    ids=lambda p: f"g{p.routed_group}_s{p.shared_bits}",
)
def test_moe_shared_random_packs_bit_exact_qwen4_35b(packing):
    why = moe_shared._random_pack_cases(packing, geom=GEOM_35B)
    assert why is None, why


@gpu
def test_moe_shared_route_shared_row_permutation_invariance_35b():
    keys = mx.random.split(mx.random.key(3540), 5)
    x = (mx.random.normal((4, H_35B), key=keys[0]) * 2.0).astype(mx.bfloat16)
    router = _fast_qpack(keys[1], (E_35B,), H_35B, bits=8, group=64, spread=0.05)
    gate = _fast_qpack(keys[2], (1,), H_35B, bits=4, group=64, spread=0.05)
    gu = _fast_qpack(keys[3], (2 * SI_35B,), H_35B, bits=4, group=64, spread=0.03)
    table = moe_shared.silu_table(True)
    ids, scores, factor, shared_h = moe_shared.route_shared(
        x, router, gate, gu, table, vec_lanes=4, shared_bits=4, top_k=K_35B
    )
    order = mx.array([2, 0, 3, 1])
    ids_p, scores_p, factor_p, shared_h_p = moe_shared.route_shared(
        mx.take(x, order, axis=0), router, gate, gu, table, vec_lanes=4, shared_bits=4, top_k=K_35B
    )
    mx.eval(ids, scores, factor, shared_h, ids_p, scores_p, factor_p, shared_h_p)
    assert launch_cuts.bits_equal(mx.take(ids, order, axis=0), ids_p)
    assert launch_cuts.bits_equal(mx.take(scores, order, axis=0), scores_p)
    assert launch_cuts.bits_equal(mx.take(factor, order, axis=0), factor_p)
    assert launch_cuts.bits_equal(mx.take(shared_h, order, axis=0), shared_h_p)


@gpu
def test_moe_rows_joined_one_row_probe_bit_exact_qwen4_35b():
    why = moe_rows._joined_probe(hidden=H_35B, num_experts=E_35B, shared_inter=SI_35B)
    assert why is None, why


# ---------------------------------------------------------------------------
# 4. Full end-to-end install & Class-A parity (stage3 + moe_shared + moe_rows
#    + moe_one_row + moe_draft_row) on synthetic Qwen4-35B-A3B
# ---------------------------------------------------------------------------


@gpu
@pytest.mark.parametrize(
    "packing_name",
    ["optimized_speed", "bare_speed"],
)
def test_full_expert_lane_install_and_class_a_parity_qwen4_35b(
    monkeypatch, packing_name, synth_35b_opt, synth_35b_bare, synth_35b_draft_bare
):
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    monkeypatch.setenv(stage3_module.QWEN4_ROUTE_KERNEL_ENV, "1")
    monkeypatch.setenv(stage3_module.QWEN4_ROUTE_KERNEL_VEC_LANES_ENV, "4")
    stage3_module.reset_qwen4_route_kernel_cache()
    launch_cuts.reset_for_tests()
    moe_rows.reset_state()

    base_layer = synth_35b_opt if packing_name == "optimized_speed" else synth_35b_bare
    base_draft = synth_35b_opt if packing_name == "optimized_speed" else synth_35b_draft_bare

    layers = [_clone_layer_for_install(base_layer), _clone_layer_for_install(base_layer)]
    mtp_layer = _clone_layer_for_install(base_draft)
    text = SimpleNamespace(
        model=SimpleNamespace(layers=layers),
        mtp=SimpleNamespace(layers=[mtp_layer]),
    )
    runtime = SimpleNamespace(model=text)

    try:
        report = stage3_module.install_qwen4_m4_stage3(
            runtime,
            routed_down_reduce_enabled=True,
            routed_down_residual_tail_enabled=True,
            routed_glu_enabled=True,
        )

        # 1. stage3 + route kernel
        assert report["installed"] is True
        assert report["layers"] == 2
        assert report["max_abs_diff"] == 0.0
        assert report["route_kernel"]["installed"] is True
        assert all(type(layer) is stage3_module._M4PairedRoutedGluResidualTailDecoderLayer for layer in layers)

        # 2. moe_shared (4-launch verify lane)
        shared_report = report["moe_shared"]
        assert shared_report["bound"] == 2
        assert shared_report["declined"] == {}
        assert all(moe_shared.serves(layer.mlp) for layer in layers)

        # 3. moe_rows (M=1 joined one-row + M=2,3,5,6,7,8 merged, zero declines)
        rows_report = report["moe_rows"]
        served = rows_report["served"]
        assert rows_report["declined"] == {}
        assert served["1 rows, compiled"] == "joined"
        assert served["1 rows, eager_verify"] == "joined"
        assert served["1 rows, eager_plain"] == "joined"
        for width in (2, 3, 5, 6, 7, 8):
            assert served[f"{width} rows, compiled"] == "merged", (width, served)
            assert served[f"{width} rows, eager_verify"] == "merged", (width, served)

        # 4. moe_draft_row (draft head at M=1 in joined 4-launch form)
        draft_report = report["moe_draft_row"]
        assert draft_report["bound"] is True, draft_report
        assert type(mtp_layer) is stage3_module._DraftRowDecoderLayer
        with attention_phase("unknown"):
            assert moe_rows.draft_form(mtp_layer, 1, mx.bfloat16) == "joined"

        # 5. Direct Class-A bit-exact forward parity vs stock chain:
        #    M=4 (moe_shared), M=1 (moe_one_row joined), M=2,3,5,6,7,8 (moe_rows merged),
        #    and draft M=1 (moe_draft_row).
        bound_layer = layers[0]
        block = bound_layer.mlp

        # M=4 verify lane via moe_shared.forward (compiled + eager_verify)
        for seed, scale in ((4101, 1.0), (4102, 5.0)):
            keys = mx.random.split(mx.random.key(seed), 3)
            x4 = (mx.random.normal((1, 4, H_35B), key=keys[0]) * scale).astype(mx.bfloat16)
            hyp4 = mx.random.normal((1, 4, HC_35B * H_35B), key=keys[1]).astype(mx.bfloat16)
            inj4 = mx.random.normal((1, 4, HC_35B), key=keys[2]).astype(mx.bfloat16)
            for ctx in (launch_cuts.COMPILED, launch_cuts.EAGER_VERIFY):
                want = moe_rows._in_context(ctx, lambda a, b, c: moe_rows._stock(block, a, b, c), x4, hyp4, inj4)
                got = moe_rows._in_context(
                    ctx,
                    lambda a, b, c: stage3_module._m4_paired_routed_glu_residual_tail_forward(
                        block,
                        a,
                        bound_layer._mtplx_m4_routed_glu,
                        bound_layer._mtplx_m4_routed_down_residual_tail,
                        b,
                        c,
                        route=bound_layer._mtplx_m4_route,
                    ),
                    x4,
                    hyp4,
                    inj4,
                )
                assert launch_cuts.bits_equal(want, got), f"M=4 {packing_name} {ctx} seed={seed}"

        # M=1 (joined) and M=2,3,5,6,7,8 (merged) via moe_rows.forward
        for rows, form, contexts in (
            (1, "joined", (launch_cuts.COMPILED, launch_cuts.EAGER_VERIFY, launch_cuts.EAGER_PLAIN)),
            (2, "merged", (launch_cuts.COMPILED, launch_cuts.EAGER_VERIFY)),
            (3, "merged", (launch_cuts.COMPILED, launch_cuts.EAGER_VERIFY)),
            (5, "merged", (launch_cuts.COMPILED, launch_cuts.EAGER_VERIFY)),
            (6, "merged", (launch_cuts.COMPILED, launch_cuts.EAGER_VERIFY)),
            (7, "merged", (launch_cuts.COMPILED, launch_cuts.EAGER_VERIFY)),
            (8, "merged", (launch_cuts.COMPILED, launch_cuts.EAGER_VERIFY)),
        ):
            keys = mx.random.split(mx.random.key(4200 + rows), 3)
            xr = (mx.random.normal((1, rows, H_35B), key=keys[0]) * 2.5).astype(mx.bfloat16)
            hypr = mx.random.normal((1, rows, HC_35B * H_35B), key=keys[1]).astype(mx.bfloat16)
            injr = mx.random.normal((1, rows, HC_35B), key=keys[2]).astype(mx.bfloat16)
            for ctx in contexts:
                want = moe_rows._in_context(ctx, lambda a, b, c: moe_rows._stock(block, a, b, c), xr, hypr, injr)
                got = moe_rows._in_context(
                    ctx, lambda a, b, c: moe_rows.forward(block, a, b, c, ctx, form), xr, hypr, injr
                )
                assert launch_cuts.bits_equal(want, got), f"M={rows} {form} {packing_name} {ctx}"

        # Draft layer at M=1 in attention_phase("unknown")
        keys = mx.random.split(mx.random.key(4301), 3)
        xd = (mx.random.normal((1, 1, H_35B), key=keys[0]) * 2.5).astype(mx.bfloat16)
        hypd = mx.random.normal((1, 1, HC_35B * H_35B), key=keys[1]).astype(mx.bfloat16)
        injd = mx.random.normal((1, 1, HC_35B), key=keys[2]).astype(mx.bfloat16)
        with attention_phase("unknown"):
            want_d = moe_rows._stock(mtp_layer.mlp, xd, hypd, injd)
            got_d = moe_rows.forward(mtp_layer.mlp, xd, hypd, injd, launch_cuts.EAGER_PLAIN, "joined")
            mx.eval(want_d, got_d)
        assert launch_cuts.bits_equal(want_d, got_d), f"draft {packing_name}"
    finally:
        stage3_module.reset_qwen4_route_kernel_cache()
        launch_cuts.reset_for_tests()
        moe_rows.reset_state()


@gpu
@pytest.mark.parametrize("packing_name", ["optimized_speed", "bare_speed"])
@pytest.mark.parametrize(
    "routed_down_reduce_enabled,routed_down_residual_tail_enabled",
    [(False, False), (True, False), (True, True)],
    ids=["combine_only", "reduce_only", "residual_tail_no_glu"],
)
def test_stage3_intermediate_flag_modes_install_and_bind_on_35b(
    monkeypatch,
    packing_name,
    routed_down_reduce_enabled,
    routed_down_residual_tail_enabled,
    synth_35b_opt,
    synth_35b_bare,
):
    monkeypatch.setenv(stage3_module.QWEN4_ROUTE_KERNEL_ENV, "0")
    stage3_module.reset_qwen4_route_kernel_cache()
    base_layer = synth_35b_opt if packing_name == "optimized_speed" else synth_35b_bare
    layer = _clone_layer_for_install(base_layer)
    runtime = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=[layer])))
    try:
        report = stage3_module.install_qwen4_m4_stage3(
            runtime,
            routed_down_reduce_enabled=routed_down_reduce_enabled,
            routed_down_residual_tail_enabled=routed_down_residual_tail_enabled,
            routed_glu_enabled=False,
        )
        assert report["installed"] is True
        assert report["max_abs_diff"] == 0.0
    finally:
        stage3_module.reset_qwen4_route_kernel_cache()


@gpu
@pytest.mark.parametrize("packing_name", ["optimized_speed", "bare_speed"])
def test_bind_qwen4_m4_residual_tail_standalone_35b(packing_name, synth_35b_opt, synth_35b_bare):
    layer = synth_35b_opt if packing_name == "optimized_speed" else synth_35b_bare
    tail = stage3_module.bind_qwen4_m4_residual_tail(layer, index=0)
    keys = mx.random.split(mx.random.key(4401), 3)
    x = (mx.random.normal((1, 4, H_35B), key=keys[0]) * 2.0).astype(mx.bfloat16)
    hyper = mx.random.normal((1, 4, HC_35B * H_35B), key=keys[1]).astype(mx.bfloat16)
    inject = mx.random.normal((1, 4, HC_35B), key=keys[2]).astype(mx.bfloat16)
    want = moe_rows._stock(layer.mlp, x, hyper, inject)
    got = stage3_module._m4_routed_down_residual_tail_forward(layer.mlp, x, tail, hyper, inject)
    mx.eval(want, got)
    assert launch_cuts.bits_equal(want, got)


@gpu
def test_full_install_vec_lanes_1_on_qwen4_35b(monkeypatch, synth_35b_bare):
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    monkeypatch.setenv(stage3_module.QWEN4_ROUTE_KERNEL_ENV, "1")
    monkeypatch.setenv(stage3_module.QWEN4_ROUTE_KERNEL_VEC_LANES_ENV, "1")
    stage3_module.reset_qwen4_route_kernel_cache()
    launch_cuts.reset_for_tests()
    moe_rows.reset_state()

    layer = _clone_layer_for_install(synth_35b_bare)
    runtime = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=[layer])))
    try:
        report = stage3_module.install_qwen4_m4_stage3(
            runtime,
            routed_down_reduce_enabled=True,
            routed_down_residual_tail_enabled=True,
            routed_glu_enabled=True,
        )
        assert report["installed"] is True
        assert report["max_abs_diff"] == 0.0
        assert report["route_kernel"]["vec_lanes"] == 1
        assert report["moe_shared"]["bound"] == 1
        assert report["moe_rows"]["served"]["1 rows, eager_plain"] == "joined"
    finally:
        stage3_module.reset_qwen4_route_kernel_cache()
        launch_cuts.reset_for_tests()
        moe_rows.reset_state()


@gpu
def test_stage3_fp16_install_on_qwen4_35b_binds_stage3_and_cleanly_declines_bf16_cuts(monkeypatch):
    """FP16 Qwen4-35B-A3B binds stage3, route_kernel, moe_shared, and moe_rows bit-exact."""
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    monkeypatch.setenv(stage3_module.QWEN4_ROUTE_KERNEL_ENV, "1")
    monkeypatch.setenv(stage3_module.QWEN4_ROUTE_KERNEL_VEC_LANES_ENV, "4")
    stage3_module.reset_qwen4_route_kernel_cache()
    launch_cuts.reset_for_tests()
    moe_rows.reset_state()

    layer = _synthetic_35b_layer(packing_module.OPTIMIZED_SPEED, seed=4501, dtype=mx.float16)
    runtime = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=[layer])))
    try:
        report = stage3_module.install_qwen4_m4_stage3(
            runtime,
            routed_down_reduce_enabled=True,
            routed_down_residual_tail_enabled=True,
            routed_glu_enabled=True,
        )
        assert report["installed"] is True
        assert report["max_abs_diff"] == 0.0
        assert report["route_kernel"]["installed"] is True
        assert report["moe_shared"]["bound"] == 1
        assert report["moe_shared"]["declined"] == {}
        assert moe_shared.serves(layer.mlp)
        rows_report = report["moe_rows"]
        served = rows_report["served"]
        assert rows_report["declined"] == {}
        assert served["1 rows, compiled"] == "joined"
        assert served["1 rows, eager_verify"] == "joined"
        assert served["1 rows, eager_plain"] == "joined"
        for width in (2, 3, 5, 6, 7, 8):
            assert served[f"{width} rows, compiled"] == "merged", (width, served)
            assert served[f"{width} rows, eager_verify"] == "merged", (width, served)
    finally:
        stage3_module.reset_qwen4_route_kernel_cache()
        launch_cuts.reset_for_tests()
        moe_rows.reset_state()


@gpu
def test_asymmetric_shared_inter_geometry_bit_exact(monkeypatch):
    """Verify decoupled inter=512, shared_inter=1024 geometry binds bit-exact."""

    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    monkeypatch.setenv(stage3_module.QWEN4_ROUTE_KERNEL_ENV, "1")
    monkeypatch.setenv(stage3_module.QWEN4_ROUTE_KERNEL_VEC_LANES_ENV, "4")
    stage3_module.reset_qwen4_route_kernel_cache()
    launch_cuts.reset_for_tests()
    moe_rows.reset_state()

    layer = _synthetic_35b_layer(
        packing_module.BARE_SPEED, seed=4601, inter=512, shared_inter=1024
    )
    runtime = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=[layer])))
    try:
        report = stage3_module.install_qwen4_m4_stage3(
            runtime,
            routed_down_reduce_enabled=True,
            routed_down_residual_tail_enabled=True,
            routed_glu_enabled=True,
        )
        assert report["installed"] is True
        assert report["max_abs_diff"] == 0.0
        assert report["moe_shared"]["bound"] == 1
        assert report["moe_rows"]["served"]["1 rows, compiled"] == "joined"
        assert report["moe_rows"]["served"]["6 rows, compiled"] == "merged"
    finally:
        stage3_module.reset_qwen4_route_kernel_cache()
        launch_cuts.reset_for_tests()
        moe_rows.reset_state()

