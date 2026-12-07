"""Parity and dual-width install tests for Qwen4-MoE (35B-A3B) Stage-3 kernels."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwiGLU, SwitchGLU

from mtplx import qwen4_m4_stage3 as stage3_mod
from mtplx.kernels import (
    qwen4_m4_route as route_kernel,
)
from mtplx.kernels import (
    qwen4_m4_routed_down as routed_down_kernel,
)
from mtplx.kernels import (
    qwen4_m4_routed_glu as routed_glu_kernel,
)
from mtplx.kernels import (
    qwen4_m4_stage3 as stage3_kernel,
)
from mtplx.models.qwen4_exp import (
    DecoderLayer,
    GatedResidual,
    SparseMoeBlock,
    _FusedGateUpMLP,
    _FusedGateUpSwitchGLU,
)
from mtplx.qwen4_m4_stage3 import (
    _same_bits,
    install_qwen4_m4_stage3,
    is_qwen4_m4_stage3_config,
)

# Qwen4-35B-A3B (qwen4_moe) geometry
QWEN4_MOE_LAYERS = 40
QWEN4_MOE_HIDDEN = 2048
QWEN4_MOE_EXPERTS = 256
QWEN4_MOE_TOP_K = 8
QWEN4_MOE_INTER = 512
QWEN4_MOE_HC = 4
MAX_M1_TG = 256

_DTYPES = (mx.bfloat16, mx.float16)
_ROWS = (3, 4)


def _assert_same_bits(want: mx.array, got: mx.array, label: str = "") -> None:
    ok = _same_bits(want, got)
    mx.eval(ok)
    if not bool(ok.item()):
        diff = mx.max(mx.abs(want.astype(mx.float32) - got.astype(mx.float32)))
        mx.eval(diff)
        raise AssertionError(
            f"{label}: bit mismatch (dtype={want.dtype}/{got.dtype}, "
            f"shape={want.shape}/{got.shape}, max_abs_diff={float(diff.item())})"
        )


def _tg_threads(threadgroup: tuple[int, int, int]) -> int:
    return int(threadgroup[0]) * int(threadgroup[1]) * int(threadgroup[2])


def _qwen4_config(
    *,
    model_type: str = "qwen4_moe",
    nested: bool = False,
    num_hidden_layers: int = 40,
    hidden_size: int = 2048,
    num_experts: int = 256,
    num_experts_per_tok: int = 8,
    moe_intermediate_size: int = 512,
    shared_expert_intermediate_size: int = 512,
    hc_count: int = 4,
    norm_topk_prob: bool = True,
) -> dict:
    text = {
        "model_type": model_type,
        "num_hidden_layers": num_hidden_layers,
        "hidden_size": hidden_size,
        "num_experts": num_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "moe_intermediate_size": moe_intermediate_size,
        "shared_expert_intermediate_size": shared_expert_intermediate_size,
        "hc_count": hc_count,
        "hc_lowrank": 128,
        "full_attention_interval": 4,
        "ple_layer_ids": [1],
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
        "head_dim": 256,
        "num_attention_heads": 16 if hidden_size == 2048 else 24,
        "num_key_value_heads": 2,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ple_embed_dim": hidden_size,
        "norm_topk_prob": norm_topk_prob,
    }
    if nested:
        return {"model_type": model_type, "text_config": text}
    return text


def _make_qlinear(
    out_dim: int,
    in_dim: int,
    *,
    bits: int,
    group_size: int,
    dtype: mx.Dtype,
    scale: float = 0.04,
) -> nn.QuantizedLinear:
    w_fp = (mx.random.normal((out_dim, in_dim)) * scale).astype(dtype)
    w, s, b = mx.quantize(w_fp, group_size=group_size, bits=bits, mode="affine")
    proj = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
    nn.Module.__init__(proj)
    proj.group_size = group_size
    proj.bits = bits
    proj.mode = "affine"
    proj.weight = w
    proj.scales = s
    proj.biases = b
    return proj


def _make_qswitch_linear(
    num_experts: int,
    out_dim: int,
    in_dim: int,
    *,
    bits: int = 4,
    group_size: int = 32,
    dtype: mx.Dtype,
    scale: float = 0.04,
) -> QuantizedSwitchLinear:
    w_fp = (mx.random.normal((num_experts, out_dim, in_dim)) * scale).astype(dtype)
    w, s, b = mx.quantize(w_fp, group_size=group_size, bits=bits, mode="affine")
    proj = QuantizedSwitchLinear.__new__(QuantizedSwitchLinear)
    nn.Module.__init__(proj)
    proj.group_size = group_size
    proj.bits = bits
    proj.mode = "affine"
    proj.weight = w
    proj.scales = s
    proj.biases = b
    return proj


def _make_qwen4_moe_weights(dtype: mx.Dtype, seed: int = 42) -> dict:
    """Build one complete Qwen4-MoE quantized layer weight pack in ``dtype``."""

    mx.random.seed(seed)
    E = QWEN4_MOE_EXPERTS
    H = QWEN4_MOE_HIDDEN
    K = QWEN4_MOE_INTER
    HC = QWEN4_MOE_HC

    gate = _make_qlinear(E, H, bits=8, group_size=64, dtype=dtype, scale=0.05)
    shared_gate = _make_qlinear(1, H, bits=8, group_size=64, dtype=dtype, scale=0.05)

    routed_gu_fp = (mx.random.normal((E, 2 * K, H)) * 0.04).astype(dtype)
    routed_gu_w, routed_gu_s, routed_gu_b = mx.quantize(
        routed_gu_fp, group_size=32, bits=4, mode="affine"
    )
    routed_down = _make_qswitch_linear(
        E, H, K, bits=4, group_size=32, dtype=dtype, scale=0.04
    )

    shared_gu_fp = (mx.random.normal((2 * K, H)) * 0.04).astype(dtype)
    shared_gu_w, shared_gu_s, shared_gu_b = mx.quantize(
        shared_gu_fp, group_size=64, bits=8, mode="affine"
    )
    shared_down = _make_qlinear(H, K, bits=8, group_size=64, dtype=dtype, scale=0.04)

    hc_norm_w = (mx.ones((HC * H,)) + 0.05 * mx.random.normal((HC * H,))).astype(dtype)
    mix_down_w = (mx.random.normal((128, HC * H)) * 0.02).astype(dtype)
    mix_up_w = (mx.random.normal((HC * H, 128)) * 0.02).astype(dtype)
    inject_w = (mx.random.normal((HC, HC * H)) * 0.02).astype(dtype)

    mx.eval(
        gate.weight,
        gate.scales,
        gate.biases,
        shared_gate.weight,
        shared_gate.scales,
        shared_gate.biases,
        routed_gu_w,
        routed_gu_s,
        routed_gu_b,
        routed_down.weight,
        routed_down.scales,
        routed_down.biases,
        shared_gu_w,
        shared_gu_s,
        shared_gu_b,
        shared_down.weight,
        shared_down.scales,
        shared_down.biases,
        hc_norm_w,
        mix_down_w,
        mix_up_w,
        inject_w,
    )
    return {
        "gate": gate,
        "shared_gate": shared_gate,
        "routed_gu": (routed_gu_w, routed_gu_s, routed_gu_b),
        "routed_down": routed_down,
        "shared_gu": (shared_gu_w, shared_gu_s, shared_gu_b),
        "shared_down": shared_down,
        "hc_norm_w": hc_norm_w,
        "mix_down_w": mix_down_w,
        "mix_up_w": mix_up_w,
        "inject_w": inject_w,
    }


def _make_moe_block(pack: dict) -> SparseMoeBlock:
    block = SparseMoeBlock.__new__(SparseMoeBlock)
    nn.Module.__init__(block)
    block.num_experts = QWEN4_MOE_EXPERTS
    block.top_k = QWEN4_MOE_TOP_K
    block.norm_topk_prob = True
    block.sharding_group = None
    block.gate = pack["gate"]
    block.shared_expert_gate = pack["shared_gate"]
    rgw, rgs, rgb = pack["routed_gu"]
    block.switch_mlp = _FusedGateUpSwitchGLU(
        pack["routed_down"], rgw, rgs, rgb, 32, 4, "affine"
    )
    sgw, sgs, sgb = pack["shared_gu"]
    block.shared_expert = _FusedGateUpMLP(
        pack["shared_down"], sgw, sgs, sgb, 64, 8, "affine"
    )
    return block


def _make_gated_residual(pack: dict) -> GatedResidual:
    gr = GatedResidual.__new__(GatedResidual)
    nn.Module.__init__(gr)
    gr.hc_count = QWEN4_MOE_HC
    gr.hidden_size = QWEN4_MOE_HIDDEN
    norm = nn.RMSNorm(QWEN4_MOE_HC * QWEN4_MOE_HIDDEN, eps=1e-6)
    norm.weight = pack["hc_norm_w"]
    gr.hc_norm = norm
    mix_down = nn.Linear(QWEN4_MOE_HC * QWEN4_MOE_HIDDEN, 128, bias=False)
    mix_down.weight = pack["mix_down_w"]
    gr.input_mix_weight_down = mix_down
    mix_up = nn.Linear(128, QWEN4_MOE_HC * QWEN4_MOE_HIDDEN, bias=False)
    mix_up.weight = pack["mix_up_w"]
    gr.input_mix_weight_up = mix_up
    inject = nn.Linear(QWEN4_MOE_HC * QWEN4_MOE_HIDDEN, QWEN4_MOE_HC, bias=False)
    inject.weight = pack["inject_w"]
    gr.block_inject_weight = inject
    return gr


def _make_decoder_layer(pack: dict, *, is_linear: bool = True) -> DecoderLayer:
    layer = DecoderLayer.__new__(DecoderLayer)
    nn.Module.__init__(layer)
    layer.is_linear = is_linear
    layer.attn_hyper_connection = _make_gated_residual(pack)
    layer.mlp_hyper_connection = _make_gated_residual(pack)
    layer.mlp = _make_moe_block(pack)
    if is_linear:
        layer.linear_attn = lambda mixed, ssm_mask, cache: (
            mixed * mx.array(0.25, dtype=mixed.dtype)
        )
    else:
        layer.self_attn = lambda mixed, cache: mixed * mx.array(0.25, dtype=mixed.dtype)
    return layer


def _make_synthetic_40l_runtime(dtype: mx.Dtype) -> SimpleNamespace:
    pack = _make_qwen4_moe_weights(
        dtype=dtype, seed=101 if dtype == mx.bfloat16 else 202
    )
    layers = [
        _make_decoder_layer(pack, is_linear=((i + 1) % 4 != 0))
        for i in range(QWEN4_MOE_LAYERS)
    ]
    args = SimpleNamespace(
        num_hidden_layers=QWEN4_MOE_LAYERS,
        hidden_size=QWEN4_MOE_HIDDEN,
        num_experts=QWEN4_MOE_EXPERTS,
        num_experts_per_tok=QWEN4_MOE_TOP_K,
        moe_intermediate_size=QWEN4_MOE_INTER,
        shared_expert_intermediate_size=QWEN4_MOE_INTER,
        hc_count=QWEN4_MOE_HC,
    )
    text_model = SimpleNamespace(
        args=args,
        model=SimpleNamespace(layers=layers),
    )
    return SimpleNamespace(model=SimpleNamespace(language_model=text_model))


def _metal_order_reference(
    block: SparseMoeBlock,
    x: mx.array,
    *,
    rows: int,
    top_k: int,
    dtype: mx.Dtype,
) -> tuple[mx.array, mx.array, mx.array]:
    """Reference routing with explicit stable-ascending Metal sort order."""

    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    expert_ids = mx.argsort(gates, axis=-1)[..., -top_k:].astype(mx.uint32)
    route_scores = mx.take_along_axis(gates, expert_ids, axis=-1)
    route_scores = route_scores / route_scores.sum(axis=-1, keepdims=True)
    shared_factor = mx.sigmoid(block.shared_expert_gate(x)).reshape(rows)
    return (
        expert_ids.reshape(rows, top_k),
        route_scores.reshape(rows, top_k).astype(dtype),
        shared_factor.astype(dtype),
    )


def _reference_stage3_combine(
    routed_down: mx.array,
    shared_down: mx.array,
    route_scores: mx.array,
    shared_factor: mx.array,
    *,
    dtype: mx.Dtype,
) -> mx.array:
    """Exact sequential slot-order combine for TOP_K=8."""

    top_k = int(routed_down.shape[1])
    assert top_k == 8
    acc = (
        routed_down[:, 0, :].astype(mx.float32)
        * route_scores[:, 0:1].astype(mx.float32)
    ).astype(dtype)
    for slot in range(1, top_k):
        prod = (
            routed_down[:, slot, :].astype(mx.float32)
            * route_scores[:, slot : slot + 1].astype(mx.float32)
        ).astype(dtype)
        acc = (prod.astype(mx.float32) + acc.astype(mx.float32)).astype(dtype)
    gated_shared = (
        shared_factor[:, None].astype(mx.float32) * shared_down.astype(mx.float32)
    ).astype(dtype)
    return (acc.astype(mx.float32) + gated_shared.astype(mx.float32)).astype(dtype)


# ---------------------------------------------------------------------------
# 1. Config gate: is_qwen4_m4_stage3_config
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nested", [False, True])
def test_is_qwen4_m4_stage3_config_accepts_flash_next_and_qwen4_moe(
    nested: bool,
) -> None:
    flash_next = _qwen4_config(
        model_type="qwen4_exp",
        nested=nested,
        num_hidden_layers=48,
        hidden_size=2560,
        num_experts=512,
        num_experts_per_tok=10,
        moe_intermediate_size=640,
        shared_expert_intermediate_size=640,
        hc_count=4,
    )
    qwen4_moe = _qwen4_config(
        model_type="qwen4_moe",
        nested=nested,
        num_hidden_layers=40,
        hidden_size=2048,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        hc_count=4,
    )
    assert is_qwen4_m4_stage3_config(flash_next) is True
    assert is_qwen4_m4_stage3_config(qwen4_moe) is True


@pytest.mark.parametrize(
    "override",
    [
        {"model_type": "qwen3_moe"},
        {"num_experts": 192},
        {"num_experts": 0},
        {"num_experts_per_tok": 6},
        {"num_experts_per_tok": 12},
        {"hidden_size": 1536},
        {"moe_intermediate_size": 500, "shared_expert_intermediate_size": 500},
        {"shared_expert_intermediate_size": 256},
        {"hc_count": 2},
        {"hc_count": True},
        {"norm_topk_prob": False},
    ],
)
def test_is_qwen4_m4_stage3_config_rejects_invalid_geometries(
    override: dict,
) -> None:
    cfg = _qwen4_config()
    cfg.update(override)
    assert is_qwen4_m4_stage3_config(cfg) is False
    assert is_qwen4_m4_stage3_config(None) is False
    assert is_qwen4_m4_stage3_config({}) is False


# ---------------------------------------------------------------------------
# 2. qwen4_m4_route K1+K2 parity, rows=3 clamping, ties, shared logits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows", _ROWS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("vec_lanes", (1, 4))
def test_qwen4_moe_route_k1_k2_parity(
    rows: int, dtype: mx.Dtype, vec_lanes: int
) -> None:
    _, logits_tg = route_kernel.logits_geometry(
        vec_lanes, num_experts=QWEN4_MOE_EXPERTS
    )
    _, tail_tg = route_kernel.tail_geometry(rows=rows, num_experts=QWEN4_MOE_EXPERTS)
    assert _tg_threads(logits_tg) <= MAX_M1_TG
    assert _tg_threads(tail_tg) <= MAX_M1_TG

    pack = _make_qwen4_moe_weights(dtype=dtype, seed=11 + rows + vec_lanes)
    block = _make_moe_block(pack)
    mx.random.seed(99 + rows)
    x = (mx.random.normal((1, rows, QWEN4_MOE_HIDDEN)) * 0.8).astype(dtype)

    route_kernel.check_contract(
        block,
        index=0,
        hidden=QWEN4_MOE_HIDDEN,
        num_experts=QWEN4_MOE_EXPERTS,
        top_k=QWEN4_MOE_TOP_K,
        dtype=dtype,
    )
    route_kernel.check_input(
        x.reshape(rows, QWEN4_MOE_HIDDEN),
        rows=rows,
        hidden=QWEN4_MOE_HIDDEN,
        dtype=dtype,
    )
    fn = route_kernel.bind(
        vec_lanes=vec_lanes,
        rows=rows,
        hidden=QWEN4_MOE_HIDDEN,
        num_experts=QWEN4_MOE_EXPERTS,
        top_k=QWEN4_MOE_TOP_K,
        dtype=dtype,
    )
    got = fn(
        x.reshape(rows, QWEN4_MOE_HIDDEN),
        block.gate.weight,
        block.gate.scales,
        block.gate.biases,
        block.shared_expert_gate.weight,
        block.shared_expert_gate.scales,
        block.shared_expert_gate.biases,
    )
    ref_stock = route_kernel.stock_route(
        block, x, rows=rows, top_k=QWEN4_MOE_TOP_K, dtype=dtype
    )
    ref_metal = _metal_order_reference(
        block, x, rows=rows, top_k=QWEN4_MOE_TOP_K, dtype=dtype
    )

    for name, want_s, want_m, actual in zip(
        ("expert_ids", "route_scores", "shared_factor"),
        ref_stock,
        ref_metal,
        got,
        strict=True,
    ):
        _assert_same_bits(want_s, actual, f"route stock {name}")
        _assert_same_bits(want_m, actual, f"route metal {name}")


@pytest.mark.parametrize("dtype", _DTYPES)
def test_qwen4_moe_route_rows3_clamping_matches_prefix_of_rows4(
    dtype: mx.Dtype,
) -> None:
    """rows=3 clamps lane 3 in K1 without perturbing rows 0..2."""

    pack = _make_qwen4_moe_weights(dtype=dtype, seed=31)
    block = _make_moe_block(pack)
    mx.random.seed(32)
    x4 = (mx.random.normal((4, QWEN4_MOE_HIDDEN)) * 0.9).astype(dtype)
    x3 = x4[:3]

    for vec_lanes in (1, 4):
        fn3 = route_kernel.bind(
            vec_lanes=vec_lanes,
            rows=3,
            hidden=QWEN4_MOE_HIDDEN,
            num_experts=QWEN4_MOE_EXPERTS,
            top_k=QWEN4_MOE_TOP_K,
            dtype=dtype,
        )
        fn4 = route_kernel.bind(
            vec_lanes=vec_lanes,
            rows=4,
            hidden=QWEN4_MOE_HIDDEN,
            num_experts=QWEN4_MOE_EXPERTS,
            top_k=QWEN4_MOE_TOP_K,
            dtype=dtype,
        )
        out3 = fn3(
            x3,
            block.gate.weight,
            block.gate.scales,
            block.gate.biases,
            block.shared_expert_gate.weight,
            block.shared_expert_gate.scales,
            block.shared_expert_gate.biases,
        )
        out4 = fn4(
            x4,
            block.gate.weight,
            block.gate.scales,
            block.gate.biases,
            block.shared_expert_gate.weight,
            block.shared_expert_gate.scales,
            block.shared_expert_gate.biases,
        )
        for name, a, b in zip(
            ("expert_ids", "route_scores", "shared_factor"),
            out3,
            out4,
            strict=True,
        ):
            _assert_same_bits(b[:3], a, f"rows3 clamp vec_lanes={vec_lanes} {name}")


@pytest.mark.parametrize("rows", _ROWS)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_qwen4_moe_route_k2_ties_and_shared_edge_logits(
    rows: int, dtype: mx.Dtype
) -> None:
    """Tie-breaking in route_sort_key and negative/zero shared logits in BF16 and FP16."""

    tail_kernel = route_kernel._tail_kernel(QWEN4_MOE_EXPERTS, QWEN4_MOE_TOP_K, dtype)
    tail_grid, tail_tg = route_kernel.tail_geometry(
        rows=rows, num_experts=QWEN4_MOE_EXPERTS
    )
    assert _tg_threads(tail_tg) <= MAX_M1_TG

    logits_np = np.zeros((rows, QWEN4_MOE_EXPERTS), dtype=np.float32)
    # Row 0: all equal -> highest 8 indices (248..255) in ascending order
    logits_np[0, :] = 1.0
    # Row 1: 4 strictly largest + 10-wide tie straddling top-8 boundary
    logits_np[1, :4] = 5.0
    logits_np[1, 80:90] = 2.0
    # Row 2: negative logits with ties across negative values
    logits_np[2, :] = -4.0
    logits_np[2, 50:62] = -1.0
    if rows == 4:
        # Row 3: mixed +/-0.0 and large spread
        logits_np[3, :] = -0.0
        logits_np[3, 120:132] = 0.0

    # Cover negative, -0.0, +0.0, and positive shared logits
    shared_vals = np.array([-6.0, -0.0, 0.0, 4.5][:rows], dtype=np.float32)
    logits = mx.array(logits_np).astype(dtype)
    shared_logits = mx.array(shared_vals).astype(dtype)

    ids_got, scores_got, shared_got = tail_kernel(
        inputs=[logits, shared_logits],
        grid=tail_grid,
        threadgroup=tail_tg,
        output_shapes=[
            (rows, QWEN4_MOE_TOP_K),
            (rows, QWEN4_MOE_TOP_K),
            (rows,),
        ],
        output_dtypes=[mx.uint32, dtype, dtype],
    )

    gates = mx.softmax(logits, axis=-1, precise=True)
    ids_want = mx.argsort(gates, axis=-1)[..., -QWEN4_MOE_TOP_K:].astype(mx.uint32)
    scores_want = mx.take_along_axis(gates, ids_want, axis=-1)
    scores_want = (scores_want / scores_want.sum(axis=-1, keepdims=True)).astype(dtype)
    shared_want = mx.sigmoid(shared_logits).astype(dtype)

    _assert_same_bits(ids_want, ids_got, f"K2 ties ids rows={rows} {dtype}")
    _assert_same_bits(scores_want, scores_got, f"K2 ties scores rows={rows} {dtype}")
    _assert_same_bits(
        shared_want, shared_got, f"K2 shared edge logits rows={rows} {dtype}"
    )
    # Explicit tie assertions on row 0 and row 1
    assert np.array_equal(np.asarray(ids_got[0]), np.arange(248, 256, dtype=np.uint32))
    assert list(np.asarray(ids_got[1, :4])) == [86, 87, 88, 89]


# ---------------------------------------------------------------------------
# 3. qwen4_m4_routed_glu parity vs stock SwitchGLU at q4/g32
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows", _ROWS)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_qwen4_moe_routed_glu_parity(rows: int, dtype: mx.Dtype) -> None:
    _, tg = routed_glu_kernel.launch_geometry(
        rows=rows, top_k=QWEN4_MOE_TOP_K, intermediate=QWEN4_MOE_INTER
    )
    assert _tg_threads(tg) <= MAX_M1_TG

    pack = _make_qwen4_moe_weights(dtype=dtype, seed=41 + rows)
    block = _make_moe_block(pack)
    mx.random.seed(45 + rows)
    x = (mx.random.normal((1, rows, QWEN4_MOE_HIDDEN)) * 0.7).astype(dtype)
    expert_ids = mx.random.randint(
        0, QWEN4_MOE_EXPERTS, (rows, QWEN4_MOE_TOP_K), dtype=mx.uint32
    )

    routed_gate, routed_up = block.switch_mlp._gu(
        mx.expand_dims(x, (-2, -3)),
        expert_ids.reshape(1, rows, QWEN4_MOE_TOP_K),
        sorted_indices=False,
    )
    want = (nn.silu(routed_gate) * routed_up).reshape(
        rows, QWEN4_MOE_TOP_K, QWEN4_MOE_INTER
    )

    fn = routed_glu_kernel.bind(
        rows=rows,
        top_k=QWEN4_MOE_TOP_K,
        hidden=QWEN4_MOE_HIDDEN,
        intermediate=QWEN4_MOE_INTER,
        dtype=dtype,
    )
    got = fn(
        x.reshape(rows, QWEN4_MOE_HIDDEN),
        block.switch_mlp.gu_weight,
        block.switch_mlp.gu_scales,
        block.switch_mlp.gu_biases,
        expert_ids,
    )
    _assert_same_bits(want, got, f"routed_glu rows={rows} {dtype}")


# ---------------------------------------------------------------------------
# 4. qwen4_m4_routed_down parity (2-dispatch + 1-dispatch sg in (4, 8))
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows", _ROWS)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_qwen4_moe_routed_down_two_dispatch_and_parallel_parity(
    rows: int, dtype: mx.Dtype
) -> None:
    # Verify VALUES_PER_THREAD=16 at K=512 (matches MLX qmv_fast) and 8 at K=640
    assert (
        "constant constexpr uint VALUES_PER_THREAD = 16;"
        in routed_down_kernel.source(
            rows=rows,
            top_k=QWEN4_MOE_TOP_K,
            k_inter=QWEN4_MOE_INTER,
            hidden=QWEN4_MOE_HIDDEN,
            dtype=dtype,
        )
    )
    assert (
        "constant constexpr uint VALUES_PER_THREAD = 8;" in routed_down_kernel.source()
    )

    _, tg2 = routed_down_kernel.launch_geometry(rows=rows, hidden=QWEN4_MOE_HIDDEN)
    assert _tg_threads(tg2) <= MAX_M1_TG

    mx.random.seed(60 + rows)
    down = _make_qswitch_linear(
        QWEN4_MOE_EXPERTS,
        QWEN4_MOE_HIDDEN,
        QWEN4_MOE_INTER,
        bits=4,
        group_size=32,
        dtype=dtype,
        scale=0.05,
    )
    routed_h = (
        mx.random.normal((rows, QWEN4_MOE_TOP_K, QWEN4_MOE_INTER)) * 0.7
    ).astype(dtype)
    expert_ids = mx.random.randint(
        0, QWEN4_MOE_EXPERTS, (rows, QWEN4_MOE_TOP_K), dtype=mx.uint32
    )
    route_scores = mx.softmax(
        mx.random.normal((rows, QWEN4_MOE_TOP_K)), axis=-1
    ).astype(dtype)
    shared_down = (mx.random.normal((rows, QWEN4_MOE_HIDDEN)) * 0.5).astype(dtype)
    shared_factor = mx.sigmoid(mx.random.normal((rows,))).astype(dtype)
    hyper = (mx.random.normal((1, rows, QWEN4_MOE_HC * QWEN4_MOE_HIDDEN)) * 0.5).astype(
        dtype
    )
    inject = (mx.random.normal((1, rows, QWEN4_MOE_HC)) * 0.3).astype(dtype)

    stock_down = down(
        routed_h[:, :, None, :],
        expert_ids,
        sorted_indices=False,
    ).squeeze(-2)
    s3 = stage3_kernel.bind(
        rows=rows,
        hidden=QWEN4_MOE_HIDDEN,
        top_k=QWEN4_MOE_TOP_K,
        dtype=dtype,
    )
    want_2 = s3(stock_down, shared_down, route_scores, shared_factor)
    want_res = hyper + (
        want_2.reshape(1, rows, 1, QWEN4_MOE_HIDDEN) * inject[..., :, None]
    ).reshape(*hyper.shape)

    fn_2 = routed_down_kernel.bind(
        rows=rows,
        top_k=QWEN4_MOE_TOP_K,
        k_inter=QWEN4_MOE_INTER,
        hidden=QWEN4_MOE_HIDDEN,
        dtype=dtype,
    )
    got_2 = fn_2(
        routed_h,
        down.weight,
        down.scales,
        down.biases,
        expert_ids,
        route_scores,
        shared_down,
        shared_factor,
    )
    _assert_same_bits(want_2, got_2, f"routed_down 2-dispatch rows={rows} {dtype}")

    for sg in (4, 8):
        _, tg_p = routed_down_kernel.parallel_launch_geometry(
            rows=rows,
            hidden=QWEN4_MOE_HIDDEN,
            top_k=QWEN4_MOE_TOP_K,
            parallel_simdgroups=sg,
        )
        assert _tg_threads(tg_p) <= MAX_M1_TG
        fn_1 = routed_down_kernel.bind_residual_tail(
            rows=rows,
            top_k=QWEN4_MOE_TOP_K,
            k_inter=QWEN4_MOE_INTER,
            hidden=QWEN4_MOE_HIDDEN,
            hc=QWEN4_MOE_HC,
            parallel_simdgroups=sg,
            dtype=dtype,
        )
        got_1 = fn_1(
            routed_h,
            down.weight,
            down.scales,
            down.biases,
            expert_ids,
            route_scores,
            shared_down,
            shared_factor,
            hyper,
            inject,
        )
        _assert_same_bits(
            want_res, got_1, f"routed_down 1-dispatch sg={sg} rows={rows} {dtype}"
        )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("sg", (4, 8))
def test_qwen4_moe_routed_down_zero_dropped_slots(dtype: mx.Dtype, sg: int) -> None:
    """Assert every single slot 0..7 contributes (zero dropped slots)."""

    rows = 3
    w_fp = mx.zeros((QWEN4_MOE_EXPERTS, QWEN4_MOE_HIDDEN, QWEN4_MOE_INTER), dtype=dtype)
    # Give experts 0..7 distinct powers of 2 in column 0 so any dropped slot is obvious
    w_np = np.zeros(
        (QWEN4_MOE_EXPERTS, QWEN4_MOE_HIDDEN, QWEN4_MOE_INTER), dtype=np.float32
    )
    for slot in range(QWEN4_MOE_TOP_K):
        w_np[slot, :, 0] = float(2**slot)
    w_fp = mx.array(w_np).astype(dtype)
    w, s, b = mx.quantize(w_fp, group_size=32, bits=4, mode="affine")

    routed_h = mx.zeros((rows, QWEN4_MOE_TOP_K, QWEN4_MOE_INTER), dtype=dtype)
    h_np = np.zeros((rows, QWEN4_MOE_TOP_K, QWEN4_MOE_INTER), dtype=np.float32)
    h_np[:, :, 0] = 1.0
    routed_h = mx.array(h_np).astype(dtype)
    expert_ids = mx.tile(
        mx.arange(QWEN4_MOE_TOP_K, dtype=mx.uint32)[None, :], (rows, 1)
    )
    route_scores = mx.ones((rows, QWEN4_MOE_TOP_K), dtype=dtype)
    shared_down = mx.zeros((rows, QWEN4_MOE_HIDDEN), dtype=dtype)
    shared_factor = mx.zeros((rows,), dtype=dtype)
    hyper = mx.zeros((1, rows, QWEN4_MOE_HC * QWEN4_MOE_HIDDEN), dtype=dtype)
    inject = mx.ones((1, rows, QWEN4_MOE_HC), dtype=dtype)

    fn_1 = routed_down_kernel.bind_residual_tail(
        rows=rows,
        top_k=QWEN4_MOE_TOP_K,
        k_inter=QWEN4_MOE_INTER,
        hidden=QWEN4_MOE_HIDDEN,
        hc=QWEN4_MOE_HC,
        parallel_simdgroups=sg,
        dtype=dtype,
    )
    got = fn_1(
        routed_h,
        w,
        s,
        b,
        expert_ids,
        route_scores,
        shared_down,
        shared_factor,
        hyper,
        inject,
    )
    mx.eval(got)
    expected_sum = float(sum(2**slot for slot in range(QWEN4_MOE_TOP_K)))  # 255.0
    assert float(got[0, 0, 0].item()) == expected_sum


# ---------------------------------------------------------------------------
# 5. qwen4_m4_stage3 combine tail and combine residual tail at TOP_K=8
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows", _ROWS)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_qwen4_moe_stage3_combine_and_residual_tail_parity(
    rows: int, dtype: mx.Dtype
) -> None:
    _, tg = stage3_kernel.launch_geometry(rows=rows, hidden=QWEN4_MOE_HIDDEN)
    _, tg_res = stage3_kernel.residual_launch_geometry(
        rows=rows, hidden=QWEN4_MOE_HIDDEN
    )
    assert _tg_threads(tg) <= MAX_M1_TG
    assert _tg_threads(tg_res) <= MAX_M1_TG

    mx.random.seed(80 + rows)
    routed_down = (
        mx.random.normal((rows, QWEN4_MOE_TOP_K, QWEN4_MOE_HIDDEN)) * 0.5
    ).astype(dtype)
    shared_down = (mx.random.normal((rows, QWEN4_MOE_HIDDEN)) * 0.5).astype(dtype)
    route_scores = mx.softmax(
        mx.random.normal((rows, QWEN4_MOE_TOP_K)), axis=-1
    ).astype(dtype)
    shared_factor = mx.sigmoid(mx.random.normal((rows,))).astype(dtype)
    hyper = (mx.random.normal((1, rows, QWEN4_MOE_HC * QWEN4_MOE_HIDDEN)) * 0.5).astype(
        dtype
    )
    inject = (mx.random.normal((1, rows, QWEN4_MOE_HC)) * 0.3).astype(dtype)

    want_combine = _reference_stage3_combine(
        routed_down, shared_down, route_scores, shared_factor, dtype=dtype
    )
    want_residual = (
        hyper.astype(mx.float32)
        + (
            want_combine.reshape(1, rows, 1, QWEN4_MOE_HIDDEN).astype(mx.float32)
            * inject[..., :, None].astype(mx.float32)
        )
        .astype(dtype)
        .astype(mx.float32)
        .reshape(*hyper.shape)
    ).astype(dtype)

    combine_fn = stage3_kernel.bind(
        rows=rows,
        hidden=QWEN4_MOE_HIDDEN,
        top_k=QWEN4_MOE_TOP_K,
        dtype=dtype,
    )
    got_combine = combine_fn(routed_down, shared_down, route_scores, shared_factor)
    _assert_same_bits(want_combine, got_combine, f"stage3 combine rows={rows} {dtype}")

    res_fn = stage3_kernel.bind_residual_tail(
        rows=rows,
        hidden=QWEN4_MOE_HIDDEN,
        top_k=QWEN4_MOE_TOP_K,
        hc=QWEN4_MOE_HC,
        dtype=dtype,
    )
    got_residual = res_fn(
        routed_down,
        shared_down,
        route_scores,
        shared_factor,
        hyper,
        inject,
    )
    _assert_same_bits(
        want_residual,
        got_residual,
        f"stage3 residual tail rows={rows} {dtype}",
    )


# ---------------------------------------------------------------------------
# 6. End-to-end 40-layer synthetic qwen4_moe install with rows_set=(3, 4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", _DTYPES)
def test_qwen4_moe_40l_dual_width_install_and_dispatch(
    monkeypatch, dtype: mx.Dtype
) -> None:
    """End-to-end install_qwen4_m4_stage3(rows_set=(3, 4)) on 40L qwen4_moe."""

    stage3_mod.reset_qwen4_route_kernel_cache()
    monkeypatch.setenv("MTPLX_QWEN4_ROUTE_KERNEL", "1")
    monkeypatch.setenv("MTPLX_QWEN4_ROUTE_KERNEL_VEC_LANES", "4")
    try:
        runtime = _make_synthetic_40l_runtime(dtype=dtype)
        report = install_qwen4_m4_stage3(
            runtime,
            routed_down_reduce_enabled=True,
            routed_down_residual_tail_enabled=True,
            routed_glu_enabled=True,
            rows_set=(3, 4),
        )
    finally:
        stage3_mod.reset_qwen4_route_kernel_cache()

    assert report["installed"] is True
    assert report["layers"] == QWEN4_MOE_LAYERS
    assert report["rows_set"] == (3, 4)
    assert report["hidden_size"] == QWEN4_MOE_HIDDEN
    assert report["num_experts"] == QWEN4_MOE_EXPERTS
    assert report["top_k"] == QWEN4_MOE_TOP_K
    assert report["intermediate_size"] == QWEN4_MOE_INTER
    assert report["dtype"] == str(dtype)
    assert report["paired_routed_glu"] is True
    assert report["paired_routed_glu_layers"] == QWEN4_MOE_LAYERS
    assert report["route_kernel"]["installed"] is True
    assert report["route_kernel"]["layers"] == QWEN4_MOE_LAYERS
    assert report["max_abs_diff"] == 0.0

    layers = runtime.model.language_model.model.layers
    assert len(layers) == QWEN4_MOE_LAYERS
    layer0 = layers[0]
    assert type(layer0) is stage3_mod._M4PairedRoutedGluResidualTailDecoderLayer
    assert set(layer0._mtplx_stage3_by_rows.keys()) == {3, 4}
    # Verify _mtplx_stage3_by_rows does not pollute Module children/state
    assert "_mtplx_stage3_by_rows" not in layer0.children()
    assert "_mtplx_stage3_by_rows" not in layer0.state

    # Track dispatch: M=1 and M=16 must hit stock DecoderLayer.__call__;
    # M=3 must hit D2 fused; M=4 must hit D3 fused.
    hits: list[tuple[str, int]] = []
    orig_stock_call = DecoderLayer.__call__
    orig_fused_forward = stage3_mod._m4_paired_routed_glu_residual_tail_layer_forward

    def _spy_stock(self, hidden, *, input_ids, ssm_mask, cache):
        rows = int(hidden.size // hidden.shape[-1])
        hits.append(("stock", rows))
        return orig_stock_call(
            self, hidden, input_ids=input_ids, ssm_mask=ssm_mask, cache=cache
        )

    def _spy_fused(layer, hidden, **kwargs):
        rows = int(hidden.size // hidden.shape[-1])
        hits.append(("fused", rows))
        return orig_fused_forward(layer, hidden, **kwargs)

    monkeypatch.setattr(DecoderLayer, "__call__", _spy_stock)
    monkeypatch.setattr(
        stage3_mod,
        "_m4_paired_routed_glu_residual_tail_layer_forward",
        _spy_fused,
    )

    for m in (1, 3, 4, 16):
        hidden = (
            mx.sin(
                mx.arange(m * QWEN4_MOE_HC * QWEN4_MOE_HIDDEN, dtype=mx.float32)
                * 0.0005
            )
            .reshape(1, m, QWEN4_MOE_HC * QWEN4_MOE_HIDDEN)
            .astype(dtype)
        )
        out = layer0(hidden, input_ids=None, ssm_mask=None, cache=None)
        mx.eval(out)
        assert out.shape == (1, m, QWEN4_MOE_HC * QWEN4_MOE_HIDDEN)
        assert out.dtype == dtype
        assert bool(mx.all(mx.isfinite(out)).item())

        if m in (3, 4):
            # Verify fused output matches stock DecoderLayer closely (and exact
            # vs retained stage3 combine + residual tail).
            stock_out = orig_stock_call(
                layer0, hidden, input_ids=None, ssm_mask=None, cache=None
            )
            diff = mx.max(mx.abs(out.astype(mx.float32) - stock_out.astype(mx.float32)))
            mx.eval(diff)
            assert float(diff.item()) <= 0.001953125

    assert hits == [
        ("stock", 1),
        ("fused", 3),
        ("fused", 4),
        ("stock", 16),
    ]


@pytest.mark.parametrize("dtype", _DTYPES)
def test_qwen4_moe_block_modes_dual_width_dispatch(
    monkeypatch, dtype: mx.Dtype
) -> None:
    """Verify block-level stage3 and routed-down-reduce modes with rows_set=(3, 4)."""

    stage3_mod.reset_qwen4_route_kernel_cache()
    monkeypatch.setenv("MTPLX_QWEN4_ROUTE_KERNEL", "0")
    for rd_enabled in (False, True):
        runtime = _make_synthetic_40l_runtime(dtype=dtype)
        # Use 2 layers for quick block-mode verification
        runtime.model.language_model.model.layers = (
            runtime.model.language_model.model.layers[:2]
        )
        report = install_qwen4_m4_stage3(
            runtime,
            routed_down_reduce_enabled=rd_enabled,
            routed_down_residual_tail_enabled=False,
            routed_glu_enabled=False,
            rows_set=(3, 4),
        )
        assert report["installed"] is True
        assert report["rows_set"] == (3, 4)
        block = runtime.model.language_model.model.layers[0].mlp
        assert set(block._mtplx_stage3_by_rows.keys()) == {3, 4}
        assert "_mtplx_stage3_by_rows" not in block.children()

        for m in (1, 3, 4, 16):
            x = (
                mx.sin(mx.arange(m * QWEN4_MOE_HIDDEN, dtype=mx.float32) * 0.001)
                .reshape(1, m, QWEN4_MOE_HIDDEN)
                .astype(dtype)
            )
            got = block(x)
            want = SparseMoeBlock.__call__(block, x)
            diff = mx.max(mx.abs(got.astype(mx.float32) - want.astype(mx.float32)))
            mx.eval(diff)
            assert got.shape == (1, m, QWEN4_MOE_HIDDEN)
            assert got.dtype == dtype
            assert float(diff.item()) <= 0.001953125


# ---------------------------------------------------------------------------
# 7. Installed serve lane vs the STOCK block, bit for bit (review M4)
# ---------------------------------------------------------------------------


def _stock_split_switch_glu(block: SparseMoeBlock) -> SwitchGLU:
    """mlx_lm's stock SwitchGLU (split gate/up gather_qmm) on the same pack."""

    sw = block.switch_mlp
    k = QWEN4_MOE_INTER

    def _proj(w, s, b) -> QuantizedSwitchLinear:
        proj = QuantizedSwitchLinear.__new__(QuantizedSwitchLinear)
        nn.Module.__init__(proj)
        proj.group_size, proj.bits, proj.mode = sw.group_size, sw.bits, sw.mode
        proj.weight, proj.scales, proj.biases = w, s, b
        return proj

    glu = SwitchGLU.__new__(SwitchGLU)
    nn.Module.__init__(glu)
    glu.activation = SwiGLU()
    glu.gate_proj = _proj(sw.gu_weight[:, :k], sw.gu_scales[:, :k], sw.gu_biases[:, :k])
    glu.up_proj = _proj(sw.gu_weight[:, k:], sw.gu_scales[:, k:], sw.gu_biases[:, k:])
    glu.down_proj = sw.down_proj
    return glu


def _stock_moe_forward(block: SparseMoeBlock, x: mx.array, switch) -> mx.array:
    """mlx_lm Qwen3NextSparseMoeBlock.__call__, op for op (stock combine)."""

    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    k = block.top_k
    inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if block.norm_topk_prob:
        scores = scores / scores.sum(axis=-1, keepdims=True)
    y = switch(x, inds)
    y = (y * scores[..., None]).sum(axis=-2)
    shared_y = mx.sigmoid(block.shared_expert_gate(x)) * block.shared_expert(x)
    return y + shared_y


@pytest.mark.parametrize("rows", _ROWS)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_qwen4_moe_installed_serve_lane_bit_equal_to_stock_block(
    monkeypatch, rows: int, dtype: mx.Dtype
) -> None:
    """The install self-check with the residual tail on compares against the
    retained kernel path, so its max_abs_diff 0.0 says nothing about stock MLX.
    This compares the lane exactly as serve installs it (routed down reduce +
    residual tail + paired routed GLU + route kernel) with the stock block:
    stock gather_qmm SwitchGLU, stock combine, stock residual add."""

    monkeypatch.setenv("MTPLX_QWEN4_ROUTE_KERNEL", "1")
    stage3_mod.reset_qwen4_route_kernel_cache()
    try:
        pack = _make_qwen4_moe_weights(dtype=dtype, seed=500 + rows)
        layer = _make_decoder_layer(pack, is_linear=True)
        args = SimpleNamespace(
            num_hidden_layers=1,
            hidden_size=QWEN4_MOE_HIDDEN,
            num_experts=QWEN4_MOE_EXPERTS,
            num_experts_per_tok=QWEN4_MOE_TOP_K,
            moe_intermediate_size=QWEN4_MOE_INTER,
            shared_expert_intermediate_size=QWEN4_MOE_INTER,
            hc_count=QWEN4_MOE_HC,
        )
        runtime = SimpleNamespace(
            model=SimpleNamespace(
                language_model=SimpleNamespace(
                    args=args, model=SimpleNamespace(layers=[layer])
                )
            )
        )
        report = install_qwen4_m4_stage3(
            runtime,
            routed_down_reduce_enabled=True,
            routed_down_residual_tail_enabled=True,
            routed_glu_enabled=True,
            rows_set=(3, 4),
        )
    finally:
        stage3_mod.reset_qwen4_route_kernel_cache()
    assert report["installed"] is True
    assert report["route_kernel"]["installed"] is True
    assert type(layer) is stage3_mod._M4PairedRoutedGluResidualTailDecoderLayer

    block = layer.mlp
    assert type(block) is SparseMoeBlock
    stock_switch = _stock_split_switch_glu(block)
    lane = layer._mtplx_stage3_by_rows[rows].__kwdefaults__

    mx.random.seed(900 + rows)
    x = mx.random.normal((1, rows, QWEN4_MOE_HIDDEN)).astype(dtype)
    hyper = mx.random.normal((1, rows, QWEN4_MOE_HC * QWEN4_MOE_HIDDEN)).astype(dtype)
    inject = (2.0 * mx.sigmoid(mx.random.normal((1, rows, QWEN4_MOE_HC)))).astype(
        dtype
    )

    # MoE + residual tail alone, on the same (x, hyper, inject).
    got = stage3_mod._m4_paired_routed_glu_residual_tail_forward(
        block,
        x,
        lane["_glu"],
        lane["_rd"],
        hyper,
        inject,
        route=lane["_route"],
        rows=rows,
        top_k=QWEN4_MOE_TOP_K,
        hidden=QWEN4_MOE_HIDDEN,
        act_dtype=dtype,
    )
    stock_out = _stock_moe_forward(block, x, stock_switch)
    want = hyper + (stock_out[..., None, :] * inject[..., :, None]).reshape(
        *hyper.shape
    )
    mx.eval(got, want)
    assert mx.array_equal(got, want).item()
    _assert_same_bits(want, got, f"serve lane vs stock rows={rows} {dtype}")

    # Whole decoder layer, as the server dispatches it at this width, against
    # the stock DecoderLayer with the stock SwitchGLU in place.
    hidden = mx.random.normal((1, rows, QWEN4_MOE_HC * QWEN4_MOE_HIDDEN)).astype(dtype)
    got_layer = layer(hidden, input_ids=None, ssm_mask=None, cache=None)
    fused_switch = block.switch_mlp
    block.switch_mlp = stock_switch
    try:
        want_layer = DecoderLayer.__call__(
            layer, hidden, input_ids=None, ssm_mask=None, cache=None
        )
    finally:
        block.switch_mlp = fused_switch
    mx.eval(got_layer, want_layer)
    assert mx.array_equal(got_layer, want_layer).item()
    _assert_same_bits(want_layer, got_layer, f"serve layer vs stock rows={rows} {dtype}")
