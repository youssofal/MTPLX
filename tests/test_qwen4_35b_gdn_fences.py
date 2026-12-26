"""Qwen4-35B-A3B GDN rows/commit parameterization and geometry fences."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from mtplx.attention_context import attention_phase
from mtplx.backends import candidate_shapes, fences
from mtplx.backends.geometry import FLASH_NEXT, Geometry
from mtplx.kernels import gdn_commit, gdn_conv_norm, gdn_out_fused, gdn_rows_fused, gdn_step_fused, hc_prefill, hyper_connection, hyper_connection_v3, launch_cuts
from mtplx.kernels.launch_cuts import COMPILED, EAGER_VERIFY
from mtplx.models.qwen4_exp import GatedDeltaNet, GatedResidual, SigmoidRMSNormGated, TextArgs, _FusedGDNInProj, verify_capture_scope


def qwen4_35b_a3b_config() -> dict:
    """Exact geometry of Qwen/Qwen4-35B-A3B."""

    text = dict(candidate_shapes.FLASH_NEXT_TEXT)
    text.update(
        {
            "model_type": "qwen4_moe_text",
            "dtype": "bfloat16",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "full_attention_interval": 4,
            "layer_types": [
                "linear_attention" if (i + 1) % 4 else "full_attention"
                for i in range(40)
            ],
            "hc_count": 4,
            "hc_lowrank": 256,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "linear_conv_kernel_dim": 4,
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248_320,
            "ple_embed_dim": 2048,
            "ple_layer_ids": [2],
            "output_gate_type": "sigmoid",
        }
    )
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "tie_word_embeddings": False,
        "text_config": text,
    }


@pytest.fixture
def _fresh_fences():
    fences.reset_declines()
    yield
    fences.reset_declines()


@pytest.fixture
def _fresh_cuts(monkeypatch):
    monkeypatch.setenv(launch_cuts.ENV, f"a,+{gdn_rows_fused.CUT},+{gdn_commit.CUT}")
    launch_cuts.reset_for_tests()
    gdn_rows_fused.reset_for_tests()
    gdn_commit.reset_for_tests()
    yield
    launch_cuts.reset_for_tests()
    gdn_rows_fused.reset_for_tests()
    gdn_commit.reset_for_tests()


# ---------------------------------------------------------------------------
# 1. Geometry Fences (CPU-only, zero model loads)
# ---------------------------------------------------------------------------


def test_fences_admit_qwen4_35b_a3b_with_zero_declines(_fresh_fences):
    cfg = qwen4_35b_a3b_config()
    geom = Geometry.from_config(cfg)
    assert geom.width == 2048
    assert geom.streams == 4
    assert geom.stream_rank == 256
    assert geom.recurrent.conv_width == 8192
    assert geom.recurrent.key_width == 2048
    assert geom.recurrent.key_heads == 16
    assert geom.recurrent.value_heads == 32
    assert geom.recurrent.key_dim == 128
    assert geom.recurrent.value_dim == 128
    assert geom.recurrent.conv_kernel == 4
    assert geom.experts is not None
    assert (geom.experts.count, geom.experts.per_token, geom.experts.width, geom.experts.shared_width) == (
        256,
        8,
        512,
        512,
    )

    plan = fences.plan(cfg)
    assert plan is not None
    assert plan.declined == (), [(v.fence.name, v.why_not) for v in plan.declined]
    assert plan.lines() == []
    for fence in (
        fences.FIXED_VERIFY,
        fences.EXPERT_LANE,
        fences.STREAM_KERNELS,
        fences.RECURRENT_KERNELS,
        fences.RECURRENT_OUTPUT_KERNEL,
        fences.SELECTED_ROW_GATHER,
        fences.DRAFT_VOCABULARY,
        fences.ROUNDED_BANK,
        fences.HALF_FLOAT_KERNELS,
        fences.BF16_KERNELS,
    ):
        assert plan.serves(fence), f"{fence.name} declined: {plan.verdict(fence).why_not}"

    # FP16 sibling (M1/M2) also fits every fence with zero startup declines.
    fp16_cfg = qwen4_35b_a3b_config()
    fp16_cfg["text_config"]["dtype"] = "float16"
    fp16_plan = fences.plan(fp16_cfg)
    assert fp16_plan is not None
    assert fp16_plan.declined == (), [(v.fence.name, v.why_not) for v in fp16_plan.declined]
    assert fp16_plan.lines() == []
    assert fp16_plan.serves(fences.HALF_FLOAT_KERNELS)
    assert fp16_plan.serves(fences.BF16_KERNELS)

    # Non-16-bit packs (float32) are truthfully declined.
    fp32_cfg = qwen4_35b_a3b_config()
    fp32_cfg["text_config"]["dtype"] = "float32"
    fp32_plan = fences.plan(fp32_cfg)
    assert fp32_plan is not None
    assert not fp32_plan.serves(fences.HALF_FLOAT_KERNELS)
    assert fp32_plan.verdict(fences.HALF_FLOAT_KERNELS).why_not == (
        "float type is float32, built for bfloat16 or float16"
    )

    # Flash-Next remains inside every fence with zero declines.
    fn_plan = fences.survey(FLASH_NEXT)
    assert fn_plan.declined == ()
    assert fn_plan.lines() == []


def test_expert_lane_general_geometry_admission_and_declines(_fresh_fences):
    base = Geometry.from_config(qwen4_35b_a3b_config())
    assert fences.EXPERT_LANE.why_not(base) == ""
    assert fences.EXPERT_LANE.why_not(FLASH_NEXT) == ""

    # Another general valid MoE shape (width=3072, experts=128, top_k=4, inter=256).
    valid_other = dataclasses.replace(
        base,
        width=3072,
        experts=dataclasses.replace(base.experts, count=128, per_token=4, width=256, shared_width=256),
    )
    assert fences.EXPERT_LANE.why_not(valid_other) == ""

    # Unsupported shapes produce clear human decline reasons.
    bad_streams = dataclasses.replace(base, streams=2)
    assert "streams is 2, built for 4" in fences.EXPERT_LANE.why_not(bad_streams)

    bad_width = dataclasses.replace(base, width=2500)
    assert "width is 2500, built for a multiple of 512" in fences.EXPERT_LANE.why_not(bad_width)

    bad_experts = dataclasses.replace(base, experts=dataclasses.replace(base.experts, count=192))
    assert "experts is 192, built for a multiple of 128" in fences.EXPERT_LANE.why_not(bad_experts)

    too_many_experts = dataclasses.replace(base, experts=dataclasses.replace(base.experts, count=4224))
    assert "experts is 4224" in fences.EXPERT_LANE.why_not(too_many_experts)

    bad_topk_zero = dataclasses.replace(base, experts=dataclasses.replace(base.experts, per_token=0))
    assert "experts per token is 0" in fences.EXPERT_LANE.why_not(bad_topk_zero)

    bad_topk_high = dataclasses.replace(base, experts=dataclasses.replace(base.experts, per_token=300))
    assert "experts per token is 300" in fences.EXPERT_LANE.why_not(bad_topk_high)

    bad_expert_w = dataclasses.replace(
        base, experts=dataclasses.replace(base.experts, width=520, shared_width=520)
    )
    assert "expert width is 520, built for a multiple of 64" in fences.EXPERT_LANE.why_not(bad_expert_w)

    mismatched_shared = dataclasses.replace(
        base, experts=dataclasses.replace(base.experts, width=512, shared_width=1024)
    )
    assert "shared expert width is 1024" in fences.EXPERT_LANE.why_not(mismatched_shared)


def test_stream_recurrent_and_output_fence_admits_and_declines(_fresh_fences):
    assert fences.STREAM_KERNELS.admits(width=2048, streams=4, stream_rank=256)
    assert fences.STREAM_KERNELS.admits(width=2560, streams=4, stream_rank=320)
    assert not fences.STREAM_KERNELS.admits(width=5120, streams=4, stream_rank=640)
    assert "stream_kernels" in fences.declines()

    assert fences.RECURRENT_KERNELS.admits(conv_width=8192, key_width=2048, conv_kernel=4, key_head_dim=128)
    assert fences.RECURRENT_KERNELS.admits(conv_width=10_240, key_width=2048, conv_kernel=4, key_head_dim=128)
    assert fences.RECURRENT_KERNELS.admits(value_heads=32, value_head_dim=128, key_heads=16)
    assert fences.RECURRENT_KERNELS.admits(value_heads=48, value_head_dim=128, key_heads=16)
    assert not fences.RECURRENT_KERNELS.admits(value_heads=64, value_head_dim=128, key_heads=16)
    with pytest.raises(KeyError):
        fences.RECURRENT_KERNELS.admits(width=2560)

    assert fences.RECURRENT_OUTPUT_KERNEL.admits(value_heads=32, value_head_dim=128, width=2048)
    assert fences.RECURRENT_OUTPUT_KERNEL.admits(value_heads=48, value_head_dim=128, width=2560)
    assert not fences.RECURRENT_OUTPUT_KERNEL.admits(value_heads=48, value_head_dim=128, width=5120)

    # Dense 27B (width=5120) still keeps RECURRENT_KERNELS and declines STREAM_KERNELS and RECURRENT_OUTPUT_KERNEL.
    dense_plan = fences.survey(candidate_shapes.DENSE_NGRAM.geometry())
    assert dense_plan.serves(fences.RECURRENT_KERNELS)
    assert not dense_plan.serves(fences.RECURRENT_OUTPUT_KERNEL)
    assert not dense_plan.serves(fences.STREAM_KERNELS)


def test_gdn_geometry_validation_predicates():
    assert gdn_rows_fused.geometry_supported(48, 16, 128)
    assert gdn_rows_fused.geometry_supported(32, 16, 128)
    assert gdn_rows_fused.geometry_supported(16, 16, 128)
    assert gdn_rows_fused.geometry_supported(64, 16, 128)
    assert gdn_rows_fused.geometry_supported(16, 8, 128)
    assert not gdn_rows_fused.geometry_supported(32, 16, 64)
    assert not gdn_rows_fused.geometry_supported(32, 16, 256)
    assert not gdn_rows_fused.geometry_supported(30, 16, 128)
    assert not gdn_rows_fused.geometry_supported(0, 16, 128)
    assert not gdn_rows_fused.geometry_supported(32, 0, 128)


# ---------------------------------------------------------------------------
# 2. GPU / Metal Kernel Parity Tests (synthetic tiny tensors ONLY)
# ---------------------------------------------------------------------------


def _make_norm(dtype, hd: int = 128) -> SigmoidRMSNormGated:
    norm = SigmoidRMSNormGated(hd)
    norm.weight = (1.0 + 0.2 * mx.random.normal((hd,), key=mx.random.key(11))).astype(dtype)
    return norm


class _LayerCache:
    lengths = None

    def __init__(self):
        self._slots = [None, None]

    def __getitem__(self, index):
        return self._slots[index]

    def __setitem__(self, index, value):
        self._slots[index] = value

    def advance(self, rows):
        return None


def _make_gdn_layer(
    *,
    hidden_size: int = 2048,
    hv: int = 32,
    hk: int = 16,
    hd: int = 128,
    dtype=mx.bfloat16,
    a_log_dtype=mx.float32,
    seed: int = 41,
):
    from mlx.utils import tree_map

    mx.random.seed(seed)
    args = TextArgs(
        hidden_size=hidden_size,
        linear_num_value_heads=hv,
        linear_num_key_heads=hk,
        linear_key_head_dim=hd,
        linear_value_head_dim=hd,
        linear_conv_kernel_dim=4,
    )
    layer = GatedDeltaNet(args)
    layer.eval()
    layer.conv1d.weight = mx.random.normal(layer.conv1d.weight.shape) * 0.3
    layer.A_log = mx.random.normal(layer.A_log.shape)
    layer.dt_bias = mx.random.normal(layer.dt_bias.shape)
    layer.norm.weight = 1.0 + 0.2 * mx.random.normal(layer.norm.weight.shape)
    layer.update(tree_map(lambda p: p.astype(dtype), layer.parameters()))
    layer.A_log = layer.A_log.astype(a_log_dtype)
    weight = mx.concatenate(
        [getattr(layer, name).weight for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")],
        axis=0,
    ).astype(mx.float32)
    packed, scales, biases = mx.quantize(weight, group_size=32, bits=4)
    c = layer.conv_dim
    v_dim = hv * hd
    layer.in_proj_fused = _FusedGDNInProj(
        packed,
        scales.astype(dtype),
        biases.astype(dtype),
        32,
        4,
        "affine",
        [c, c + v_dim, c + v_dim + hv],
    )
    mx.eval(layer.parameters())
    return layer


@pytest.mark.gpu
@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
def test_default_and_parameterized_kernel_names(monkeypatch, _fresh_cuts):
    # Verify exact Metal kernel names: Flash-Next (48, 16, 128) keeps its default
    # names unchanged; non-default geometries include _hv{hv}_hk{hk}_hd{hd}.
    seen: list[str] = []
    real_metal_kernel = mx.fast.metal_kernel

    def spy_metal_kernel(*args, **kwargs):
        seen.append(kwargs["name"])
        return real_metal_kernel(*args, **kwargs)

    gdn_rows_fused._kernel.cache_clear()
    gdn_commit._kernel.cache_clear()
    monkeypatch.setattr(mx.fast, "metal_kernel", spy_metal_kernel)
    try:
        k_rows_default = gdn_rows_fused._kernel(1e-6, 512, 48, 16, 128)
        k_rows_35b = gdn_rows_fused._kernel(1e-6, 512, 32, 16, 128)
        k_commit_default = gdn_commit._kernel(512, 48, 16, 128)
        k_commit_35b = gdn_commit._kernel(512, 32, 16, 128)
    finally:
        monkeypatch.undo()

    assert k_rows_default is not k_rows_35b
    assert k_commit_default is not k_commit_35b
    assert seen == [
        "mtplx_gdn_rows_fused_t512",
        "mtplx_gdn_rows_fused_t512_hv32_hk16_hd128",
        "mtplx_gdn_commit_t512",
        "mtplx_gdn_commit_t512_hv32_hk16_hd128",
    ]
    assert launch_cuts.serves(gdn_rows_fused.CUT), launch_cuts.report()[gdn_rows_fused.CUT]["off_reason"]
    assert launch_cuts.serves(gdn_commit.CUT), launch_cuts.report()[gdn_commit.CUT]["off_reason"]


@pytest.mark.gpu
@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
@pytest.mark.parametrize("hv,hk,hd", [(32, 16, 128), (48, 16, 128)])
@pytest.mark.parametrize("context", [COMPILED, EAGER_VERIFY])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 6, 7, 8])
def test_gdn_rows_fused_class_a_bit_exact_s1_to_s8(_fresh_cuts, hv, hk, hd, context, dtype, rows):
    gdn_rows_fused._build_tables(dtype)
    a_log_dtype = mx.float32 if rows % 2 == 0 else dtype
    wide, conv_state, conv_w, A_log, dt_bias, delta = gdn_rows_fused._random_case(
        rows,
        dtype,
        1000 + 37 * rows + 7 * hv + (0 if dtype == mx.bfloat16 else 1),
        rows * hv * hd,
        a_log_dtype,
        hv=hv,
        hk=hk,
        hd=hd,
    )
    norm = _make_norm(dtype, hd)

    def chain(wide_in, conv_in, delta_in):
        return gdn_rows_fused.stock_rows(
            *gdn_rows_fused._split(wide_in, hv=hv, hk=hk, hd=hd),
            conv_in,
            conv_w,
            A_log,
            dt_bias,
            delta_in,
            norm,
        )

    def fused(wide_in, conv_in, delta_in):
        return gdn_rows_fused.rows_step(
            *gdn_rows_fused._split(wide_in, hv=hv, hk=hk, hd=hd),
            conv_in,
            conv_w,
            A_log,
            dt_bias,
            delta_in,
            norm.weight,
            eps=float(norm.eps),
            context=context,
        )

    want = gdn_rows_fused._in_context(context, chain, wide, conv_state, delta)
    got = gdn_rows_fused._in_context(context, fused, wide, conv_state, delta)
    assert gdn_rows_fused._first_difference(want, got) is None


@pytest.mark.gpu
@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
@pytest.mark.parametrize("hv,hk,hd", [(16, 16, 128), (16, 8, 128)])
@pytest.mark.parametrize("rows", [2, 4])
def test_gdn_rows_fused_general_valid_geometries(_fresh_cuts, hv, hk, hd, rows):
    dtype = mx.bfloat16
    gdn_rows_fused._build_tables(dtype)
    wide, conv_state, conv_w, A_log, dt_bias, delta = gdn_rows_fused._random_case(
        rows, dtype, 2100 + hv * 10 + hk + rows, 0, dtype, hv=hv, hk=hk, hd=hd
    )
    norm = _make_norm(dtype, hd)
    want = gdn_rows_fused._in_context(
        COMPILED,
        lambda w, c, d: gdn_rows_fused.stock_rows(
            *gdn_rows_fused._split(w, hv=hv, hk=hk, hd=hd), c, conv_w, A_log, dt_bias, d, norm
        ),
        wide,
        conv_state,
        delta,
    )
    got = gdn_rows_fused._in_context(
        COMPILED,
        lambda w, c, d: gdn_rows_fused.rows_step(
            *gdn_rows_fused._split(w, hv=hv, hk=hk, hd=hd),
            c,
            conv_w,
            A_log,
            dt_bias,
            d,
            norm.weight,
            eps=float(norm.eps),
            context=COMPILED,
        ),
        wide,
        conv_state,
        delta,
    )
    assert gdn_rows_fused._first_difference(want, got) is None


@pytest.mark.gpu
@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
@pytest.mark.parametrize("hv,hk,hd", [(32, 16, 128), (48, 16, 128)])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 6, 7, 8])
def test_gdn_commit_class_a_bit_exact_keep0_to_s(_fresh_cuts, hv, hk, hd, dtype, rows):
    gdn_rows_fused.beta_table(dtype)
    a_log_dtype = mx.float32 if rows % 2 == 0 else dtype
    case = gdn_commit._captured_case(
        rows,
        dtype,
        3000 + 29 * rows + 5 * hv + (0 if dtype == mx.bfloat16 else 1),
        a_log_dtype,
        hv=hv,
        hk=hk,
        hd=hd,
    )
    for keep in range(0, rows + 1):
        diff = gdn_commit.check_case(*case, keep)
        assert diff is None, f"hv={hv}, hk={hk}, dtype={dtype}, S={rows}, keep={keep}: {diff}"


@pytest.mark.gpu
@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
@pytest.mark.parametrize("hv,hk,hd", [(16, 16, 128), (16, 8, 128)])
def test_gdn_commit_general_valid_geometries(_fresh_cuts, hv, hk, hd):
    dtype = mx.bfloat16
    gdn_rows_fused.beta_table(dtype)
    case = gdn_commit._captured_case(4, dtype, 4100 + hv * 10 + hk, dtype, hv=hv, hk=hk, hd=hd)
    for keep in range(0, 5):
        assert gdn_commit.check_case(*case, keep) is None


@pytest.mark.gpu
@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
@pytest.mark.parametrize("a_log_dtype", [mx.float32, mx.bfloat16])
def test_qwen4_35b_gdn_layer_install_forward_and_commit(monkeypatch, _fresh_cuts, a_log_dtype):
    monkeypatch.setenv("MTPLX_FUSED_CONVNORM_VERIFY", "1")
    layer = _make_gdn_layer(hidden_size=2048, hv=32, hk=16, hd=128, dtype=mx.bfloat16, a_log_dtype=a_log_dtype)

    class _Model:
        def named_modules(self):
            return [("layer", layer)]

    x = (mx.random.normal((1, 4, 2048), key=mx.random.key(2)) * 0.5).astype(mx.bfloat16)
    conv_pre = mx.random.normal((1, 3, 8192), key=mx.random.key(3)).astype(mx.bfloat16)
    delta_pre = mx.random.normal((1, 32, 128, 128), key=mx.random.key(4)) * 0.3
    mx.eval(x, conv_pre, delta_pre)

    def run_layer():
        cache = _LayerCache()
        cache[0], cache[1] = conv_pre, delta_pre
        with attention_phase("decode_verify"), verify_capture_scope():
            out = layer(x, cache=cache)
        mx.eval(out, cache[0], cache[1])
        return out, cache[0], cache[1], cache._mtplx_verify_rows

    unbound_out, unbound_conv, unbound_delta, unbound_rows = run_layer()
    assert launch_cuts.report()[gdn_rows_fused.CUT]["engaged"] == 0

    rows_report = gdn_rows_fused.install(_Model())
    assert rows_report["bound"] == 1, rows_report
    assert rows_report["reasons"] == {}
    assert set(rows_report["contexts"]) == {COMPILED, EAGER_VERIFY}

    before = launch_cuts.report()[gdn_rows_fused.CUT]["engaged"]
    bound_out, bound_conv, bound_delta, bound_rows = run_layer()
    assert launch_cuts.report()[gdn_rows_fused.CUT]["engaged"] == before + 1
    assert launch_cuts.bits_equal(unbound_out, bound_out)
    assert launch_cuts.bits_equal(unbound_conv, bound_conv)
    assert launch_cuts.bits_equal(unbound_delta, bound_delta)
    assert tuple(bound_conv.shape) == (1, 3, 8192)
    assert tuple(bound_delta.shape) == (1, 32, 128, 128)

    commit_report = gdn_commit.install(_Model())
    assert commit_report["bound"] == 1, commit_report
    assert commit_report["reasons"] == {}

    qkv, q, k, v, a, b = bound_rows
    for keep in (1, 2, 3):
        c_before = launch_cuts.report()[gdn_commit.CUT]["engaged"]
        got = gdn_commit.replay(layer, qkv, k, v, a, b, conv_pre, delta_pre, keep)
        assert got is not None
        assert launch_cuts.report()[gdn_commit.CUT]["engaged"] == c_before + 1
        want = gdn_commit.stock_replay(qkv, q, k, v, a, b, conv_pre, layer.A_log, layer.dt_bias, delta_pre, keep)
        mx.eval(*got, *want)
        assert tuple(got[0].shape) == (1, 3, 8192)
        assert tuple(got[1].shape) == (1, 32, 128, 128)
        assert launch_cuts.bits_equal(want[0], got[0])
        assert launch_cuts.bits_equal(want[1], got[1])

    # Wider window (6 rows, keep 5): one kernel serves every number of kept rows, proved once at the most it takes, for this geometry.
    x6 = (mx.random.normal((1, 6, 2048), key=mx.random.key(5)) * 0.5).astype(mx.bfloat16)
    cache6 = _LayerCache()
    cache6[0], cache6[1] = conv_pre, delta_pre
    with attention_phase("decode_verify"), verify_capture_scope():
        mx.eval(layer(x6, cache=cache6))
    qkv6, q6, k6, v6, a6, b6 = cache6._mtplx_verify_rows
    got6 = gdn_commit.replay(layer, qkv6, k6, v6, a6, b6, conv_pre, delta_pre, 5)
    assert got6 is not None
    assert (str(mx.bfloat16), str(a_log_dtype), gdn_commit.MAX_KEEP, 32, 16, 128) in gdn_commit._VERDICTS
    want6 = gdn_commit.stock_replay(qkv6, q6, k6, v6, a6, b6, conv_pre, layer.A_log, layer.dt_bias, delta_pre, 5)
    mx.eval(*got6, *want6)
    assert launch_cuts.bits_equal(want6[0], got6[0])
    assert launch_cuts.bits_equal(want6[1], got6[1])


@pytest.mark.gpu
@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
def test_invalid_gdn_geometries_are_declined_cleanly(monkeypatch, _fresh_cuts):
    monkeypatch.setenv("MTPLX_FUSED_CONVNORM_VERIFY", "1")
    # hd=64 is not supported by gdn_rows / gdn_commit.
    bad_hd = _make_gdn_layer(hidden_size=512, hv=16, hk=8, hd=64)

    class _Model:
        def named_modules(self):
            return [("layer", bad_hd)]

    r_rows = gdn_rows_fused.install(_Model())
    assert r_rows["bound"] == 0
    assert any("head geometry" in reason for reason in r_rows["reasons"])

    r_commit = gdn_commit.install(_Model())
    assert r_commit["bound"] == 0
    assert any("head geometry" in reason for reason in r_commit["reasons"])


@pytest.mark.gpu
@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
def test_stream_and_recurrent_kernels_support_qwen4_35b_geometry():
    """Confirm kernels behind STREAM_KERNELS, RECURRENT_KERNELS, and RECURRENT_OUTPUT_KERNEL work on Qwen4-35B-A3B."""

    # 1. hc_prefill + hyper_connection + hyper_connection_v3 on (streams=4, width=2048, stream_rank=256)
    gr = GatedResidual(
        SimpleNamespace(hc_count=4, hidden_size=2048, hc_lowrank=256, rms_norm_eps=1e-6),
        use_combine=True,
    )
    gr.set_dtype(mx.bfloat16)
    mx.eval(gr.parameters())
    assert gr._stream_kernels_fit is True

    # Prefill read (rows=32): hc_prefill_read is bit-identical to eager chain.
    x_prefill = (mx.random.normal((1, 32, 4 * 2048), key=mx.random.key(101)) * 0.5).astype(mx.bfloat16)
    mx.eval(x_prefill)
    got_pre = hc_prefill.hc_prefill_read(gr, x_prefill)
    assert got_pre is not None
    normed = gr.hc_norm(x_prefill)
    mix = nn.silu(gr.input_mix_weight_down(normed) / gr.hc_count)
    mix = mx.sigmoid(gr.input_mix_weight_up(mix)).reshape(1, 32, 4, 2048)
    want_mixed = mx.mean(mix * normed.reshape(1, 32, 4, 2048), axis=-2)
    want_inject = 2.0 * mx.sigmoid(gr.block_inject_weight(normed) / gr.hc_count)
    mx.eval(*got_pre, want_mixed, want_inject)
    assert launch_cuts.bits_equal(want_mixed, got_pre[0])
    assert launch_cuts.bits_equal(want_inject, got_pre[2])

    # Decode 1-row reads (hyper_connection + hyper_connection_v3 + pending).
    x_row = (mx.random.normal((1, 4 * 2048), key=mx.random.key(102)) * 0.5).astype(mx.bfloat16)
    mx.eval(x_row)
    assert hyper_connection.hyper_read_supported(4, 2048, 256)
    m_v1, inj_v1 = hyper_connection.fused_hyper_read(
        x_row,
        gr.hc_norm.weight,
        gr.input_mix_weight_down.weight,
        gr.input_mix_weight_up.weight,
        gr.block_inject_weight.weight,
        hc=4,
        hidden=2048,
    )
    assert tuple(m_v1.shape) == (1, 2048) and tuple(inj_v1.shape) == (1, 4)
    mx.eval(m_v1, inj_v1)

    assert hyper_connection_v3.hyper_v3_supported(4, 2048, 256)
    pack = hyper_connection_v3.prepare_v3_pack(gr)
    m_v3, inj_v3 = hyper_connection_v3.fused_hyper_read_v3(
        x_row.reshape(-1), gr.hc_norm.weight, pack, hc=4, hidden=2048, lowrank=256
    )
    blk = (mx.random.normal((2048,), key=mx.random.key(103)) * 0.2).astype(mx.bfloat16)
    inj_in = mx.ones((4,), dtype=mx.bfloat16)
    m_p, inj_p, wr_p = hyper_connection_v3.fused_hyper_read_v3_pending(
        x_row.reshape(-1), gr.hc_norm.weight, pack, blk, inj_in
    )
    mx.eval(m_v3, inj_v3, m_p, inj_p, wr_p)
    assert tuple(m_v3.shape) == (2048,) and tuple(inj_v3.shape) == (4,)
    assert tuple(m_p.shape) == (2048,) and tuple(wr_p.shape) == (8192,)

    # 2. gdn_conv_norm (1-row + rows + view) on C=8192, QK=2048, HD=128
    assert gdn_conv_norm.gdn_conv_norm_supported(8192, 2048, 128, 4)
    wide = (mx.random.normal((4, 12352), key=mx.random.key(104)) * 0.7).astype(mx.bfloat16)
    c_state = mx.random.normal((3, 8192), key=mx.random.key(105)).astype(mx.bfloat16)
    c_w = (mx.random.normal((8192, 4), key=mx.random.key(106)) * 0.5).astype(mx.bfloat16)
    q1, k1, v1, s1 = gdn_conv_norm.fused_gdn_conv_norm(wide[0, :8192], c_state, c_w, key_dim=2048, head_dim=128)
    qr, kr, vr, sr = gdn_conv_norm.fused_gdn_conv_norm_rows(
        wide[:, :8192], c_state, c_w, in_place=False, key_dim=2048, head_dim=128
    )
    qv, kv, vv, sv = gdn_conv_norm.fused_gdn_conv_norm_rows(
        wide[:, :8192], c_state, c_w, in_place=True, key_dim=2048, head_dim=128
    )
    mx.eval(q1, k1, v1, s1, qr, kr, vr, sr, qv, kv, vv, sv)
    assert tuple(v1.shape) == (4096,) and tuple(vr.shape) == (4, 4096)
    for left, right in zip((qr, kr, vr, sr), (qv, kv, vv, sv)):
        assert launch_cuts.bits_equal(left, right)

    # 3. gdn_step_fused on C=8192, QK=2048, Hk=16, Hv=32, HD=128
    assert gdn_step_fused.gdn_step_supported(8192, 2048, 16, 32, 128, 4)
    y_step, ns_step, nds_step = gdn_step_fused.fused_gdn_step(
        wide[0, :8192],
        wide[0, 8192:12288],
        wide[0, 12320:12352],
        wide[0, 12288:12320],
        c_state,
        c_w,
        mx.zeros((32,), dtype=mx.float32),
        mx.zeros((32,), dtype=mx.bfloat16),
        mx.zeros((32, 128, 128), dtype=mx.float32),
        mx.ones((128,), dtype=mx.bfloat16),
        num_k_heads=16,
    )
    mx.eval(y_step, ns_step, nds_step)
    assert tuple(y_step.shape) == (4096,)
    assert tuple(ns_step.shape) == (3, 8192)
    assert tuple(nds_step.shape) == (32, 128, 128)

    # 4. gdn_out_fused on Hv=32, HD=128, width=2048
    assert gdn_out_fused.gdn_out_supported(32, 128, 2048, group_size=64, bits=4)
    qw, qs, qb = mx.quantize(
        (mx.random.normal((2048, 4096), key=mx.random.key(107)) * 0.1).astype(mx.bfloat16),
        group_size=64,
        bits=4,
    )
    y_out = gdn_out_fused.fused_gdn_out(
        y_step,
        wide[0, 8192:12288],
        mx.ones((128,), dtype=mx.bfloat16),
        qw,
        qs,
        qb,
        group_size=64,
    )
    mx.eval(y_out)
    assert tuple(y_out.shape) == (2048,)
