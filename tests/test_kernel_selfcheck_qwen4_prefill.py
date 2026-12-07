"""Load-time self-check for the four Flash-Next (qwen4_exp) prefill kernels.

The hyper-connection read, the GDN gated norm, the GDN prefill prework and the
MoE prefill combine are plain SIMD, on by default on every Mac, and built to
return the stock MLX chain's exact bits, but only an M5 has measured them.
The self-check runs each on this GPU at load: a bit difference, a build
failure or a launch MLX refuses turns that lane off for the process and the
model's call site takes the stock path instead, lane by lane.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx import kernel_selfcheck
from mtplx.attention_context import attention_phase
from mtplx.kernel_selfcheck import (
    lane_disabled,
    report_for_health,
    run_kernel_selfcheck,
    selfcheck_enabled,
)
from mtplx.kernels import gdn_gated_norm as gn
from mtplx.kernels import gdn_prefill_prework as pw
from mtplx.kernels import hc_prefill as hc
from mtplx.kernels import qwen4_moe_prefill_combine as mc
from mtplx.models import qwen4_exp

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal unavailable")

_KERNELS = (hc, gn, pw, mc)
_LANES = tuple(module.LANE for module in _KERNELS)
_TURBO_ENVS = (
    "MTPLX_NAX_VERIFY",
    "MTPLX_GQA_PACKED_SDPA",
    "MTPLX_QWEN_ROW_OWNED_ROUTER",
    "MTPLX_QWEN_COMBINE_TAIL",
    "MTPLX_FUSE_GDN_POST_CONV",
    "MTPLX_A3B_WHOLE_MOE_FUSION",
    "MTPLX_KERNEL_SELFCHECK",
)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for env in (*(module.ENV for module in _KERNELS), *_TURBO_ENVS):
        monkeypatch.delenv(env, raising=False)
    kernel_selfcheck._reset_for_tests()
    yield
    kernel_selfcheck._reset_for_tests()


def _bits(a: mx.array) -> np.ndarray:
    mx.eval(a)
    return np.array(a.view(mx.uint16)) if a.dtype == mx.bfloat16 else np.array(a)


def _same(a: mx.array, b: mx.array) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(_bits(a), _bits(b))


def _check(**kwargs):
    return run_kernel_selfcheck(mx.bfloat16, 4, 64, **kwargs)


def _raise(*args, **kwargs):
    raise RuntimeError("[metal::Device] Unable to build metal library from source")


def test_all_four_flash_next_lanes_pass_on_this_machine():
    report = _check(flash_next=True)
    for module in _KERNELS:
        assert report["lanes"][module.LANE] == "ok"
        assert report["dmax"][module.LANE] == 0.0  # bitwise, not merely close
        assert module.enabled()
    health = report_for_health()
    assert all(health[lane] == "ok" for lane in _LANES)


def test_lanes_are_skipped_for_other_models_and_when_switched_off(monkeypatch):
    report = _check()
    assert all(report["lanes"][lane] == "skipped" for lane in _LANES)
    assert all(lane in report_for_health() for lane in _LANES)
    monkeypatch.setenv(pw.ENV, "0")
    report = _check(flash_next=True)
    assert report["lanes"][pw.LANE] == "skipped"
    assert not pw.enabled() and not lane_disabled(pw.LANE)
    assert all(report["lanes"][m.LANE] == "ok" for m in (hc, gn, mc))


def test_a_hc_read_that_fails_to_build_falls_back_and_the_eager_chain_serves(monkeypatch):
    mx.random.seed(71)
    owner = qwen4_exp.GatedResidual(
        SimpleNamespace(hc_count=4, hidden_size=2560, hc_lowrank=320, rms_norm_eps=1e-6),
        use_combine=True,
    )
    owner.set_dtype(mx.bfloat16)
    x = mx.random.normal((1, 33, 10240)).astype(mx.bfloat16)
    monkeypatch.setenv(hc.ENV, "0")
    stock = owner(x)
    monkeypatch.delenv(hc.ENV)

    monkeypatch.setattr(hc, "_normalize", _raise)
    report = _check(flash_next=True)
    assert report["lanes"][hc.LANE] == "fallback"
    assert lane_disabled(hc.LANE) and not hc.enabled() and hc.switched_on()
    assert all(report["lanes"][m.LANE] == "ok" for m in (gn, pw, mc))  # per lane
    assert report_for_health()[hc.LANE] == "fallback"
    # The call site never reaches the raising kernel: the eager chain serves.
    served = owner(x)
    assert served[1] is x
    assert _same(served[0], stock[0]) and _same(served[2], stock[2])


def test_a_gated_norm_with_wrong_bits_falls_back_and_the_stock_gate_serves(monkeypatch):
    norm = qwen4_exp.SigmoidRMSNormGated(128)
    norm.set_dtype(mx.bfloat16)
    wide = mx.random.normal((1, 64, 48, 128)).astype(mx.bfloat16)
    gate = mx.random.normal((1, 64, 48, 128)).astype(mx.bfloat16)
    monkeypatch.setenv(gn.ENV, "0")
    with attention_phase("prefill"):
        stock = norm(wide, gate)
    monkeypatch.delenv(gn.ENV)

    real = gn.sigmoid_gate
    monkeypatch.setattr(
        gn, "sigmoid_gate", lambda x, g: real(x, g) + mx.array(1.0, dtype=mx.bfloat16)
    )
    report = _check(flash_next=True)
    assert report["lanes"][gn.LANE] == "fallback"
    assert report["dmax"][gn.LANE] > 0.0
    assert not gn.enabled()
    with attention_phase("prefill"):
        assert not qwen4_exp._gdn_gated_norm_fused_applies(wide, wide, gate)
        assert _same(norm(wide, gate), stock)


def _family_gdn():
    args = qwen4_exp.TextArgs(
        hidden_size=256,
        num_hidden_layers=2,
        linear_num_value_heads=48,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    mx.random.seed(11)
    layer = qwen4_exp.GatedDeltaNet(args)
    layer.set_dtype(mx.bfloat16)
    layer.eval()
    mx.eval(layer.parameters())
    return layer


def test_a_prework_kernel_that_raises_falls_back_and_the_staged_chain_serves(monkeypatch):
    from mlx_lm.models.cache import ArraysCache

    layer = _family_gdn()
    x = (mx.random.normal((1, 96, 256)) * 0.5).astype(mx.bfloat16)

    def run():
        cache = ArraysCache(size=2)
        with attention_phase("prefill"):
            y = layer(x, cache=cache)
        mx.eval(y, cache[0], cache[1])
        return y, cache[0], cache[1]

    monkeypatch.setenv(pw.ENV, "0")
    stock = run()
    monkeypatch.delenv(pw.ENV)

    monkeypatch.setattr(pw, "gdn_prefill_prework", _raise)
    report = _check(flash_next=True)
    assert report["lanes"][pw.LANE] == "fallback"
    assert not pw.enabled()
    for served, want in zip(run(), stock):
        assert _same(served, want)


def _moe_block(hidden=256, experts=16, top_k=4, inter=64, bits=4, group=32):
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear

    args = SimpleNamespace(
        hidden_size=hidden,
        moe_intermediate_size=inter,
        shared_expert_intermediate_size=inter,
        norm_topk_prob=True,
        num_experts=experts,
        num_experts_per_tok=top_k,
    )
    block = qwen4_exp.SparseMoeBlock(args)
    mx.random.seed(7)
    gu = (mx.random.normal((experts, 2 * inter, hidden)) * 0.05).astype(mx.bfloat16)
    gu_w, gu_s, gu_b = mx.quantize(gu, group_size=group, bits=bits)
    down = QuantizedSwitchLinear(inter, hidden, experts, bias=False, group_size=group, bits=bits)
    down.set_dtype(mx.bfloat16)
    block.switch_mlp = qwen4_exp._FusedGateUpSwitchGLU(
        down, gu_w, gu_s, gu_b, group, bits, "affine"
    )
    block.set_dtype(mx.bfloat16)
    return block


def test_a_moe_combine_that_raises_falls_back_and_the_stock_tail_serves(monkeypatch):
    block = _moe_block()
    x = mx.random.normal((1, 96, 256)).astype(mx.bfloat16)
    monkeypatch.setenv(mc.ENV, "0")
    stock = block(x)
    monkeypatch.delenv(mc.ENV)
    assert qwen4_exp._moe_prefill_combine_applies(block, x)

    monkeypatch.setattr(mc, "_launch", _raise)
    report = _check(flash_next=True)
    assert report["lanes"][mc.LANE] == "fallback"
    assert not mc.enabled()
    assert not qwen4_exp._moe_prefill_combine_applies(block, x)
    assert _same(block(x), stock)


def test_a_lane_turned_off_once_is_probed_again_on_the_next_load(monkeypatch):
    real = mc._launch
    monkeypatch.setattr(mc, "_launch", _raise)
    _check(flash_next=True)
    assert lane_disabled(mc.LANE)
    monkeypatch.setattr(mc, "_launch", real)
    report = _check(flash_next=True)
    assert report["lanes"][mc.LANE] == "ok" and mc.enabled()


def test_a_flash_next_model_is_checked_under_every_profile(monkeypatch):
    assert selfcheck_enabled() is False
    assert selfcheck_enabled(flash_next=True) is True
    monkeypatch.setenv("MTPLX_KERNEL_SELFCHECK", "0")
    assert selfcheck_enabled(flash_next=True) is False


def test_selfcheck_off_skips_the_lanes_and_leaves_the_kernels_on(monkeypatch):
    monkeypatch.setattr(kernel_selfcheck, "_flash_next_model", lambda model: True)
    monkeypatch.setattr(mc, "_launch", _raise)  # would fail if it were probed
    monkeypatch.setenv("MTPLX_KERNEL_SELFCHECK", "0")
    assert kernel_selfcheck.maybe_run_model_selfcheck(object()) is None
    assert report_for_health() == {"ran": False}
    assert all(module.enabled() for module in _KERNELS)


def test_model_entry_probes_the_lanes_for_a_flash_next_model_and_its_mtp_subclass(
    monkeypatch,
):
    monkeypatch.setattr(
        kernel_selfcheck, "_model_quant_signature", lambda model: (mx.bfloat16, 4, 64)
    )
    # MTP injection swaps the loaded model's class for a subclass.
    mtp_class = type("_MTPLXOuterModel", (qwen4_exp.Model,), {})
    for model in (qwen4_exp.Model.__new__(qwen4_exp.Model), mtp_class.__new__(mtp_class)):
        assert kernel_selfcheck._flash_next_model(model)
        kernel_selfcheck._reset_for_tests()
        report = kernel_selfcheck.maybe_run_model_selfcheck(model)
        assert report is not None
        assert all(report["lanes"][lane] == "ok" for lane in _LANES)


def test_other_models_are_not_mistaken_for_flash_next():
    assert kernel_selfcheck._flash_next_model(object()) is False
    assert kernel_selfcheck._flash_next_model(qwen4_exp.TextModel.__new__(qwen4_exp.TextModel)) is False
    report = kernel_selfcheck.maybe_run_model_selfcheck(object())
    assert report is None  # no turbo env, not Prism, not Flash-Next


def test_moe_prefill_combine_selfcheck_probes_actual_dtype_at_top_k_10(monkeypatch, tmp_path):
    """FP16 Flash-Next loads must probe qwen4_moe_prefill_combine in float16 at top_k=10
    and never reuse a BF16 pass or stale v1 cache entry."""
    from mtplx.engine.selfcheck_cache import (
        KernelSelfCheckCache,
        compute_kernel_source_sha256,
        detect_gpu_arch_or_chip,
        detect_macos_version,
        detect_mlx_version,
        detect_mtplx_version,
        make_fingerprint,
    )

    cache_path = tmp_path / "kernel_selfchecks.json"
    monkeypatch.setenv("MTPLX_KERNEL_SELFCHECK_CACHE", "1")
    monkeypatch.setenv("MTPLX_KERNEL_SELFCHECK_CACHE_PATH", str(cache_path))

    # Plant a stale v1 cache entry for float16 (without v=2) as pre-fix builds wrote.
    stale_fp = make_fingerprint(
        check_id=mc.LANE,
        dtype_sig="dtype=float16;bits=4;gs=64;layout=affine;tol=0.0",
        kernel_source_sha256=compute_kernel_source_sha256(
            module_names=("mtplx.kernel_selfcheck", "mtplx.kernels.qwen4_moe_prefill_combine"),
            callables=(
                kernel_selfcheck._check_qwen4_moe_prefill_combine,
                mc._launch,
                mc.moe_prefill_combine_reference,
            ),
        ),
        mtplx_version=detect_mtplx_version(),
        mlx_version=detect_mlx_version(),
        macos_version=detect_macos_version(),
        gpu_arch_or_chip=detect_gpu_arch_or_chip(),
    )
    assert KernelSelfCheckCache(cache_path).store_pass(stale_fp, dmax=0.0, tolerance=0.0)

    # First run BF16 to populate the v2 BF16 cache entry.
    bf16_report = run_kernel_selfcheck(mx.bfloat16, 4, 64, flash_next=True)
    assert bf16_report["lanes"][mc.LANE] == "ok"
    assert bf16_report["dmax"][mc.LANE] == 0.0

    # Now probe FP16 directly with a spy verifying actual float16 inputs & top_k=10.
    seen_calls: list[tuple[mx.Dtype, tuple[int, ...], tuple[int, ...]]] = []
    real_launch = mc._launch

    def spy_launch(y_sorted, inv_order, scores, shared):
        seen_calls.append((y_sorted.dtype, tuple(y_sorted.shape), tuple(scores.shape)))
        return real_launch(y_sorted, inv_order, scores, shared)

    monkeypatch.setattr(mc, "_launch", spy_launch)
    fp16_report = run_kernel_selfcheck(mx.float16, 4, 64, flash_next=True)
    assert fp16_report["lanes"][mc.LANE] == "ok"
    assert fp16_report["dmax"][mc.LANE] == 0.0
    assert mc.LANE not in fp16_report["cache_hits"]
    assert seen_calls == [
        (
            mx.float16,
            (
                kernel_selfcheck._FLASH_NEXT_ROWS * kernel_selfcheck._FLASH_NEXT_TOP_K,
                kernel_selfcheck._FLASH_NEXT_HIDDEN,
            ),
            (kernel_selfcheck._FLASH_NEXT_ROWS, kernel_selfcheck._FLASH_NEXT_TOP_K),
        )
    ]

    # A float16-only failure must disable the lane on an FP16 load even when BF16 cached ok.
    monkeypatch.setenv("MTPLX_KERNEL_SELFCHECK_CACHE", "0")

    def fail_on_fp16(y_sorted, inv_order, scores, shared):
        if y_sorted.dtype == mx.float16:
            raise RuntimeError("synthetic fp16 Metal failure")
        return real_launch(y_sorted, inv_order, scores, shared)

    monkeypatch.setattr(mc, "_launch", fail_on_fp16)
    bf16_ok = run_kernel_selfcheck(mx.bfloat16, 4, 64, flash_next=True)
    assert bf16_ok["lanes"][mc.LANE] == "ok"
    fp16_fail = run_kernel_selfcheck(mx.float16, 4, 64, flash_next=True)
    assert fp16_fail["lanes"][mc.LANE] == "fallback"
    assert lane_disabled(mc.LANE)
    assert not mc.enabled()


def test_mixed_layout_fp16_flash_next_dense_attn_quantized_moe_probes_float16(monkeypatch):
    """FP16 Flash-Next with dense (non-quantized) attention projections and
    FP16 quantized MoE experts must resolve float16 (not fall back to bfloat16)
    and probe qwen4_moe_prefill_combine in float16."""
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # Build a Flash-Next model stub: dense FP16 attention + quantized FP16 MoE experts.
        dense_q_proj = nn.Linear(64, 64, bias=False)
        dense_q_proj.set_dtype(mx.float16)
        assert getattr(dense_q_proj, "bits", None) is None

        dense_in_qkv = nn.Linear(64, 64, bias=False)
        dense_in_qkv.set_dtype(mx.float16)

        gu = mx.zeros((8, 128, 64), dtype=mx.float16)
        gu_w, gu_s, gu_b = mx.quantize(gu, group_size=32, bits=4)
        assert gu_s.dtype == mx.float16
        down = QuantizedSwitchLinear(64, 64, 8, bias=False, group_size=32, bits=4)
        down.set_dtype(mx.float16)
        assert down.scales.dtype == mx.float16

        fused_switch = qwen4_exp._FusedGateUpSwitchGLU(
            down, gu_w, gu_s, gu_b, 32, 4, "affine"
        )
        layer0 = SimpleNamespace(
            linear_attn=SimpleNamespace(in_proj_qkv=dense_in_qkv),
            mlp=SimpleNamespace(switch_mlp=fused_switch),
        )
        layer1 = SimpleNamespace(
            self_attn=SimpleNamespace(q_proj=dense_q_proj),
            mlp=SimpleNamespace(switch_mlp=fused_switch),
        )
        fake_model = qwen4_exp.Model.__new__(qwen4_exp.Model)
        fake_model.language_model = SimpleNamespace(
            model=SimpleNamespace(layers=[layer0, layer1])
        )

        # 1) _model_quant_signature finds the FP16 quantized MoE experts instead of None.
        assert kernel_selfcheck._model_quant_signature(fake_model) == (mx.float16, 4, 32)
        assert kernel_selfcheck._model_matmul_layout(fake_model) == "affine"

        # 2) maybe_run_model_selfcheck passes mx.float16 to run_kernel_selfcheck.
        recorded: list[tuple] = []

        def spy_run(dtype, bits, group_size, **kwargs):
            recorded.append((dtype, bits, group_size, kwargs))
            return {
                "lanes": {mc.LANE: "ok"},
                "dmax": {mc.LANE: 0.0},
                "dtype": str(dtype),
                "bits": bits,
                "group_size": group_size,
                "elapsed_ms": 1.0,
                "cache_hits": [],
            }

        monkeypatch.setattr(kernel_selfcheck, "run_kernel_selfcheck", spy_run)
        report = kernel_selfcheck.maybe_run_model_selfcheck(fake_model)
        assert report is not None
        assert recorded == [
            (
                mx.float16,
                4,
                32,
                {
                    "prism_ternary": False,
                    "flash_next": True,
                    "matmul_layout": "affine",
                },
            )
        ]

        # 3) Fully dense FP16 Flash-Next (no quantized projections at all) also
        #    resolves float16 rather than hardcoding bfloat16.
        dense_layer = SimpleNamespace(
            self_attn=SimpleNamespace(q_proj=dense_q_proj),
            mlp=SimpleNamespace(shared_expert=SimpleNamespace(down_proj=dense_q_proj)),
        )
        dense_model = qwen4_exp.Model.__new__(qwen4_exp.Model)
        dense_model.language_model = SimpleNamespace(
            model=SimpleNamespace(layers=[dense_layer])
        )
        recorded.clear()
        assert kernel_selfcheck._model_quant_signature(dense_model) is None
        kernel_selfcheck.maybe_run_model_selfcheck(dense_model)
        assert recorded[0][0] == mx.float16
        assert recorded[0][1] == 0

        # 4) Non-floating scales (e.g. mxfp8 uint8 scales) on MoE experts with
        #    dense FP16 attention still resolve float16 compute dtype.
        mxfp8_down = SimpleNamespace(
            bits=8,
            group_size=32,
            mode="mxfp8",
            scales=mx.zeros((8, 64, 2), dtype=mx.uint8),
        )
        mxfp8_layer = SimpleNamespace(
            self_attn=SimpleNamespace(q_proj=dense_q_proj),
            mlp=SimpleNamespace(switch_mlp=SimpleNamespace(down_proj=mxfp8_down)),
        )
        mxfp8_model = qwen4_exp.Model.__new__(qwen4_exp.Model)
        mxfp8_model.language_model = SimpleNamespace(
            model=SimpleNamespace(layers=[mxfp8_layer])
        )
        assert kernel_selfcheck._model_quant_signature(mxfp8_model) == (mx.float16, 8, 32)
    finally:
        mx.set_default_device(prev)


def test_mixed_layer_bf16_and_fp16_moe_qualifies_both_dtypes_and_disables_if_either_fails(
    monkeypatch,
):
    """A Flash-Next model with layer 0 BF16 MoE experts and layer 1 FP16 MoE
    experts must collect BOTH compute dtypes across all layers and run
    _check_qwen4_moe_prefill_combine for BOTH BF16 and FP16, disabling the lane
    if either fails."""
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        monkeypatch.setenv("MTPLX_KERNEL_SELFCHECK_CACHE", "0")
        monkeypatch.setattr(
            kernel_selfcheck, "_check_qwen4_hc_prefill_read", lambda _mx, dtype=None: 0.0
        )
        monkeypatch.setattr(
            kernel_selfcheck, "_check_qwen4_gdn_gated_norm", lambda _mx, dtype=None: 0.0
        )
        monkeypatch.setattr(
            kernel_selfcheck, "_check_qwen4_gdn_prefill_prework", lambda _mx, dtype=None: 0.0
        )

        down_bf16 = QuantizedSwitchLinear(64, 64, 8, bias=False, group_size=32, bits=4)
        down_bf16.set_dtype(mx.bfloat16)
        down_fp16 = QuantizedSwitchLinear(64, 64, 8, bias=False, group_size=32, bits=4)
        down_fp16.set_dtype(mx.float16)

        layer0 = SimpleNamespace(
            mlp=SimpleNamespace(switch_mlp=SimpleNamespace(down_proj=down_bf16))
        )
        layer1 = SimpleNamespace(
            mlp=SimpleNamespace(switch_mlp=SimpleNamespace(down_proj=down_fp16))
        )
        mixed_model = qwen4_exp.Model.__new__(qwen4_exp.Model)
        mixed_model.language_model = SimpleNamespace(
            model=SimpleNamespace(layers=[layer0, layer1])
        )

        assert kernel_selfcheck._model_moe_compute_dtypes(mixed_model) == (
            mx.bfloat16,
            mx.float16,
        )

        # 1) Both BF16 and FP16 are probed; both passing -> ok.
        probed_dtypes: list[mx.Dtype] = []

        def ok_probe(_mx, dtype=None):
            probed_dtypes.append(dtype)
            return 0.0

        monkeypatch.setattr(
            kernel_selfcheck, "_check_qwen4_moe_prefill_combine", ok_probe
        )
        report_ok = kernel_selfcheck.maybe_run_model_selfcheck(mixed_model)
        assert report_ok is not None
        assert report_ok["lanes"][mc.LANE] == "ok"
        assert probed_dtypes == [mx.bfloat16, mx.float16]
        assert not lane_disabled(mc.LANE)

        # 2) Layer 0 BF16 passes while Layer 1 FP16 fails -> lane MUST disable!
        probed_dtypes.clear()

        def fail_fp16_only(_mx, dtype=None):
            probed_dtypes.append(dtype)
            if dtype == mx.float16:
                raise RuntimeError("synthetic fp16 layer-1 failure")
            return 0.0

        monkeypatch.setattr(
            kernel_selfcheck, "_check_qwen4_moe_prefill_combine", fail_fp16_only
        )
        kernel_selfcheck._reset_for_tests()
        report_fail = kernel_selfcheck.maybe_run_model_selfcheck(mixed_model)
        assert report_fail is not None
        assert probed_dtypes == [mx.bfloat16, mx.float16]
        assert report_fail["lanes"][mc.LANE] == "fallback"
        assert lane_disabled(mc.LANE)
        assert not mc.enabled()
    finally:
        mx.set_default_device(prev)
