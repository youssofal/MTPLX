"""Kernel gate coverage and tiny-model parity for Qwen4-35B-A3B (qwen4_moe).

Flash-Next-only kernels (fused HC v2, fused GDN out_proj, fused MoE decode and
verify) still hardcode Flash-Next geometry (hidden 2560, hc_lowrank 320, 48
value heads) and must stay closed on qwen4_moe (hidden 2048, hc_lowrank 256,
32 value heads).

The five parameterized Metal kernels (hyper_connection_v3, hc_prefill,
gdn_prefill_prework, gdn_step_fused, gdn_conv_norm single-row and verify-rows)
must open for both Flash-Next and Qwen4-35B-A3B geometries, stay closed on
unsupported geometries, and match the stock eager path end-to-end on a tiny
Qwen4-35B-A3B TextModel in both BF16 and FP16.
"""

from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx import nn

import mtplx.kernels.hyper_connection_v3 as hyper_v3
import mtplx.kernels.moe_glu_decode as moe_glu
from mtplx.attention_context import attention_phase
from mtplx.kernels import (
    gdn_conv_norm,
    gdn_prefill_prework,
    gdn_step_fused,
    hc_prefill,
)
from mtplx.models.qwen4_exp import (
    GatedDeltaNet,
    GatedResidual,
    SigmoidRMSNormGated,
    SparseMoeBlock,
    TextArgs,
    TextModel,
    _FusedGateUpSwitchGLU,
)

_FLASH_NEXT_ONLY_FLAGS = (
    "MTPLX_FUSED_MOE_DECODE",
    "MTPLX_FUSED_MOE_VERIFY",
    "MTPLX_FUSED_HC",
    "MTPLX_FUSED_GDN_OUT",
)

_QWEN4_MOE_KERNEL_FLAGS = (
    "MTPLX_FUSED_HC_V3",
    "MTPLX_FUSED_GDN_STEP",
    "MTPLX_FUSED_GDN_CONVNORM",
    "MTPLX_FUSED_CONVNORM_VERIFY",
    "MTPLX_QWEN4_GDN_PREFILL_PREWORK",
    "MTPLX_QWEN4_HC_PREFILL_READ",
)


def _flags_on(monkeypatch):
    for name in _FLASH_NEXT_ONLY_FLAGS:
        monkeypatch.setenv(name, "1")


def _flags_off(monkeypatch):
    for name in _FLASH_NEXT_ONLY_FLAGS:
        monkeypatch.delenv(name, raising=False)


def _qwen4_moe_kernels_set(monkeypatch, enabled: bool):
    val = "1" if enabled else "0"
    for name in _QWEN4_MOE_KERNEL_FLAGS:
        monkeypatch.setenv(name, val)


def _hc_args(hidden: int, lowrank: int):
    return SimpleNamespace(
        hc_count=4, hidden_size=hidden, hc_lowrank=lowrank, rms_norm_eps=1e-6
    )


@pytest.mark.parametrize(
    ("hidden", "lowrank", "want"), [(2048, 256, False), (2560, 320, True)]
)
def test_fused_hc_read_gate(monkeypatch, hidden, lowrank, want):
    _flags_on(monkeypatch)
    module = GatedResidual(_hc_args(hidden, lowrank))
    hyper_input = mx.zeros(
        (1, 1, 4 * hidden), dtype=module.input_mix_weight_down.weight.dtype
    )
    assert module._fused_read_applies(hyper_input) is want


@pytest.mark.parametrize(
    ("hidden", "lowrank", "want"),
    [
        (2560, 320, True),
        (2048, 256, True),
        (2048, 300, False),
        (1536, 32, False),
        (250, 64, False),
    ],
)
def test_v3_hc_read_gate(monkeypatch, hidden, lowrank, want):
    monkeypatch.setenv("MTPLX_FUSED_HC_V3", "1")
    seen_probe_args = []

    def _probe(hc_count, hidden_size, rank, dtype):
        seen_probe_args.append((hc_count, hidden_size, rank, dtype))
        return True

    monkeypatch.setattr(hyper_v3, "device_supports_hyper_v3", _probe)
    monkeypatch.setattr(hyper_v3, "prepare_v3_pack", lambda module: "pack")
    module = GatedResidual(_hc_args(hidden, lowrank))
    hyper_input = mx.zeros(
        (1, 1, 4 * hidden), dtype=module.input_mix_weight_down.weight.dtype
    )
    assert module._v3_read_applies(hyper_input) is want
    if want:
        assert seen_probe_args == [(4, hidden, lowrank, hyper_input.dtype)]
    else:
        assert seen_probe_args == []


def _fake_gdn(conv_dim: int, key_dim: int, num_v_heads: int):
    return SimpleNamespace(
        training=False,
        conv_dim=conv_dim,
        key_dim=key_dim,
        conv_kernel_size=4,
        head_k_dim=128,
        head_v_dim=128,
        num_k_heads=16,
        num_v_heads=num_v_heads,
        conv1d=SimpleNamespace(
            bias=None, weight=mx.zeros((conv_dim, 4, 1), dtype=mx.bfloat16)
        ),
        norm=SigmoidRMSNormGated(128),
    )


@pytest.mark.parametrize(
    ("conv_dim", "key_dim", "want"),
    [(10240, 2048, True), (8192, 2048, True), (6144, 2048, False), (8192, 1024, False)],
)
def test_gdn_conv_norm_gates(monkeypatch, conv_dim, key_dim, want):
    monkeypatch.setenv("MTPLX_FUSED_GDN_CONVNORM", "1")
    monkeypatch.setenv("MTPLX_FUSED_CONVNORM_VERIFY", "1")
    seen_single = []
    seen_rows = []
    monkeypatch.setattr(
        gdn_conv_norm,
        "device_supports_gdn_conv_norm",
        lambda cd=10240, kd=2048: (seen_single.append((cd, kd)), True)[1],
    )
    monkeypatch.setattr(
        gdn_conv_norm,
        "device_supports_gdn_conv_norm_rows",
        lambda cd=10240, kd=2048: (seen_rows.append((cd, kd)), True)[1],
    )
    fake = _fake_gdn(conv_dim, key_dim, (conv_dim - 2 * key_dim) // 128)
    cache = [mx.zeros((1, 3, conv_dim), dtype=mx.bfloat16), None]
    assert GatedDeltaNet._fused_conv_norm_applies(fake, 1, 1, None, cache) is want
    assert GatedDeltaNet._fused_conv_norm_rows_applies(fake, 1, 3, None, cache) is want
    if want:
        assert seen_single == [(conv_dim, key_dim)]
        assert seen_rows == [(conv_dim, key_dim)]
    else:
        assert seen_single == []
        assert seen_rows == []


@pytest.mark.parametrize(
    ("conv_dim", "key_dim", "num_v_heads", "want"),
    [
        (10240, 2048, 48, True),
        (8192, 2048, 32, True),
        (8192, 2048, 48, False),
        (10240, 2048, 32, False),
        (6144, 2048, 16, False),
    ],
)
def test_gdn_prefill_prework_and_step_gates(
    monkeypatch, conv_dim, key_dim, num_v_heads, want
):
    monkeypatch.setenv("MTPLX_QWEN4_GDN_PREFILL_PREWORK", "1")
    monkeypatch.setenv("MTPLX_FUSED_GDN_STEP", "1")
    seen_key_dims = []
    monkeypatch.setattr(
        gdn_prefill_prework,
        "prework_eligible",
        lambda qkv, cs, cw, *, key_dim: (seen_key_dims.append(key_dim), True)[1],
    )
    fake = _fake_gdn(conv_dim, key_dim, num_v_heads)
    qkv = mx.zeros((1, 64, conv_dim), dtype=mx.bfloat16)
    conv_state = mx.zeros((1, 3, conv_dim), dtype=mx.bfloat16)
    delta_state = mx.zeros((1, num_v_heads, 128, 128), dtype=mx.float32)
    cache = [conv_state, delta_state]

    with attention_phase("prefill"):
        assert (
            GatedDeltaNet._prefill_prework_applies(
                fake, 1, 64, None, cache, qkv, conv_state
            )
            is want
        )
    assert GatedDeltaNet._fused_step_applies(fake, 1, 1, None, cache) is want
    assert seen_key_dims == ([key_dim] if want else [])


@pytest.mark.parametrize(
    ("hidden", "v_heads", "want"),
    [(2048, 32, False), (2048, 48, False), (2560, 32, False), (2560, 48, True)],
)
def test_fused_gdn_out_gate(monkeypatch, hidden, v_heads, want):
    _flags_on(monkeypatch)
    fake = SimpleNamespace(
        hidden_size=hidden,
        num_v_heads=v_heads,
        head_v_dim=128,
        norm=SigmoidRMSNormGated(128),
        out_proj=SimpleNamespace(
            bits=4, group_size=64, weight=mx.zeros((1,), dtype=mx.uint32)
        ),
    )
    assert GatedDeltaNet._fused_out_applies(fake, 1, 1) is want


class _KernelReached(Exception):
    pass


def _fused_moe_block(hidden: int) -> SparseMoeBlock:
    args = TextArgs(
        hidden_size=hidden,
        num_experts=2,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    block = SparseMoeBlock(args)
    nn.quantize(block, group_size=64, bits=4)
    sw = block.switch_mlp
    gate, up = sw.gate_proj, sw.up_proj
    block.switch_mlp = _FusedGateUpSwitchGLU(
        sw.down_proj,
        mx.concatenate([gate.weight, up.weight], axis=1),
        mx.concatenate([gate.scales, up.scales], axis=1),
        mx.concatenate([gate.biases, up.biases], axis=1),
        64,
        4,
        "affine",
    )
    mx.eval(block.parameters())
    return block


@pytest.mark.parametrize(("hidden", "want"), [(2048, False), (2560, True)])
@pytest.mark.parametrize("rows", [1, 3])
def test_fused_moe_gate(monkeypatch, hidden, want, rows):
    _flags_on(monkeypatch)

    def _reached(*args, **kwargs):
        raise _KernelReached

    monkeypatch.setattr(moe_glu, "moe_glu_decode", _reached)
    monkeypatch.setattr(moe_glu, "moe_glu_verify", _reached)
    block = _fused_moe_block(hidden)
    x = mx.random.normal((1, rows, hidden)).astype(mx.bfloat16)
    if want:
        with pytest.raises(_KernelReached):
            block(x)
    else:
        mx.eval(block(x))


def _qwen4_moe_tiny_args() -> TextArgs:
    # Qwen4-35B-A3B text_config widths, shrunk in depth, experts, vocab and
    # the PLE/ngram tables only.
    return TextArgs(
        hidden_size=2048,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        full_attention_interval=4,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        vocab_size=256,
        linear_num_value_heads=32,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_experts=16,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        hc_count=4,
        hc_lowrank=256,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=64,
        indexer_compress_ratio=4,
        ple_layer_ids=[2],
        ngram_vocab_size_base=512,
        heads_per_ngram=8,
        ple_embed_dim=64,
    )


def _prefill_then_decode(model):
    cache = model.make_cache()
    prefill = model(mx.array([[1, 7, 42, 99, 3]]), cache)
    # Decode width (one row) is where the fused decode kernels engage.
    decode = model(mx.array([[250]]), cache)
    mx.eval(prefill, decode)
    return prefill, decode


def test_tiny_qwen4_moe_forward_unchanged_by_fused_flags(monkeypatch):
    import mlx_lm.models.cache as cache_module

    from mtplx.models import qwen4_exp

    # Same cache swap the capture-commit tests use for a bare TextModel.
    monkeypatch.setattr(qwen4_exp, "ArraysCache", cache_module.ArraysCache)
    _qwen4_moe_kernels_set(monkeypatch, False)
    mx.random.seed(0)
    model = TextModel(_qwen4_moe_tiny_args())
    mx.eval(model.parameters())

    _flags_off(monkeypatch)
    ref_prefill, ref_decode = _prefill_then_decode(model)
    _flags_on(monkeypatch)
    got_prefill, got_decode = _prefill_then_decode(model)

    for got, ref in ((got_prefill, ref_prefill), (got_decode, ref_decode)):
        assert got.shape == ref.shape
        assert mx.allclose(got, ref, atol=1e-5, rtol=1e-5).item()


@pytest.mark.skipif(
    not mx.metal.is_available() or mx.default_device().type != mx.DeviceType.gpu,
    reason="Metal GPU required",
)
@pytest.mark.parametrize(
    "dtype",
    [pytest.param(mx.bfloat16, id="bf16"), pytest.param(mx.float16, id="fp16")],
)
def test_tiny_qwen4_moe_five_kernels_e2e_parity(monkeypatch, dtype):
    """End-to-end parity for all 5 parameterized Qwen4-35B-A3B kernels ON vs OFF.

    Exercises prefill (len 64: hc_prefill + gdn_prefill_prework), single-row
    decode (hyper_v3 + gdn_step_fused), and 3-row verify (gdn_conv_norm_rows)
    in both BF16 and FP16.
    """
    import mlx_lm.models.cache as cache_module

    from mtplx.models import qwen4_exp

    monkeypatch.setattr(qwen4_exp, "ArraysCache", cache_module.ArraysCache)
    _flags_off(monkeypatch)

    mx.random.seed(7)
    model = TextModel(_qwen4_moe_tiny_args())
    model.set_dtype(dtype)
    model.eval()
    mx.eval(model.parameters())

    prompt = mx.array([[(i * 17 + 3) % 256 for i in range(64)]], dtype=mx.int32)
    decode_tok = mx.array([[42]], dtype=mx.int32)
    verify_toks = mx.array([[11, 22, 33]], dtype=mx.int32)

    counts = {
        "hc_prefill": 0,
        "gdn_prefill_prework": 0,
        "hyper_v3": 0,
        "gdn_step_fused": 0,
        "gdn_conv_norm_rows": 0,
    }

    orig_hc_prefill = hc_prefill.hc_prefill_read
    orig_prework = gdn_prefill_prework.gdn_prefill_prework
    orig_hyper_v3 = hyper_v3.fused_hyper_read_v3
    orig_step = gdn_step_fused.fused_gdn_step
    orig_rows = gdn_conv_norm.fused_gdn_conv_norm_rows

    def _spy_hc_prefill(*args, **kwargs):
        res = orig_hc_prefill(*args, **kwargs)
        if res is not None:
            counts["hc_prefill"] += 1
        return res

    def _spy_prework(*args, **kwargs):
        counts["gdn_prefill_prework"] += 1
        return orig_prework(*args, **kwargs)

    def _spy_hyper_v3(*args, **kwargs):
        counts["hyper_v3"] += 1
        return orig_hyper_v3(*args, **kwargs)

    def _spy_step(*args, **kwargs):
        counts["gdn_step_fused"] += 1
        return orig_step(*args, **kwargs)

    def _spy_rows(*args, **kwargs):
        counts["gdn_conv_norm_rows"] += 1
        return orig_rows(*args, **kwargs)

    monkeypatch.setattr(hc_prefill, "hc_prefill_read", _spy_hc_prefill)
    monkeypatch.setattr(gdn_prefill_prework, "gdn_prefill_prework", _spy_prework)
    monkeypatch.setattr(hyper_v3, "fused_hyper_read_v3", _spy_hyper_v3)
    monkeypatch.setattr(gdn_step_fused, "fused_gdn_step", _spy_step)
    monkeypatch.setattr(gdn_conv_norm, "fused_gdn_conv_norm_rows", _spy_rows)

    def _run_sequence():
        cache = model.make_cache()
        with attention_phase("prefill"):
            out_prefill = model(prompt, cache)
        with attention_phase("ar_decode"):
            out_decode = model(decode_tok, cache)
        with attention_phase("decode_verify"):
            out_verify = model(verify_toks, cache)
        mx.eval(out_prefill, out_decode, out_verify)
        return out_prefill, out_decode, out_verify

    _qwen4_moe_kernels_set(monkeypatch, False)
    ref_prefill, ref_decode, ref_verify = _run_sequence()
    assert all(v == 0 for v in counts.values()), f"kernels fired while off: {counts}"

    _qwen4_moe_kernels_set(monkeypatch, True)
    got_prefill, got_decode, got_verify = _run_sequence()
    for name, fired in counts.items():
        assert fired > 0, f"expected {name} to fire for dtype={dtype}, counts={counts}"

    # Prefill kernels (hc_prefill + gdn_prefill_prework) are exact vs eager.
    prefill_err = (
        mx.abs(got_prefill.astype(mx.float32) - ref_prefill.astype(mx.float32))
        .max()
        .item()
    )
    assert prefill_err == 0.0, f"prefill {dtype} max abs err {prefill_err}"

    # Decode (hyper_v3 8-bit HC pack + gdn_step_fused) and 3-row verify
    # (gdn_conv_norm_rows after decode state): bounded float tolerance.
    tol = 2e-2 if dtype == mx.bfloat16 else 5e-3
    for phase_name, got, ref in (
        ("decode", got_decode, ref_decode),
        ("verify", got_verify, ref_verify),
    ):
        assert got.shape == ref.shape and got.dtype == dtype
        got_f = got.astype(mx.float32)
        ref_f = ref.astype(mx.float32)
        assert mx.isfinite(got_f).all().item()
        scale = max(1.0, mx.abs(ref_f).max().item())
        rel_err = (mx.abs(got_f - ref_f) / scale).max().item()
        assert rel_err < tol, (
            f"{phase_name} {dtype} rel err {rel_err:.5f} >= {tol} "
            f"(max_abs={mx.abs(got_f - ref_f).max().item():.5f}, scale={scale:.3f})"
        )


def test_sanitize_fusion_layout_follows_hidden_size():
    """The sanitize-time fusions read bits/group_size from the live hidden.

    A hard-coded 2560 turned a 4-bit/g32 pack of the 2048-wide Qwen4-35B-A3B
    into bits=3/group=40 and gather_qmm refused it at warmup.
    """
    from types import SimpleNamespace

    from mtplx.models.qwen4_exp import _affine_layout, _fusion_hidden_size

    # 4-bit g32 and 8-bit g64 at both widths: words = k_in * bits / 32.
    for k_in in (2048, 2560):
        assert _affine_layout(k_in * 4 // 32, k_in // 32, k_in) == (4, 32)
        assert _affine_layout(k_in * 8 // 32, k_in // 64, k_in) == (8, 64)
    # The bug: a 2048-wide 4/32 pack read with k_in 2560 is not a valid layout.
    assert _affine_layout(256, 64, 2560) is None
    assert _affine_layout(256, 64, None) is None

    vlm = SimpleNamespace(
        language_model=SimpleNamespace(args=SimpleNamespace(hidden_size=2048))
    )
    assert _fusion_hidden_size(vlm) == 2048
    text = SimpleNamespace(args=SimpleNamespace(hidden_size=2560))
    assert _fusion_hidden_size(text) == 2560
    assert _fusion_hidden_size(SimpleNamespace()) is None


def _tiny_sanitize_fusion_args(hidden: int = 512) -> TextArgs:
    return TextArgs(
        hidden_size=hidden,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        full_attention_interval=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=256,
        linear_num_value_heads=8,
        linear_num_key_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        hc_count=4,
        hc_lowrank=64,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=32,
        indexer_compress_ratio=4,
        ple_layer_ids=[],
        ngram_vocab_size_base=128,
        heads_per_ngram=4,
        ple_embed_dim=64,
    )


@pytest.mark.parametrize(
    ("bits", "group_size"),
    [pytest.param(4, 32, id="4bit_g32"), pytest.param(8, 64, id="8bit_g64")],
)
def test_quantized_tiny_model_sanitize_fusions_non_2560(monkeypatch, bits, group_size):
    """Real nn.quantize + all 3 sanitize fusions at hidden=512 (!= 2560).

    Verifies exact (bits, group_size) inference (never 3-bit/g40) and numeric
    parity against the unfused quantized model across prefill and decode.
    """
    from dataclasses import asdict

    import mlx_lm.models.cache as cache_module
    from mlx.utils import tree_flatten

    from mtplx.models import qwen4_exp

    monkeypatch.setattr(qwen4_exp, "ArraysCache", cache_module.ArraysCache)
    _flags_off(monkeypatch)
    _qwen4_moe_kernels_set(monkeypatch, False)
    monkeypatch.setenv("MTPLX_FUSED_GATE_UP", "1")
    monkeypatch.setenv("MTPLX_FUSED_GDN_INPROJ", "1")
    monkeypatch.setenv("MTPLX_FUSED_QSA_QKV", "1")

    text_args = _tiny_sanitize_fusion_args(hidden=512)
    assert text_args.hidden_size != 2560
    model_args = qwen4_exp.ModelArgs(
        model_type="qwen4_moe", text_config=asdict(text_args)
    )

    def _quant_predicate(_path, module):
        return (
            hasattr(module, "to_quantized")
            and hasattr(module, "weight")
            and module.weight.shape[-1] % group_size == 0
        )

    mx.random.seed(123)
    unfused = qwen4_exp.Model(model_args)
    unfused.set_dtype(mx.bfloat16)
    unfused.eval()
    nn.quantize(
        unfused, group_size=group_size, bits=bits, class_predicate=_quant_predicate
    )
    mx.eval(unfused.parameters())

    raw_weights = dict(tree_flatten(unfused.parameters()))

    fused = qwen4_exp.Model(model_args)
    fused.set_dtype(mx.bfloat16)
    fused.eval()
    nn.quantize(
        fused, group_size=group_size, bits=bits, class_predicate=_quant_predicate
    )

    fused_weights = qwen4_exp._fuse_gate_up_sanitize(fused, dict(raw_weights))
    fused_weights = qwen4_exp._fuse_gdn_in_proj_sanitize(fused, fused_weights)
    fused_weights = qwen4_exp._fuse_qsa_qkv_sanitize(fused, fused_weights)
    fused.load_weights(list(fused_weights.items()), strict=True)
    mx.eval(fused.parameters())

    for layer in fused.layers:
        sw = layer.mlp.switch_mlp
        sh = layer.mlp.shared_expert
        assert isinstance(sw, qwen4_exp._FusedGateUpSwitchGLU)
        assert isinstance(sh, qwen4_exp._FusedGateUpMLP)
        assert (sw.bits, sw.group_size) == (bits, group_size)
        assert (sh.bits, sh.group_size) == (bits, group_size)
        assert (sw.bits, sw.group_size) != (3, 40)

    gdn = fused.layers[0].linear_attn
    assert isinstance(getattr(gdn, "in_proj_fused", None), qwen4_exp._FusedGDNInProj)
    assert (gdn.in_proj_fused.bits, gdn.in_proj_fused.group_size) == (bits, group_size)
    for sub in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
        assert not hasattr(gdn, sub)

    attn = fused.layers[1].self_attn
    assert isinstance(getattr(attn, "qkv_fused", None), qwen4_exp._FusedGDNInProj)
    assert (attn.qkv_fused.bits, attn.qkv_fused.group_size) == (bits, group_size)
    for sub in ("q_proj", "k_proj", "v_proj"):
        assert not hasattr(attn, sub)
    assert not hasattr(attn.indexer, "index_qk_proj")

    # Module-level bit-exact parity for every fused projection vs unfused quantized.
    x_probe = mx.random.normal((1, 4, text_args.hidden_size)).astype(mx.bfloat16)
    mx.eval(x_probe)

    gdn_unfused = unfused.layers[0].linear_attn
    ref_gdn = (
        gdn_unfused.in_proj_qkv(x_probe),
        gdn_unfused.in_proj_z(x_probe),
        gdn_unfused.in_proj_b(x_probe),
        gdn_unfused.in_proj_a(x_probe),
    )
    got_gdn = gdn.in_proj_fused(x_probe)
    mx.eval(*ref_gdn, *got_gdn)
    for got_t, ref_t in zip(got_gdn, ref_gdn):
        assert mx.array_equal(got_t, ref_t).item()

    attn_unfused = unfused.layers[1].self_attn
    ref_qkv = (
        attn_unfused.q_proj(x_probe),
        attn_unfused.k_proj(x_probe),
        attn_unfused.v_proj(x_probe),
        attn_unfused.indexer.index_qk_proj(x_probe),
    )
    got_qkv = attn.qkv_fused(x_probe)
    mx.eval(*ref_qkv, *got_qkv)
    for got_t, ref_t in zip(got_qkv, ref_qkv):
        assert mx.array_equal(got_t, ref_t).item()

    for idx in range(len(fused.layers)):
        ref_mlp = unfused.layers[idx].mlp(x_probe)
        got_mlp = fused.layers[idx].mlp(x_probe)
        mx.eval(ref_mlp, got_mlp)
        assert mx.array_equal(got_mlp, ref_mlp).item()

    # Full Model prefill + decode bit-exact parity.
    ref_prefill, ref_decode = _prefill_then_decode(unfused)
    got_prefill, got_decode = _prefill_then_decode(fused)
    for got, ref in ((got_prefill, ref_prefill), (got_decode, ref_decode)):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        assert mx.isfinite(got.astype(mx.float32)).all().item()
        assert mx.array_equal(got, ref).item()
