# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU Class-A tests for default-on QSA QKV fusion and QProduct unsplit GDN/QKV wiring."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import pytest

from mtplx.attention_context import vision_rope
from mtplx.kernels import gdn_deferred_verify
import mtplx.kernels.qwen4_qproduct as qp
from mtplx.models import qwen4_exp


@pytest.fixture(scope="module", autouse=True)
def _cpu_device_guard():
    """Keep all ops on CPU and restore the previous default device after the module."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _bit_equal(a: mx.array, b: mx.array) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    view_dtype = {2: mx.uint16, 4: mx.uint32}.get(a.dtype.size)
    if view_dtype is None:
        return bool(mx.array_equal(a, b).item())
    return bool(mx.array_equal(a.view(view_dtype), b.view(view_dtype)).item())


def _tiny_text_args(*, with_indexer: bool = True, hidden_size: int = 128) -> qwen4_exp.TextArgs:
    return qwen4_exp.TextArgs(
        model_type="qwen4_exp_text",
        vocab_size=64,
        hidden_size=hidden_size,
        num_hidden_layers=1,
        layer_types=["indexed_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        intermediate_size=128,
        indexer_n_heads=2 if with_indexer else 0,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=8,
        indexer_compress_ratio=2,
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
    )


def _make_qpack(
    out_rows: int,
    in_cols: int,
    *,
    bits: int,
    group_size: int,
    dtype: mx.Dtype,
    seed: int,
) -> tuple[mx.array, mx.array, mx.array]:
    w_dense = (mx.random.normal((out_rows, in_cols), key=mx.random.key(seed)) * 0.04).astype(dtype)
    w, s, b = mx.quantize(w_dense, group_size=group_size, bits=bits, mode="affine")
    mx.eval(w, s, b)
    return w, s, b


def _make_tiny_model(
    *,
    with_indexer: bool = True,
    hidden_size: int = 128,
    quantization: dict | None = None,
) -> qwen4_exp.Model:
    t_args = _tiny_text_args(with_indexer=with_indexer, hidden_size=hidden_size)
    m_args = qwen4_exp.ModelArgs(
        model_type="qwen4_exp",
        text_config=dataclasses.asdict(t_args),
        quantization=quantization,
    )
    return qwen4_exp.Model(m_args)


def _build_attn_weight_dict(
    model: qwen4_exp.Model,
    *,
    q_spec: tuple[int, int, mx.Dtype],
    k_spec: tuple[int, int, mx.Dtype] | None = None,
    v_spec: tuple[int, int, mx.Dtype] | None = None,
    idx_spec: tuple[int, int, mx.Dtype] | None = None,
    prefix: str = "language_model.model.layers.0.self_attn",
) -> dict[str, mx.array]:
    k_spec = k_spec or q_spec
    v_spec = v_spec or q_spec
    hidden = int(model.language_model.args.hidden_size)
    attn = model.layers[0].self_attn
    weights: dict[str, mx.array] = {}
    specs = [
        ("q_proj", attn.n_heads * attn.head_dim * 2, q_spec, 101),
        ("k_proj", attn.n_kv_heads * attn.head_dim, k_spec, 202),
        ("v_proj", attn.n_kv_heads * attn.head_dim, v_spec, 303),
    ]
    if idx_spec is not None and attn.indexer is not None:
        idx_rows = (attn.indexer.n_heads + attn.indexer.kv_heads) * attn.indexer.head_dim
        specs.append(("indexer.index_qk_proj", idx_rows, idx_spec, 404))
    for sub, rows, (bits, gs, dt), seed in specs:
        w, s, b = _make_qpack(rows, hidden, bits=bits, group_size=gs, dtype=dt, seed=seed)
        weights[f"{prefix}.{sub}.weight"] = w
        weights[f"{prefix}.{sub}.scales"] = s
        weights[f"{prefix}.{sub}.biases"] = b
    return weights


def _fake_cpu_qproduct_kernel(call_log: list[dict]):
    """Pure-CPU substitute for mx.fast.metal_kernel that records launch args."""

    def _run(
        *,
        inputs,
        template,
        grid,
        threadgroup,
        output_shapes,
        output_dtypes,
    ):
        x2, w, s, b = inputs
        tpl = dict(template)
        call_log.append(
            {
                "x_shape": tuple(int(d) for d in x2.shape),
                "x_dtype": x2.dtype,
                "template": tpl,
                "grid": grid,
                "threadgroup": threadgroup,
                "output_shapes": output_shapes,
                "output_dtypes": output_dtypes,
            }
        )
        y = mx.quantized_matmul(
            x2,
            w,
            scales=s,
            biases=b,
            transpose=True,
            group_size=int(tpl["G"]),
            bits=int(tpl["BITS"]),
            mode="affine",
        )
        return [y.astype(output_dtypes[0])]

    return _run


# ---------------------------------------------------------------------------
# 1. MTPLX_FUSED_QSA_QKV default-ON gate and sanitize matching rules
# ---------------------------------------------------------------------------


def test_fused_qsa_qkv_default_on_and_kill_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MTPLX_FUSED_QSA_QKV", raising=False)
    assert qwen4_exp._fused_qsa_qkv_enabled() is True

    for val in ("", "   ", "1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv("MTPLX_FUSED_QSA_QKV", val)
        assert qwen4_exp._fused_qsa_qkv_enabled() is True, repr(val)

    for val in ("0", "false", "FALSE", "no", "off"):
        monkeypatch.setenv("MTPLX_FUSED_QSA_QKV", val)
        assert qwen4_exp._fused_qsa_qkv_enabled() is False, repr(val)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("bits,group_size", [(8, 64), (4, 32), (4, 64)], ids=["q8g64", "q4g32", "q4g64"])
def test_fuse_qsa_qkv_sanitize_4way_default_on_and_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
    dtype: mx.Dtype,
    bits: int,
    group_size: int,
) -> None:
    monkeypatch.delenv("MTPLX_FUSED_QSA_QKV", raising=False)
    model = _make_tiny_model(quantization={"bits": bits, "group_size": group_size, "mode": "affine"})
    prefix = "language_model.model.layers.0.self_attn"

    raw = {k: v.astype(dtype) for k, v in tree_flatten(model.parameters())}
    for sub in ("q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"):
        raw.pop(f"{prefix}.{sub}.weight", None)
    raw.update(
        _build_attn_weight_dict(
            model,
            q_spec=(bits, group_size, dtype),
            idx_spec=(bits, group_size, dtype),
            prefix=prefix,
        )
    )

    out = model.sanitize(raw)
    attn = model.layers[0].self_attn
    assert isinstance(attn.qkv_fused, qwen4_exp._FusedGDNInProj)
    assert attn.qkv_fused.bits == bits
    assert attn.qkv_fused.group_size == group_size
    assert attn.qkv_fused.mode == "affine"
    assert attn.qkv_fused._splits == [256, 320, 384]
    assert not hasattr(attn, "q_proj")
    assert not hasattr(attn, "k_proj")
    assert not hasattr(attn, "v_proj")
    assert not hasattr(attn.indexer, "index_qk_proj")
    assert out[f"{prefix}.qkv_fused.scales"].dtype == dtype
    assert out[f"{prefix}.qkv_fused.biases"].dtype == dtype
    assert tuple(out[f"{prefix}.qkv_fused.weight"].shape)[0] == 480

    # Strict weight load mirrors mlx_lm.utils.load_model without missing/extra keys.
    model.load_weights(list(out.items()), strict=True)
    mx.eval(model.parameters())


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16], ids=["fp16", "bf16"])
def test_fuse_qsa_qkv_sanitize_3way_when_indexer_differs_and_kill_switch(
    monkeypatch: pytest.MonkeyPatch,
    dtype: mx.Dtype,
) -> None:
    monkeypatch.delenv("MTPLX_FUSED_QSA_QKV", raising=False)
    prefix = "language_model.model.layers.0.self_attn"

    # Bare-Speed / Opt-Speed pattern: Q4 q/k/v + Q8/g64 indexer.index_qk_proj -> 3-way fuse.
    model = _make_tiny_model(quantization={"bits": 4, "group_size": 32, "mode": "affine"})
    weights = _build_attn_weight_dict(
        model,
        q_spec=(4, 32, dtype),
        idx_spec=(8, 64, dtype),
        prefix=prefix,
    )
    out = qwen4_exp._fuse_qsa_qkv_sanitize(model, dict(weights))
    attn = model.layers[0].self_attn
    assert isinstance(attn.qkv_fused, qwen4_exp._FusedGDNInProj)
    assert attn.qkv_fused._splits == [256, 320]
    assert attn.qkv_fused.bits == 4 and attn.qkv_fused.group_size == 32
    assert hasattr(attn.indexer, "index_qk_proj")
    assert f"{prefix}.indexer.index_qk_proj.weight" in out
    assert f"{prefix}.q_proj.weight" not in out

    # Explicit kill switch leaves everything unfused.
    monkeypatch.setenv("MTPLX_FUSED_QSA_QKV", "0")
    model_off = _make_tiny_model(quantization={"bits": 8, "group_size": 64, "mode": "affine"})
    weights_off = _build_attn_weight_dict(
        model_off,
        q_spec=(8, 64, dtype),
        idx_spec=(8, 64, dtype),
        prefix=prefix,
    )
    out_off = qwen4_exp._fuse_qsa_qkv_sanitize(model_off, dict(weights_off))
    assert not hasattr(model_off.layers[0].self_attn, "qkv_fused")
    assert f"{prefix}.q_proj.weight" in out_off
    assert f"{prefix}.qkv_fused.weight" not in out_off


def test_fuse_qsa_qkv_sanitize_guards_mixed_bits_group_dtype_mode_bias_and_signs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MTPLX_FUSED_QSA_QKV", raising=False)
    prefix = "language_model.model.layers.0.self_attn"

    # 1. Mixed bits among q/k/v -> stay stock.
    m_bits = _make_tiny_model()
    w_bits = _build_attn_weight_dict(
        m_bits, q_spec=(8, 64, mx.float16), k_spec=(4, 64, mx.float16), v_spec=(4, 64, mx.float16)
    )
    out_bits = qwen4_exp._fuse_qsa_qkv_sanitize(m_bits, dict(w_bits))
    assert not hasattr(m_bits.layers[0].self_attn, "qkv_fused")
    assert f"{prefix}.q_proj.weight" in out_bits

    # 2. Mixed group_size among q/k/v -> stay stock.
    m_gs = _make_tiny_model()
    w_gs = _build_attn_weight_dict(
        m_gs, q_spec=(4, 32, mx.bfloat16), k_spec=(4, 64, mx.bfloat16), v_spec=(4, 64, mx.bfloat16)
    )
    out_gs = qwen4_exp._fuse_qsa_qkv_sanitize(m_gs, dict(w_gs))
    assert not hasattr(m_gs.layers[0].self_attn, "qkv_fused")
    assert f"{prefix}.q_proj.weight" in out_gs

    # 3. Mixed scale dtype among q/k/v -> stay stock (no silent promotion to float32).
    m_dt = _make_tiny_model()
    w_dt = _build_attn_weight_dict(
        m_dt, q_spec=(8, 64, mx.float16), k_spec=(8, 64, mx.bfloat16), v_spec=(8, 64, mx.float16)
    )
    out_dt = qwen4_exp._fuse_qsa_qkv_sanitize(m_dt, dict(w_dt))
    assert not hasattr(m_dt.layers[0].self_attn, "qkv_fused")
    assert f"{prefix}.q_proj.weight" in out_dt

    # 4. Mixed scale dtype on indexer only -> 3-way fuse in float16, keep bfloat16 indexer separate.
    m_idt = _make_tiny_model()
    w_idt = _build_attn_weight_dict(
        m_idt, q_spec=(8, 64, mx.float16), idx_spec=(8, 64, mx.bfloat16)
    )
    out_idt = qwen4_exp._fuse_qsa_qkv_sanitize(m_idt, dict(w_idt))
    assert isinstance(m_idt.layers[0].self_attn.qkv_fused, qwen4_exp._FusedGDNInProj)
    assert out_idt[f"{prefix}.qkv_fused.scales"].dtype == mx.float16
    assert m_idt.layers[0].self_attn.qkv_fused._splits == [256, 320]
    assert out_idt[f"{prefix}.indexer.index_qk_proj.scales"].dtype == mx.bfloat16

    # 5. scales.dtype != biases.dtype -> stay stock.
    m_sb = _make_tiny_model()
    w_sb = _build_attn_weight_dict(m_sb, q_spec=(8, 64, mx.float16))
    w_sb[f"{prefix}.q_proj.biases"] = w_sb[f"{prefix}.q_proj.biases"].astype(mx.bfloat16)
    qwen4_exp._fuse_qsa_qkv_sanitize(m_sb, dict(w_sb))
    assert not hasattr(m_sb.layers[0].self_attn, "qkv_fused")

    # 6. Non-affine quantization mode (top-level and per-module indexer override).
    m_mode = _make_tiny_model(quantization={"mode": "mxfp4", "bits": 4, "group_size": 32})
    w_mode = _build_attn_weight_dict(m_mode, q_spec=(4, 32, mx.bfloat16))
    qwen4_exp._fuse_qsa_qkv_sanitize(m_mode, dict(w_mode))
    assert not hasattr(m_mode.layers[0].self_attn, "qkv_fused")

    m_imode = _make_tiny_model(
        quantization={
            "mode": "affine",
            f"{prefix}.indexer.index_qk_proj": {"mode": "mxfp4"},
        }
    )
    w_imode = _build_attn_weight_dict(
        m_imode, q_spec=(4, 32, mx.bfloat16), idx_spec=(4, 32, mx.bfloat16)
    )
    out_imode = qwen4_exp._fuse_qsa_qkv_sanitize(m_imode, dict(w_imode))
    assert m_imode.layers[0].self_attn.qkv_fused._splits == [256, 320]
    assert f"{prefix}.indexer.index_qk_proj.weight" in out_imode

    # 7. hadamard_in_signs or bias on q_proj skips layer; on indexer keeps 3-way fuse.
    for extra_suffix in ("bias", "hadamard_in_signs"):
        m_qextra = _make_tiny_model()
        w_qextra = _build_attn_weight_dict(
            m_qextra, q_spec=(8, 64, mx.float16), idx_spec=(8, 64, mx.float16)
        )
        w_qextra[f"{prefix}.q_proj.{extra_suffix}"] = mx.ones((128,), dtype=mx.int8)
        qwen4_exp._fuse_qsa_qkv_sanitize(m_qextra, dict(w_qextra))
        assert not hasattr(m_qextra.layers[0].self_attn, "qkv_fused")

        m_iextra = _make_tiny_model()
        w_iextra = _build_attn_weight_dict(
            m_iextra, q_spec=(8, 64, mx.float16), idx_spec=(8, 64, mx.float16)
        )
        w_iextra[f"{prefix}.indexer.index_qk_proj.{extra_suffix}"] = mx.ones((96,), dtype=mx.int8)
        out_iextra = qwen4_exp._fuse_qsa_qkv_sanitize(m_iextra, dict(w_iextra))
        assert m_iextra.layers[0].self_attn.qkv_fused._splits == [256, 320]
        assert f"{prefix}.indexer.index_qk_proj.{extra_suffix}" in out_iextra

    # 8. Attention without indexer, and .mtp. prefix -> stay stock.
    m_noidx = _make_tiny_model(with_indexer=False)
    w_noidx = _build_attn_weight_dict(m_noidx, q_spec=(8, 64, mx.bfloat16))
    qwen4_exp._fuse_qsa_qkv_sanitize(m_noidx, dict(w_noidx))
    assert not hasattr(m_noidx.layers[0].self_attn, "qkv_fused")

    m_mtp = _make_tiny_model()
    mtp_prefix = "language_model.mtp.layers.0.self_attn"
    w_mtp = _build_attn_weight_dict(m_mtp, q_spec=(8, 64, mx.bfloat16), prefix=mtp_prefix)
    out_mtp = qwen4_exp._fuse_qsa_qkv_sanitize(m_mtp, dict(w_mtp))
    assert not hasattr(m_mtp.layers[0].self_attn, "qkv_fused")
    assert f"{mtp_prefix}.q_proj.weight" in out_mtp


# ---------------------------------------------------------------------------
# 2. Class-A bit-exact Attention parity (FP16 + BF16, text + vision + batched)
# ---------------------------------------------------------------------------


def _build_quantized_attention_pair(
    *,
    dtype: mx.Dtype,
    qkv_bits: int,
    qkv_gs: int,
    idx_bits: int,
    idx_gs: int,
) -> tuple[qwen4_exp.Attention, qwen4_exp.Attention]:
    t_args = _tiny_text_args(with_indexer=True, hidden_size=128)
    m_ref = _make_tiny_model(quantization={"bits": qkv_bits, "group_size": qkv_gs, "mode": "affine"})
    m_fus = _make_tiny_model(quantization={"bits": qkv_bits, "group_size": qkv_gs, "mode": "affine"})
    prefix = "language_model.model.layers.0.self_attn"

    base_attn = qwen4_exp.Attention(t_args)
    mx.random.seed(17)
    base_attn.q_norm.weight = (1.0 + mx.random.normal(base_attn.q_norm.weight.shape) * 0.05).astype(dtype)
    base_attn.k_norm.weight = (1.0 + mx.random.normal(base_attn.k_norm.weight.shape) * 0.05).astype(dtype)
    base_attn.indexer.q_layernorm.weight = (
        1.0 + mx.random.normal(base_attn.indexer.q_layernorm.weight.shape) * 0.05
    ).astype(dtype)
    base_attn.indexer.k_layernorm.weight = (
        1.0 + mx.random.normal(base_attn.indexer.k_layernorm.weight.shape) * 0.05
    ).astype(dtype)
    base_attn.o_proj.weight = (mx.random.normal(base_attn.o_proj.weight.shape) * 0.04).astype(dtype)

    qweights = _build_attn_weight_dict(
        m_ref,
        q_spec=(qkv_bits, qkv_gs, dtype),
        idx_spec=(idx_bits, idx_gs, dtype),
        prefix=prefix,
    )

    def _populate_ref(attn: qwen4_exp.Attention) -> None:
        attn.q_norm.weight = base_attn.q_norm.weight
        attn.k_norm.weight = base_attn.k_norm.weight
        attn.indexer.q_layernorm.weight = base_attn.indexer.q_layernorm.weight
        attn.indexer.k_layernorm.weight = base_attn.indexer.k_layernorm.weight
        attn.o_proj.weight = base_attn.o_proj.weight
        for name, b, gs in (
            ("q_proj", qkv_bits, qkv_gs),
            ("k_proj", qkv_bits, qkv_gs),
            ("v_proj", qkv_bits, qkv_gs),
        ):
            ql = nn.QuantizedLinear.from_linear(getattr(attn, name), group_size=gs, bits=b, mode="affine")
            ql.weight = qweights[f"{prefix}.{name}.weight"]
            ql.scales = qweights[f"{prefix}.{name}.scales"]
            ql.biases = qweights[f"{prefix}.{name}.biases"]
            setattr(attn, name, ql)
        iql = nn.QuantizedLinear.from_linear(
            attn.indexer.index_qk_proj, group_size=idx_gs, bits=idx_bits, mode="affine"
        )
        iql.weight = qweights[f"{prefix}.indexer.index_qk_proj.weight"]
        iql.scales = qweights[f"{prefix}.indexer.index_qk_proj.scales"]
        iql.biases = qweights[f"{prefix}.indexer.index_qk_proj.biases"]
        attn.indexer.index_qk_proj = iql

    _populate_ref(m_ref.layers[0].self_attn)
    m_fus.layers[0].self_attn.q_norm.weight = base_attn.q_norm.weight
    m_fus.layers[0].self_attn.k_norm.weight = base_attn.k_norm.weight
    m_fus.layers[0].self_attn.indexer.q_layernorm.weight = base_attn.indexer.q_layernorm.weight
    m_fus.layers[0].self_attn.indexer.k_layernorm.weight = base_attn.indexer.k_layernorm.weight
    m_fus.layers[0].self_attn.o_proj.weight = base_attn.o_proj.weight
    fused_dict = qwen4_exp._fuse_qsa_qkv_sanitize(m_fus, dict(qweights))
    af = m_fus.layers[0].self_attn
    af.qkv_fused.weight = fused_dict[f"{prefix}.qkv_fused.weight"]
    af.qkv_fused.scales = fused_dict[f"{prefix}.qkv_fused.scales"]
    af.qkv_fused.biases = fused_dict[f"{prefix}.qkv_fused.biases"]
    if f"{prefix}.indexer.index_qk_proj.weight" in fused_dict:
        iql = nn.QuantizedLinear.from_linear(
            af.indexer.index_qk_proj, group_size=idx_gs, bits=idx_bits, mode="affine"
        )
        iql.weight = fused_dict[f"{prefix}.indexer.index_qk_proj.weight"]
        iql.scales = fused_dict[f"{prefix}.indexer.index_qk_proj.scales"]
        iql.biases = fused_dict[f"{prefix}.indexer.index_qk_proj.biases"]
        af.indexer.index_qk_proj = iql
    mx.eval(m_ref.layers[0].self_attn.parameters(), af.parameters())
    return m_ref.layers[0].self_attn, af


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize(
    "qkv_bits,qkv_gs,idx_bits,idx_gs,want_splits",
    [
        (8, 64, 8, 64, [256, 320, 384]),  # 4-way (Opt-Quality)
        (4, 32, 8, 64, [256, 320]),       # 3-way (Opt-Speed)
        (4, 64, 8, 64, [256, 320]),       # 3-way (Bare-Speed)
    ],
    ids=["4way_q8", "3way_q4g32_idxq8", "3way_q4g64_idxq8"],
)
def test_attention_text_vision_and_batched_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
    dtype: mx.Dtype,
    qkv_bits: int,
    qkv_gs: int,
    idx_bits: int,
    idx_gs: int,
    want_splits: list[int],
) -> None:
    monkeypatch.delenv("MTPLX_FUSED_QSA_QKV", raising=False)
    ref_attn, fus_attn = _build_quantized_attention_pair(
        dtype=dtype,
        qkv_bits=qkv_bits,
        qkv_gs=qkv_gs,
        idx_bits=idx_bits,
        idx_gs=idx_gs,
    )
    ref_attn.eval()
    fus_attn.eval()
    assert fus_attn.qkv_fused._splits == want_splits

    # Text: prefill past sparse threshold (budget=8, ratio=2), decode_m1 (S=1), verify (S=4, S=6).
    c_ref = qwen4_exp.QSACache(compress_ratio=2)
    c_fus = qwen4_exp.QSACache(compress_ratio=2)
    for step, s_len in enumerate((12, 1, 4, 6)):
        x = (mx.random.normal((1, s_len, 128), key=mx.random.key(700 + step)) * 0.2).astype(dtype)
        y_ref = ref_attn(x, c_ref)
        y_fus = fus_attn(x, c_fus)
        mx.eval(y_ref, y_fus)
        assert _bit_equal(y_ref, y_fus), f"text mismatch at step={step}, S={s_len}, dtype={dtype}"

    # Vision M-RoPE: overlapping image table (pos 0..9) followed by text continuation (delta=-4).
    pos_t = mx.array([0, 0, 1, 1, 1, 1, 2, 2, 3, 4], dtype=mx.int32)
    pos_h = mx.array([0, 1, 0, 0, 1, 1, 0, 1, 3, 4], dtype=mx.int32)
    pos_w = mx.array([0, 1, 0, 1, 0, 1, 0, 1, 3, 4], dtype=mx.int32)
    table = mx.stack([pos_t, pos_h, pos_w], axis=0)  # [3, 10]
    vc_ref = qwen4_exp.QSACache(compress_ratio=2)
    vc_fus = qwen4_exp.QSACache(compress_ratio=2)
    with vision_rope(table, delta=-4):
        for step, s_len in enumerate((10, 1, 4)):
            x = (mx.random.normal((1, s_len, 128), key=mx.random.key(800 + step)) * 0.2).astype(dtype)
            y_ref = ref_attn(x, vc_ref)
            y_fus = fus_attn(x, vc_fus)
            mx.eval(y_ref, y_fus)
            assert _bit_equal(y_ref, y_fus), f"vision mismatch at step={step}, S={s_len}, dtype={dtype}"

    # Batched ragged QSA cache (B=2, crossing sparse threshold).
    bc_ref = qwen4_exp.BatchedQSACache(batch_size=2, compress_ratio=2)
    bc_fus = qwen4_exp.BatchedQSACache(batch_size=2, compress_ratio=2)
    for step, s_len in enumerate((10, 1, 3)):
        x = (mx.random.normal((2, s_len, 128), key=mx.random.key(900 + step)) * 0.2).astype(dtype)
        y_ref = ref_attn(x, bc_ref)
        y_fus = fus_attn(x, bc_fus)
        mx.eval(y_ref, y_fus)
        assert _bit_equal(y_ref, y_fus), f"batched mismatch at step={step}, S={s_len}, dtype={dtype}"


# ---------------------------------------------------------------------------
# 3. QProductFusedProjection.forward_unsplit + deferred_gdn_verify wiring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16], ids=["fp16", "bf16"])
def test_qproduct_fused_forward_unsplit_dispatches_kernel_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
    dtype: mx.Dtype,
) -> None:
    call_log: list[dict] = []
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(qp, "_kernel", lambda: _fake_cpu_qproduct_kernel(call_log))

    # Minimal 8-bit fused module with aligned shape (N=256, K=256) and fenced=False
    # so plans cover M=1..16 cleanly without allocating a large buffer on CPU.
    w, s, b = _make_qpack(256, 256, bits=8, group_size=64, dtype=dtype, seed=55)
    raw_fused = qwen4_exp._FusedGDNInProj(w, s, b, 64, 8, "affine", [128, 192, 224])
    wrapped = qp.QProductFusedProjection.wrap(raw_fused, fenced=False, nax_gpu=True)

    qp.reset_stats()
    x_hit = (mx.random.normal((1, 8, 256), key=mx.random.key(56)) * 0.15).astype(dtype)
    y_unsplit = wrapped.forward_unsplit(x_hit)
    mx.eval(y_unsplit)
    assert y_unsplit.shape == (1, 8, 256)
    assert y_unsplit.dtype == dtype
    assert len(call_log) == 1
    assert qp.stats()["kernel_calls"] == 1
    assert qp.stats()["fallback_calls"] == 0
    assert call_log[0]["template"]["W"] == 8
    assert call_log[0]["template"]["N"] == 256
    assert call_log[0]["template"]["K"] == 256
    assert call_log[0]["template"]["BITS"] == 8
    assert call_log[0]["template"]["T"] == dtype
    assert call_log[0]["template"]["S"] == dtype

    parts = wrapped(x_hit)
    mx.eval(*parts)
    assert len(parts) == 4
    assert _bit_equal(mx.concatenate(parts, axis=-1), y_unsplit)

    # M=17 exceeds MAX_ROWS=16 -> plan miss -> stock mx.quantized_matmul fallback.
    qp.reset_stats()
    x_miss = (mx.random.normal((1, 17, 256), key=mx.random.key(57)) * 0.15).astype(dtype)
    y_miss = wrapped.forward_unsplit(x_miss)
    ref_miss = mx.quantized_matmul(
        x_miss, w, scales=s, biases=b, transpose=True, group_size=64, bits=8, mode="affine"
    )
    mx.eval(y_miss, ref_miss)
    assert qp.stats()["kernel_calls"] == 0
    assert qp.stats()["fallback_calls"] == 1
    assert _bit_equal(y_miss, ref_miss)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16], ids=["fp16", "bf16"])
def test_deferred_gdn_verify_uses_forward_unsplit_without_bypass(
    monkeypatch: pytest.MonkeyPatch,
    dtype: mx.Dtype,
) -> None:
    call_log: list[dict] = []
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(qp, "_kernel", lambda: _fake_cpu_qproduct_kernel(call_log))

    # Minimal aligned GDN geometry (hd=128, hk=2, hv=4 => c=1024, v_dim=512, total N=1544 % 8 == 0).
    t_args = qwen4_exp.TextArgs(
        model_type="qwen4_exp_text",
        hidden_size=256,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_conv_kernel_dim=4,
    )
    gdn = qwen4_exp.GatedDeltaNet(t_args)
    gdn.eval()
    gdn.out_proj.weight = gdn.out_proj.weight.astype(dtype)
    c = int(gdn.conv_dim)
    hv = int(gdn.num_v_heads)
    v_dim = hv * int(gdn.head_v_dim)
    total_n = c + v_dim + 2 * hv
    assert total_n % 8 == 0
    splits = [c, c + v_dim, c + v_dim + hv]

    w, s, b = _make_qpack(total_n, 256, bits=8, group_size=64, dtype=dtype, seed=61)
    raw_fused = qwen4_exp._FusedGDNInProj(w, s, b, 64, 8, "affine", splits)
    wrapped = qp.QProductFusedProjection.wrap(raw_fused, fenced=False, nax_gpu=True)
    gdn.in_proj_fused = wrapped

    captured_proj: list[mx.array] = []

    def _fake_deferred_step(state, conv_state, prev_cap, prev_keep, **kwargs):
        cur_proj = kwargs.get("cur_proj")
        assert cur_proj is not None, "expected packed cur_proj path"
        captured_proj.append(cur_proj)
        y = mx.zeros((1, int(cur_proj.shape[1]), v_dim), dtype=cur_proj.dtype)
        return SimpleNamespace(
            committed_conv_state=conv_state,
            committed_state=state,
            y=y,
            capture=None,
        )

    def _forbid_raw_projection(*args, **kwargs):
        raise AssertionError("deferred_gdn_verify bypassed QProductFusedProjection.forward_unsplit")

    class _FakeCache:
        def __init__(self):
            self._slots = [
                mx.zeros((1, 3, c), dtype=dtype),
                mx.zeros((1, hv, 128, 128), dtype=mx.float32),
            ]
            self._mtplx_deferred_prev = object()
            self.offset = 0

        def __getitem__(self, idx: int):
            return self._slots[idx]

        def __setitem__(self, idx: int, val) -> None:
            self._slots[idx] = val

        def advance(self, n: int) -> None:
            self.offset += int(n)

    monkeypatch.setattr(gdn_deferred_verify, "deferred_gdn_verify_step", _fake_deferred_step)
    orig_projection = qwen4_exp._projection
    monkeypatch.setattr(qwen4_exp, "_projection", _forbid_raw_projection)

    x = (mx.random.normal((1, 8, 256), key=mx.random.key(62)) * 0.1).astype(dtype)
    cache = _FakeCache()
    qp.reset_stats()
    with qwen4_exp.deferred_gdn_verify_scope(mx.array(4, dtype=mx.int32)):
        out_wrapped = gdn(x, mask=None, cache=cache)
    mx.eval(out_wrapped, captured_proj[0])

    assert len(call_log) == 1, "QProductFusedProjection kernel was not invoked"
    assert qp.stats()["kernel_calls"] == 1
    assert captured_proj[0].shape == (1, 8, total_n)
    assert cache.offset == 8

    # Unwrapped _FusedGDNInProj (no forward_unsplit) still uses _projection bit-identically.
    monkeypatch.setattr(qwen4_exp, "_projection", orig_projection)
    gdn.in_proj_fused = raw_fused
    cache_raw = _FakeCache()
    with qwen4_exp.deferred_gdn_verify_scope(mx.array(4, dtype=mx.int32)):
        out_raw = gdn(x, mask=None, cache=cache_raw)
    mx.eval(out_raw, captured_proj[1])
    assert _bit_equal(captured_proj[0], captured_proj[1])
    assert _bit_equal(out_wrapped, out_raw)


# ---------------------------------------------------------------------------
# 4. shape_wins_fence widening, tile math alignment, and qkv_fused installer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("n", [8192, 9216, 9856], ids=["q8192", "qkv3_9216", "qkv4_9856"])
def test_shape_wins_fence_q8_k2048_alignment_and_tile_math(dtype: mx.Dtype, n: int) -> None:
    k = 2048
    bits = 8
    vpt = qp.lane_vpt(bits, n, k)
    assert vpt == 8  # qmv_fast path
    assert k % (vpt * 32) == 0
    assert (vpt * bits) % 32 == 0

    for m in range(1, 6):
        assert not qp.shape_wins_fence(n, k, bits, m, input_dtype=dtype, scales_dtype=dtype, nax_gpu=True)
        assert not qp.shape_wins_fence(n, k, bits, m, input_dtype=dtype, scales_dtype=dtype, nax_gpu=False)

    for m in range(6, 13):
        assert qp.shape_wins_fence(n, k, bits, m, input_dtype=dtype, scales_dtype=dtype, nax_gpu=True)
        assert qp.shape_wins_fence(n, k, bits, m, input_dtype=dtype, scales_dtype=dtype, nax_gpu=False)
        _qmode, threads, nr, rch = qp.select_launch_config(n, k, bits, m)
        assert threads == 128 and threads <= 704  # M1 threadgroup ceiling
        tile_n = (threads // 32) * nr
        assert tile_n == 8
        assert n % tile_n == 0  # ALIGNED_N == True
        assert 1 <= rch <= m

    for m in range(13, 17):
        assert not qp.shape_wins_fence(n, k, bits, m, input_dtype=dtype, scales_dtype=dtype, nax_gpu=True)
        assert qp.shape_wins_fence(n, k, bits, m, input_dtype=dtype, scales_dtype=dtype, nax_gpu=False)

    # Q4 stays fenced out at N in (8192, 9216, 9856).
    assert not qp.shape_has_any_fenced_win(n, k, 4, scales_dtype=dtype, nax_gpu=True)


def test_shape_wins_fence_rejects_unaligned_n_and_unmeasured_k() -> None:
    for dt in (mx.float16, mx.bfloat16):
        for bad_n in (8193, 8194, 8196, 9212, 9852, 9860):
            assert not qp.shape_wins_fence(bad_n, 2048, 8, 8, input_dtype=dt, scales_dtype=dt, nax_gpu=True)
            assert not qp.shape_has_any_fenced_win(bad_n, 2048, 8, scales_dtype=dt, nax_gpu=True)
        for unmeasured_k in (1024, 2560, 4096):
            assert not qp.shape_wins_fence(8192, unmeasured_k, 8, 8, input_dtype=dt, scales_dtype=dt, nax_gpu=True)
            assert not qp.shape_wins_fence(9856, unmeasured_k, 8, 8, input_dtype=dt, scales_dtype=dt, nax_gpu=True)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16], ids=["fp16", "bf16"])
def test_install_qwen4_qproduct_wraps_q8_qkv_fused_and_q_proj_cpu_plans(
    monkeypatch: pytest.MonkeyPatch,
    dtype: mx.Dtype,
) -> None:
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(qp, "_kernel", lambda: _fake_cpu_qproduct_kernel([]))

    def _zero_qpack(n: int, k: int, bits: int, gs: int):
        w = mx.zeros((n, (k * bits) // 32), dtype=mx.uint32)
        s = mx.zeros((n, k // gs), dtype=dtype)
        b = mx.zeros((n, k // gs), dtype=dtype)
        return w, s, b

    attn_fused_4 = nn.Module()
    w4, s4, b4 = _zero_qpack(9856, 2048, 8, 64)
    attn_fused_4.qkv_fused = qwen4_exp._FusedGDNInProj(w4, s4, b4, 64, 8, "affine", [8192, 8704, 9216])

    attn_fused_3 = nn.Module()
    w3, s3, b3 = _zero_qpack(9216, 2048, 8, 64)
    attn_fused_3.qkv_fused = qwen4_exp._FusedGDNInProj(w3, s3, b3, 64, 8, "affine", [8192, 8704])

    attn_q4 = nn.Module()
    wq4, sq4, bq4 = _zero_qpack(9216, 2048, 4, 64)
    attn_q4.qkv_fused = qwen4_exp._FusedGDNInProj(wq4, sq4, bq4, 64, 4, "affine", [8192, 8704])

    attn_unfused = nn.Module()
    ql = nn.QuantizedLinear(2048, 8192, bias=False, group_size=64, bits=8, mode="affine")
    w_q, s_q, b_q = _zero_qpack(8192, 2048, 8, 64)
    ql.weight, ql.scales, ql.biases = w_q, s_q, b_q
    attn_unfused.q_proj = ql

    layers = []
    for attn in (attn_fused_4, attn_fused_3, attn_q4, attn_unfused):
        layer = nn.Module()
        layer.self_attn = attn
        layers.append(layer)
    inner = nn.Module()
    inner.layers = layers
    text = nn.Module()
    text.model = inner
    model = nn.Module()
    model.language_model = text

    rep = qp.install_qwen4_qproduct(model, enabled=True, fenced=True, verify=False, nax_gpu=True)
    assert rep["installed"] == 3
    assert rep["skipped"]["fenced_stock_faster"] == 1
    assert isinstance(attn_fused_4.qkv_fused, qp.QProductFusedProjection)
    assert isinstance(attn_fused_3.qkv_fused, qp.QProductFusedProjection)
    assert isinstance(attn_q4.qkv_fused, qwen4_exp._FusedGDNInProj)
    assert isinstance(attn_unfused.q_proj, qp.QProductQuantizedLinear)

    for mod in (attn_fused_4.qkv_fused, attn_fused_3.qkv_fused, attn_unfused.q_proj):
        native_rows = sorted(m for (dt_key, m) in mod._qproduct_plans if dt_key == dtype)
        assert native_rows == [6, 7, 8, 9, 10, 11, 12]
        assert callable(getattr(attn_fused_4.qkv_fused, "forward_unsplit", None))

    assert qp.uninstall_qwen4_qproduct(model) == 3
    assert type(attn_fused_4.qkv_fused) is qwen4_exp._FusedGDNInProj
    assert type(attn_unfused.q_proj) is nn.QuantizedLinear
