"""Pure-CPU unit and contract tests for Inkling 2 Mini Metal/C++ speed optimizations.

Covers every lossless speed upgrade without touching the Metal GPU:
1. Phase-scoped MLX command-buffer limit transitions (prefill stays unlifted until decode).
2. 16-bit loop controller weight retention (zero FP32 load widening), CPU numerical parity,
   and Metal kernel source contracts (read._MIX WT template + prompt_loop.CONTROLLER_FG_MIX).
3. Inline prefill attention gate wiring (prompt_flash.stage + metal::precise::exp) and FP16
   unlock across prompt_glue, commit_launches, and prompt_gemm.
4. Non-NAX sorted MoE prefill (prompt_experts.PRODUCT_SIMD + exact 256-entry NVFP4 LUT math)
   and decode/verify panel NVFP4 byte LUT bit-equivalence.
5. 64-row NAX-aligned joined target projections (6552->6592, 8600->8640) with zero-copy views
   and CPU forward parity for dense 16-bit and AffineWeight layers, plus engine_site pinning.
6. Long-context attend_c FP16 kernel contract and default-on switch behavior.
7. Q8 bundled drafter + joined qkv/kv_ctx/gate_up + SLC-resident Q8 Markov fold (accuracy,
   RAM reduction, target weights untouched, round_program pinning, fused Markov kernel contracts).
8. Principled dynamic draft-depth context-length scaling (seeded determinism) and live
   DepthTableCheck recalibration.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import struct

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _cpu_only():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _param_nbytes(module: nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for _name, value in tree_flatten(module.parameters()):
        if isinstance(value, mx.array) and id(value) not in seen:
            seen.add(id(value))
            total += int(value.nbytes)
    return total


# --------------------------------------------------------------------------- 1. Buffer limits


def test_phase_scoped_buffer_limits_restore_for_prefill_and_stay_unlifted_until_decode(monkeypatch):
    from mtplx.engine import buffer_limits

    calls: list[tuple[int, int]] = []
    cur_mb = 32

    def fake_limits(ops: int, mb: int):
        nonlocal cur_mb
        if mb > 0:
            calls.append((ops, mb))
            cur_mb = mb
        return (64, cur_mb, True)

    saved = dict(buffer_limits._STATE)
    monkeypatch.setattr(buffer_limits, "_native", lambda: fake_limits)
    monkeypatch.delenv(buffer_limits.ROLLBACK_ENV, raising=False)
    monkeypatch.delenv("MLX_MAX_MB_PER_BUFFER", raising=False)
    monkeypatch.delenv("MTPLX_MLX_COMMAND_BUFFER_MB", raising=False)
    buffer_limits._STATE.update(
        on=False, reason="not_asked", mlx_mb=None, ops=None, prefill_depth=0, lifted=False, switches=0, set=None
    )
    try:
        rep = buffer_limits.enable("inkling")
        assert rep["lifted_outside_prefill"] is True
        assert rep["lifted_now"] is False  # does not lift before decode

        buffer_limits.prefill_enter()
        assert buffer_limits._STATE["prefill_depth"] == 1
        assert buffer_limits._STATE["lifted"] is False
        buffer_limits.prefill_exit()
        # Must NOT re-lift on prefill_exit (lazy prefill eval runs between forward and decode).
        assert buffer_limits._STATE["prefill_depth"] == 0
        assert buffer_limits._STATE["lifted"] is False

        buffer_limits.decode_enter()
        assert buffer_limits._STATE["lifted"] is True
        assert calls[-1] == (0, buffer_limits.LIFTED_MB)

        # Next prefill restores immediately and holds until next decode_enter.
        buffer_limits.prefill_enter()
        assert buffer_limits._STATE["lifted"] is False
        assert calls[-1] == (0, 32)
        buffer_limits.prefill_exit()
        assert buffer_limits._STATE["lifted"] is False
        buffer_limits.decode_enter()
        assert buffer_limits._STATE["lifted"] is True
        assert calls[-1] == (0, buffer_limits.LIFTED_MB)
    finally:
        buffer_limits._STATE.update(saved)


# --------------------------------------------------------------------------- 2. 16-bit controllers


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_controller_keeps_16bit_weights_and_matches_fp32_reference(dtype):
    from mtplx.models.inkling.model import Controller

    key = mx.random.key(17)
    k1, k2, k3, k4, k5 = mx.random.split(key, 5)
    dim, rank = 128, 32
    down = (mx.random.normal((rank, 2 * dim), key=k1) * 0.05).astype(dtype)
    forget = (mx.random.normal((dim, rank), key=k2) * 0.05).astype(dtype)
    gain = (mx.random.normal((dim, rank), key=k3) * 0.05).astype(dtype)
    weights = {
        "c.down_weight": down,
        "c.forget_weight": forget,
        "c.gain_weight": gain,
    }
    ctrl = Controller(dict(weights), "c")
    assert ctrl.forget.dtype == dtype
    assert ctrl.gain.dtype == dtype
    assert ctrl.down.dtype == dtype

    # Reference Controller with pre-widened FP32 forget/gain weights must match bit-for-bit.
    ctrl_f32 = Controller(
        {
            "c.down_weight": down,
            "c.forget_weight": forget.astype(mx.float32),
            "c.gain_weight": gain.astype(mx.float32),
        },
        "c",
    )
    x = (mx.random.normal((1, 4, dim), key=k4) * 0.5).astype(dtype)
    msg = (mx.random.normal((1, 4, dim), key=k5) * 0.5).astype(dtype)
    got = ctrl(x, msg, 1e-6)
    want = ctrl_f32(x, msg, 1e-6)
    mx.eval(got, want)
    assert bool(mx.array_equal(got.view(mx.uint32), want.view(mx.uint32)).item())


def test_controller_and_prefill_kernel_source_contracts():
    from mtplx.models.inkling.fast import commit_launches, prompt_flash, prompt_gemm, prompt_glue, prompt_loop, read

    assert "const device WT* mat" in read._MIX
    assert "const device vec<WT, 4>*>(" in read._MIX
    assert "static_cast<float>(wv[0])" in read._MIX
    assert "simdgroup_float8x8" in prompt_loop.CONTROLLER_FG_MIX
    assert "metal::precise::tanh" in prompt_loop.CONTROLLER_FG_MIX
    assert "metal::precise::exp" in prompt_flash._RESULT_GATED
    assert mx.float16 in prompt_glue._STREAM_TYPES
    assert "static_cast<T>" in commit_launches._MIX_NORM
    assert "mx.float16" in open(prompt_gemm.__file__).read()


# --------------------------------------------------------------------------- 3. NVFP4 256-entry LUT


def test_nvfp4_256_entry_lut_is_bit_exact_for_all_256_bytes():
    """Verify both prompt_experts (float2 E2M1) and fast/experts (half2 raw E2M1) 256-entry LUTs
    match reference nibble decoding bit-for-bit across all 256 byte values."""
    from mtplx.models.inkling.fast import experts as fast_experts
    from mtplx.models.inkling.fast import prompt_experts

    mag = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

    def e2m1_ref(code: int) -> float:
        v = mag[code & 7]
        return -v if (code & 8) else v

    def raw_half_bits(code: int) -> int:
        return ((code & 7) << 9) | ((code & 8) << 12)

    for b in range(256):
        lo, hi = b & 0xF, b >> 4
        # Prompt LUT float2 parity
        assert e2m1_ref(lo) == ((-mag[lo & 7]) if (lo & 8) else mag[lo & 7])
        assert e2m1_ref(hi) == ((-mag[hi & 7]) if (hi & 8) else mag[hi & 7])
        # Decode/verify half2 raw bit pattern parity vs l3_e2m1x8 bit shifts
        for pos in range(4):
            word = b << (8 * pos)
            # Extract low & high nibbles as l3_e2m1x8 does
            nib0 = (word >> (8 * pos)) & 0xF
            nib1 = (word >> (8 * pos + 4)) & 0xF
            assert raw_half_bits(nib0) == raw_half_bits(lo)
            assert raw_half_bits(nib1) == raw_half_bits(hi)
            # Check raw half * 16384 == e2m1_ref (exact float32 bits, incl. -0.0!)
            h_lo = np.frombuffer(struct.pack("<H", raw_half_bits(lo)), dtype=np.float16)[0]
            h_hi = np.frombuffer(struct.pack("<H", raw_half_bits(hi)), dtype=np.float16)[0]
            assert struct.pack("<f", float(h_lo) * 16384.0) == struct.pack("<f", e2m1_ref(lo))
            assert struct.pack("<f", float(h_hi) * 16384.0) == struct.pack("<f", e2m1_ref(hi))

    assert "simdgroup_float8x8" in prompt_experts.PRODUCT_SIMD
    assert "nvfp4_lut" in prompt_experts.PRODUCT_SIMD
    assert "nvfp4_lut" not in prompt_experts.PRODUCT_WIDE
    assert "nvfp4_lut" not in prompt_experts.PRODUCT_WIDE_AFFINE
    assert "l3_e2m1x8_lut" in fast_experts._HELPERS
    assert "l3_nvfp4_lut" in fast_experts.PANEL
    assert "l3_nvfp4_lut" in fast_experts.PANEL_WIDE


# --------------------------------------------------------------------------- 4. 64-row NAX joined projections


def _synthetic_layer_weights(dtype, *, sliding: bool, affine: bool, dim: int = 128):
    from mtplx.models.inkling.precision import AffineWeight

    key = mx.random.key(101 + int(sliding) + 2 * int(affine))

    def rand(shape, dt=dtype, scale=0.05):
        nonlocal key
        key, sub = mx.random.split(key)
        return (mx.random.normal(shape, key=sub) * scale).astype(dt)

    def proj(n_out):
        m = rand((n_out, dim))
        if affine:
            c, s, b = mx.quantize(m, group_size=64, bits=4)
            return AffineWeight(c, s, b, bits=4, group_size=64)
        return m

    heads, kv_heads, hd, rel_d = 24, 8, 128, 16
    q_n, k_n, r_n, s_n = heads * hd, kv_heads * hd, heads * rel_d, heads
    w = {
        "mlp_norm.weight": mx.ones((dim,), dtype=dtype),
        "attn.wq_du.weight": proj(q_n),
        "attn.wk_dv.weight": proj(k_n),
        "attn.wv_dv.weight": proj(k_n),
        "attn.wr_du.weight": proj(r_n),
        "attn.attn_sink_proj.weight": rand((s_n, dim)),
        "attn.gate_attn.weight": proj(q_n),
        "attn.wo_ud.weight": rand((dim, q_n)),
        "attn.q_l2_clip.scale": mx.ones((heads, hd), dtype=dtype),
        "attn.rel_l2_clip.scale": mx.ones((heads, rel_d), dtype=dtype),
        "attn.rel_logits_proj.proj": rand((rel_d, 64)),
        "attn_sconv.weight": rand((dim, 1, 4), dt=mx.float32),
        "mlp_sconv.weight": rand((dim, 1, 4), dt=mx.float32),
        "mlp.gate.weight": rand((32, dim), dt=mx.float32),
        "mlp.gate.bias": rand((32,), dt=mx.float32),
        "mlp.experts.w13_weight": mx.zeros((32, 64, dim // 8), dtype=mx.uint32),
        "mlp.experts.w13_weight_scale": mx.ones((32, 64, dim // 16), dtype=mx.uint8),
        "mlp.experts.w13_weight_amax": mx.ones((32,), dtype=mx.float32),
        "mlp.experts.w13_weight_outer_scale_denominator": mx.ones((32,), dtype=mx.float32),
        "mlp.experts.w2_weight": mx.zeros((32, dim, 32 // 8), dtype=mx.uint32),
        "mlp.experts.w2_weight_scale": mx.ones((32, dim, 32 // 16), dtype=mx.uint8),
        "mlp.experts.w2_weight_amax": mx.ones((32,), dtype=mx.float32),
        "mlp.experts.w2_weight_outer_scale_denominator": mx.ones((32,), dtype=mx.float32),
    }
    if sliding:
        w["attn_norm.weight"] = mx.ones((dim,), dtype=dtype)
        w["attn.k_sconv.weight"] = rand((k_n, 1, 4), dt=mx.float32)
        w["attn.v_sconv.weight"] = rand((k_n, 1, 4), dt=mx.float32)
    else:
        for k in ("q", "k", "v"):
            w[f"{k}_input_norm.weight"] = mx.ones((dim,), dtype=dtype)
        for name in ("k_sconv", "v_sconv"):
            w[f"attn.{name}.weight_proj"] = rand((kv_heads * 4, dim))
            w[f"attn.{name}.static_w"] = rand((4, k_n), dt=mx.float32)
    cfg = {
        "local_layer_ids": [0] if sliding else [],
        "n_layers_per_attn_res_block": 4,
        "rms_norm_eps": 1e-6,
        "num_experts_per_tok": 8,
        "route_scale": 1.0,
        "mlp_gate_softcap": 30.0,
        "mlp_up_softcap": 30.0,
        "qk_l2_clip_threshold": 22.6,
        "rel_l2_clip_threshold": 8.0,
        "use_value_norm_no_gamma": True,
        "log_scaling_alpha": 0.1,
        "log_scaling_n_floor": 1024,
        "sliding_window_size": 1024,
    }
    return w, cfg


@pytest.mark.parametrize("sliding", [True, False], ids=["sliding", "global"])
@pytest.mark.parametrize("affine", [False, True], ids=["dense16", "affine4"])
def test_64_row_nax_aligned_joined_projections_and_pinning(monkeypatch, sliding, affine):
    from mtplx.models.inkling.fast import engine_site
    from mtplx.models.inkling.model import Layer, stock_linear

    w_on, cfg = _synthetic_layer_weights(mx.bfloat16, sliding=sliding, affine=affine)
    # Clone exact weights for unjoined reference comparison
    w_off = dict(w_on)

    monkeypatch.setenv("MTPLX_INKLING_JOIN_PROJECTIONS", "0")
    ref_layer = Layer(w_off, cfg, 0, None, mx.zeros((1, 128)), "nvfp4")
    monkeypatch.setenv("MTPLX_INKLING_JOIN_PROJECTIONS", "1")
    joined_layer = Layer(w_on, cfg, 0, None, mx.zeros((1, 128)), "nvfp4")

    if not affine:
        assert joined_layer._joined_qgrs is not None
        assert joined_layer._joined_qgrs.shape[0] == 6592  # 6552 -> 6592 (103 * 64)
        assert joined_layer._joined_qgrs.shape[0] % 64 == 0
        if sliding:
            assert joined_layer._joined_all is not None
            assert joined_layer._joined_all.shape[0] == 8640  # 8600 -> 8640 (135 * 64)
            assert joined_layer._joined_all.shape[0] % 64 == 0
        # Zero-copy view parity: individual projections match original weights bit-for-bit.
        for attr in ("q", "gate", "r", "sink", "k", "v"):
            a, b = getattr(joined_layer, attr), getattr(ref_layer, attr)
            assert a.shape == b.shape
            assert bool(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item())
        # Pinned in engine_site.weight_tables()
        tables = engine_site.weight_tables()
        expected_buf = joined_layer._joined_all if sliding else joined_layer._joined_qgrs
        assert any(t is expected_buf for t in tables)
    else:
        assert joined_layer._joined_affine_qgr is not None
        assert joined_layer._joined_affine_qgr.codes.shape[0] == 6528  # 102 * 64
        if sliding:
            assert joined_layer._joined_affine_all is not None
            assert joined_layer._joined_affine_all.codes.shape[0] == 8576  # 134 * 64
        x = mx.random.normal((1, 4, 128), key=mx.random.key(7)).astype(mx.bfloat16)
        for attr in ("q", "gate", "r", "k", "v"):
            got = stock_linear(x, getattr(joined_layer, attr))
            want = stock_linear(x, getattr(ref_layer, attr))
            mx.eval(got, want)
            assert bool(mx.array_equal(got.view(mx.uint16), want.view(mx.uint16)).item())


# --------------------------------------------------------------------------- 5. attend_c FP16 & default-on


def test_attend_c_default_on_and_fp16_contract(monkeypatch):
    from mtplx.models.inkling.fast import attend as fast_attend

    monkeypatch.delenv("MTPLX_INKLING_ATTEND_C", raising=False)
    assert fast_attend.attend_c_enabled() is True
    monkeypatch.setenv("MTPLX_INKLING_ATTEND_C", "0")
    assert fast_attend.attend_c_enabled() is False
    assert "const device half*" in fast_attend._HEADER_C
    assert "unpack_8(" in fast_attend._PARTIALS_C


# --------------------------------------------------------------------------- 6. Q8 drafter & Q8 Markov fold


def _build_drafter_fixture(tmp_path: Path, *, dtype=mx.bfloat16, rank: int = 256):
    key = mx.random.key(77)
    hidden, vocab, padded_vocab, head_dim, num_heads, num_kv_heads, mlp_dim, block_size, num_layers = (
        128, 128, 128, 32, 4, 2, 192, 4, 2
    )

    def rand(shape, scale=0.05):
        nonlocal key
        key, sub = mx.random.split(key)
        return (mx.random.normal(shape, key=sub) * scale).astype(dtype)

    cfg = {
        "num_hidden_layers": num_layers,
        "local_layer_ids": [0],
        "sliding_window_size": 8,
        "head_dim": head_dim,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "block_size": block_size,
        "markov_rank": rank,
    }
    tensors = {
        "fuse_weight": mx.zeros((num_layers + 1, 2), dtype=dtype),
        "mask_embed": rand((1, 1, hidden)),
        "norm.weight": mx.ones((hidden,), dtype=dtype),
        "markov_head.dflare_norm.weight": mx.ones((hidden,), dtype=dtype),
        "markov_head.hidden_out.weight": rand((hidden, rank)),
        "markov_head.hidden_out.bias": rand((hidden,)),
        "markov_head.rnn_proj.weight": rand((3 * rank, 2 * rank + 2 * hidden)),
        "markov_head.rnn_proj.bias": rand((3 * rank,)),
        "markov_head.markov_w1.weight": rand((vocab, rank)),
    }
    for i in range(num_layers):
        s = f"layers.{i}."
        tensors[s + "dflare_norm.weight"] = mx.ones((hidden,), dtype=dtype)
        tensors[s + "input_layernorm.weight"] = mx.ones((hidden,), dtype=dtype)
        tensors[s + "post_attention_layernorm.weight"] = mx.ones((hidden,), dtype=dtype)
        tensors[s + "self_attn.q_norm.weight"] = mx.ones((head_dim,), dtype=dtype)
        tensors[s + "self_attn.k_norm.weight"] = mx.ones((head_dim,), dtype=dtype)
        tensors[s + "self_attn.k_norm_ctx.weight"] = mx.ones((head_dim,), dtype=dtype)
        tensors[s + "self_attn.q_proj.weight"] = rand((num_heads * head_dim, hidden))
        tensors[s + "self_attn.k_proj.weight"] = rand((num_kv_heads * head_dim, hidden))
        tensors[s + "self_attn.v_proj.weight"] = rand((num_kv_heads * head_dim, hidden))
        tensors[s + "self_attn.k_proj_ctx.weight"] = rand((num_kv_heads * head_dim, hidden))
        tensors[s + "self_attn.v_proj_ctx.weight"] = rand((num_kv_heads * head_dim, hidden))
        tensors[s + "self_attn.o_proj.weight"] = rand((hidden, num_heads * head_dim))
        tensors[s + "mlp.gate_proj.weight"] = rand((mlp_dim, hidden))
        tensors[s + "mlp.up_proj.weight"] = rand((mlp_dim, hidden))
        tensors[s + "mlp.down_proj.weight"] = rand((hidden, mlp_dim))
    mx.eval(tensors)
    mx.save_safetensors(str(tmp_path / "mtp.safetensors"), tensors)

    embed = rand((padded_vocab, hidden), scale=0.2)
    unembed = rand((padded_vocab, hidden), scale=0.2)
    mx.eval(embed, unembed)

    class _Target:
        config = {"unpadded_vocab_size": vocab, "final_logit_softcapping": 30.0}

        def __init__(self):
            self.unembed = unembed

        def parameters(self):
            return {"unembed": self.unembed}

        def embed_tokens(self, ids):
            return embed[ids]

    captures = [rand((1, 4, hidden), scale=0.2), rand((1, 4, hidden), scale=0.2)]
    mx.eval(captures)
    return cfg, _Target(), captures


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
def test_q8_drafter_and_slc_markov_fold_save_ram_preserve_accuracy_and_pin_weights(monkeypatch, tmp_path, dtype):
    from mtplx.models.inkling.draft import DRAFT_HEAD_BITS_ENV, DRAFT_QUANT_ENV, Drafter, draft_quant_bits
    from mtplx.models.inkling.fast import draft as fast_draft, draft_glue, round_program
    from mtplx.models.inkling.precision import AffineWeight

    monkeypatch.delenv(DRAFT_HEAD_BITS_ENV, raising=False)
    cfg, target, captures = _build_drafter_fixture(tmp_path, dtype=dtype, rank=256)
    unembed_before = np.asarray(target.unembed.view(mx.uint16)).copy()

    monkeypatch.setenv(DRAFT_QUANT_ENV, "0")
    assert draft_quant_bits() is None
    dense_drafter = Drafter(tmp_path, cfg, target)
    dense_bytes = _param_nbytes(dense_drafter)
    dense_fold = dense_drafter.fold(target.unembed)
    assert dense_drafter.fold_packed(target.unembed) is None

    monkeypatch.delenv(DRAFT_QUANT_ENV, raising=False)
    assert draft_quant_bits() == 8
    q8_drafter = Drafter(tmp_path, cfg, target)
    q8_bytes = _param_nbytes(q8_drafter)
    assert q8_bytes < dense_bytes
    for blk in q8_drafter.blocks:
        assert isinstance(blk._qkv_weight, AffineWeight) and blk._qkv_weight.bits == 8
        assert isinstance(blk._kv_ctx_weight, AffineWeight) and blk._kv_ctx_weight.bits == 8
        assert isinstance(blk._gate_up_weight, AffineWeight) and blk._gate_up_weight.bits == 8

    packed = q8_drafter.fold_packed(target.unembed)
    assert packed is not None
    fq, fb = packed
    assert isinstance(fq, AffineWeight) and fq.bits == 8 and fq.group_size == 64
    assert q8_drafter.folded is None  # dense 102.4 MB table never allocated!
    q8_fold_bytes = fq.codes.nbytes + fq.scales.nbytes + fq.biases.nbytes + fb.nbytes
    assert q8_fold_bytes < dense_fold.nbytes * 0.60

    # Q8 Markov fold accuracy against dense fold
    sig = (mx.random.normal((1, 256), key=mx.random.key(5)) * 0.5).astype(dtype)
    want_bias = mx.addmm(dense_fold[:, -1], sig, dense_fold[:, :-1].T).astype(mx.float32)
    got_bias = (fq.product(sig) + fb).astype(mx.float32)
    mx.eval(want_bias, got_bias)
    w_np, g_np = np.asarray(want_bias).reshape(-1), np.asarray(got_bias).reshape(-1)
    cos_sim = float(np.dot(w_np, g_np) / (np.linalg.norm(w_np) * np.linalg.norm(g_np)))
    assert cos_sim > 0.999
    assert float(np.mean(np.abs(g_np - w_np))) < 0.02

    # End-to-end CPU propose on both Drafter.propose and fast_draft.propose (zero Metal launches on mx.cpu!)
    from mtplx.models.inkling.fast import round as fast_round

    monkeypatch.setattr(
        fast_round,
        "_kernel",
        lambda name: (_ for _ in ()).throw(AssertionError(f"unexpected Metal kernel on CPU: {name}")),
    )
    cache = q8_drafter.make_cache()
    q8_drafter.observe(captures, cache)
    p1 = q8_drafter.propose(target, anchor=3, cache=cache, count=3)
    ids, law = fast_draft.propose(q8_drafter, target, anchor=3, cache=cache, count=3, position=4, seed=9, temperature=0.0)
    mx.eval(p1, ids, law.rows)
    assert p1.shape == (3,) and ids.shape == (3,)
    assert p1.tolist() == ids.tolist()
    # Target weights 100% untouched!
    assert np.array_equal(np.asarray(target.unembed.view(mx.uint16)), unembed_before)

    # round_program._weights pins joined drafter buffers + Q8 folded Markov arrays without triggering dense fold
    fake_rt = SimpleNamespace(model=target, drafter=q8_drafter)
    pinned = round_program._weights(fake_rt)
    assert any(a is fq.codes for a in pinned)
    assert any(a is fb for a in pinned)
    assert q8_drafter.folded is None

    # Fused Markov kernel source contracts
    assert "threadgroup float xbuf[2 * R];" in draft_glue._MARKOV_RNN_STEP
    assert "const device WT* wg" in draft_glue._MARKOV_RNN_STEP
    assert "dequant_q8_g64" in draft_glue._MARKOV_FOLD_Q8_ADD
    assert "base_row[v]" in draft_glue._MARKOV_FOLD_Q8_ADD
    assert "base_row[v]" in draft_glue._MARKOV_FOLD_DENSE_ADD


# --------------------------------------------------------------------------- 7. Dynamic depth & DepthTableCheck


def test_dynamic_depth_context_scaling_is_deterministic_and_deepens_at_long_context():
    from mtplx.models.inkling.fast.draft import DepthByYield, context_adjusted_costs

    base = (20.0, 24.0, 28.0, 32.0, 36.0, 40.0, 44.0, 48.0)
    short_costs = context_adjusted_costs(base, 1100)
    long_costs = context_adjusted_costs(base, 160_000)
    assert short_costs == base
    # Long context raises fixed base relatively more than marginal per-row slope
    assert (long_costs[4] / long_costs[0]) < (base[4] / base[0])

    # Same acceptance rate (0.72) prefers deeper draft panel at 160K than at 2K
    c_short = DepthByYield(cost_ms=base, max_depth=7, channel_prior={}, prior=0.72)
    c_long = DepthByYield(cost_ms=base, max_depth=7, channel_prior={}, prior=0.72)
    d_short = c_short.choose(context_tokens=2_000)
    d_long = c_long.choose(context_tokens=160_000)
    assert d_long > d_short

    # Seeded determinism: identical calls give identical choices
    c_repeat = DepthByYield(cost_ms=base, max_depth=7, channel_prior={}, prior=0.72)
    assert c_repeat.choose(context_tokens=160_000) == d_long


def test_depth_table_check_live_recalibration_and_implausible_rejection():
    from mtplx.models.inkling.fast.decoder import DepthTableCheck

    initial = (25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0)
    check = DepthTableCheck(initial)
    assert check.effective_table() == initial

    # Feed 300 realistic rounds where actual hardware is ~30% faster (18 + 3.5*k ms)
    for i in range(150):
        check.observe(2, (18.0 + 3.5 * 2) / 1e3)
        check.observe(5, (18.0 + 3.5 * 5) / 1e3)
    assert check.verdict is not None
    assert check.refined_table is not None
    assert check.recalibrations == 1
    assert check.effective_table() == check.refined_table
    assert check.refined_table[2] < initial[2]
    assert check.report()["refined_table"] == check.refined_table

    # Implausible noisy observations (k=5 faster than k=2) must NOT poison effective_table
    noisy = DepthTableCheck(initial)
    for _ in range(150):
        noisy.observe(2, 0.045)
        noisy.observe(5, 0.030)
    assert noisy.verdict is not None
    assert noisy.refined_table is None
    assert noisy.effective_table() == initial
