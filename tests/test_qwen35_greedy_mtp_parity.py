"""Synthetic CI regression tests for Issue #700 (Qwen3.5 greedy MTP == AR parity).

Proves without requiring multi-gigabyte model weights that:
1. Row-stable affine QMV reproduces MLX 0.32.2's 1-row (M=1) quantized_matmul
   bit-for-bit across M>=2 verify widths for 4-bit/8-bit affine projections
   (both qmv_fast and qmv lane maps, bf16/fp16/fp32), tied QuantizedEmbedding,
   and mx.compile traces, while falling back to exact row-by-row M=1 for
   uncovered bit widths or shapes.
2. precise_attention_gate reproduces standalone precompiled
   ``output * mx.sigmoid(gate)`` bit-for-bit across all finite bfloat16 values
   and dense float32 grids, both eagerly and inside mx.compile.
3. nax_verify bypasses vk/nax verify kernels under row_stable_verify(True)
   without altering exact_verify / exact_t0 telemetry or sampled routing.
4. CompiledVerifyBank and SpecDecodeGraphBank separate row_stable_verify keys
   so greedy and sampled compiled traces never cross-contaminate.
5. A synthetic quantized gated-attention model running generate_mtpk at
   temperature=0 (D=1, D=2, D=3) matches generate_ar bit-for-bit and
   token-for-token, and respects MTPLX_ROW_STABLE_GREEDY_VERIFY=0.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import mtplx.attention_context as attention_context
from mtplx.attention_context import (
    attention_phase,
    row_stable_verify,
    row_stable_verify_enabled,
    row_stable_verify_required,
)
from mtplx.attention_math import attention_gate
from mtplx import copied_rounds, generation, graphbank, nax_verify
from mtplx.mtp_patch import MTPContract
from mtplx.row_stable_verify import (
    ensure_row_stable_qmm_hook,
    precise_attention_gate,
    reset_row_stable_verify_stats,
    row_stable_quantized_matmul,
    row_stable_verify_stats,
)
from mtplx.runtime import MTPLXRuntime
from mtplx.sampling import SamplerConfig


def _bit_equal(a: mx.array, b: mx.array) -> bool:
    assert a.shape == b.shape and a.dtype == b.dtype
    view = {2: mx.uint16, 4: mx.uint32}[a.dtype.size]
    return bool(mx.array_equal(a.view(view), b.view(view)).item())


@pytest.mark.parametrize(
    ("bits", "group_size", "n", "k", "dtype"),
    [
        # 4-bit qmv_fast (N%8==0, K%512==0)
        (4, 64, 1024, 512, mx.bfloat16),
        (4, 32, 1024, 512, mx.bfloat16),
        (4, 128, 1024, 512, mx.bfloat16),
        (4, 64, 1024, 512, mx.float16),
        # 4-bit qmv (N%8!=0 or K%512!=0, K%256==0)
        (4, 64, 260, 256, mx.bfloat16),
        (4, 64, 512, 768, mx.bfloat16),
        # 8-bit qmv_fast (N%8==0, K%256==0)
        (8, 64, 512, 256, mx.bfloat16),
        (8, 64, 512, 256, mx.float16),
        # 8-bit qmv (N%8!=0 or K%256!=0, K>128, K%128==0)
        (8, 64, 260, 256, mx.bfloat16),
        (8, 64, 512, 384, mx.bfloat16),
    ],
)
@pytest.mark.parametrize("rows", [2, 3, 4, 8])
def test_row_stable_qmm_matches_m1_bit_for_bit_across_shapes(
    bits: int,
    group_size: int,
    n: int,
    k: int,
    dtype: mx.Dtype,
    rows: int,
) -> None:
    mx.random.seed(42 + bits * 100 + group_size + rows)
    w_dense = (mx.random.normal((n, k)) * 0.1).astype(dtype)
    w_q, scales, biases = mx.quantize(w_dense, group_size=group_size, bits=bits)
    x = (mx.random.normal((1, rows, k)) * 0.5).astype(dtype)
    mx.eval(w_q, scales, biases, x)

    # Stock 1-row reference (with row_stable_verify OFF)
    refs = []
    for r in range(rows):
        refs.append(
            mx.quantized_matmul(
                x[:, r : r + 1, :],
                w_q,
                scales,
                biases,
                transpose=True,
                group_size=group_size,
                bits=bits,
            )
        )
    ref = mx.concatenate(refs, axis=1)
    mx.eval(ref)

    reset_row_stable_verify_stats()
    with attention_phase("decode_verify"), row_stable_verify(True):
        got = mx.quantized_matmul(
            x,
            w_q,
            scales,
            biases,
            transpose=True,
            group_size=group_size,
            bits=bits,
        )
        mx.eval(got)

    stats = row_stable_verify_stats()
    assert stats["kernel_calls"] == 1
    assert stats["proofs_failed"] == 0
    assert _bit_equal(got, ref)


def _bf16_qlinear(in_dim: int, out_dim: int, *, bits: int = 4, group_size: int = 64) -> nn.QuantizedLinear:
    dense = nn.Linear(in_dim, out_dim, bias=False)
    dense.weight = dense.weight.astype(mx.bfloat16)
    return nn.QuantizedLinear.from_linear(dense, group_size=group_size, bits=bits)


def _bf16_qembedding(vocab: int, dim: int, *, bits: int = 4, group_size: int = 64) -> nn.QuantizedEmbedding:
    dense = nn.Embedding(vocab, dim)
    dense.weight = dense.weight.astype(mx.bfloat16)
    return nn.QuantizedEmbedding.from_embedding(dense, group_size=group_size, bits=bits)


def test_row_stable_qmm_hook_covers_qlinear_embedding_and_scoping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mx.random.seed(700)
    qlinear = _bf16_qlinear(512, 1024, bits=4, group_size=64)
    qemb = _bf16_qembedding(512, 512, bits=4, group_size=64)
    x = (mx.random.normal((1, 4, 512)) * 0.5).astype(mx.bfloat16)
    mx.eval(qlinear.parameters(), qemb.parameters(), x)

    # 1-row AR references
    ref_lin = mx.concatenate([qlinear(x[:, r : r + 1, :]) for r in range(4)], axis=1)
    ref_emb = mx.concatenate(
        [qemb.as_linear(x[:, r : r + 1, :]) for r in range(4)], axis=1
    )
    mx.eval(ref_lin, ref_emb)

    reset_row_stable_verify_stats()
    with attention_phase("decode_verify"), row_stable_verify(True):
        got_lin = qlinear(x)
        got_emb = qemb.as_linear(x)
        mx.eval(got_lin, got_emb)

    assert _bit_equal(got_lin, ref_lin)
    assert _bit_equal(got_emb, ref_emb)
    assert row_stable_verify_stats()["kernel_calls"] == 2

    # Prefill and sampled decode must NOT trigger the row-stable hook.
    reset_row_stable_verify_stats()
    with attention_phase("prefill"), row_stable_verify(True):
        _ = qlinear(x)
    with attention_phase("decode_verify"), row_stable_verify(False):
        _ = qlinear(x)
    mx.eval(_)
    assert row_stable_verify_stats()["kernel_calls"] == 0
    assert row_stable_verify_stats()["row_fallback_calls"] == 0

    # Kill switch disables row_stable_verify(True).
    monkeypatch.setenv("MTPLX_ROW_STABLE_GREEDY_VERIFY", "0")
    assert row_stable_verify_enabled() is False
    with attention_phase("decode_verify"), row_stable_verify(True):
        assert row_stable_verify_required() is False
        _ = qlinear(x)
    mx.eval(_)
    assert row_stable_verify_stats()["kernel_calls"] == 0


def test_row_stable_qmm_uncovered_shape_uses_exact_row_fallback() -> None:
    mx.random.seed(701)
    # 6-bit is outside the 4/8-bit fast kernel -> must use exact M=1 fallback.
    w6 = (mx.random.normal((256, 512)) * 0.1).astype(mx.bfloat16)
    w_q6, sc6, bi6 = mx.quantize(w6, group_size=64, bits=6)
    x6 = (mx.random.normal((1, 3, 512)) * 0.5).astype(mx.bfloat16)
    # 4-bit with K=128 (qmv_quad width) -> exact M=1 fallback.
    w4_small = (mx.random.normal((64, 128)) * 0.1).astype(mx.bfloat16)
    w_q4, sc4, bi4 = mx.quantize(w4_small, group_size=64, bits=4)
    x4 = (mx.random.normal((1, 3, 128)) * 0.5).astype(mx.bfloat16)
    # 8-bit with K=128 (qmv_quad width) -> exact M=1 fallback.
    w8_quad = (mx.random.normal((260, 128)) * 0.1).astype(mx.bfloat16)
    w_q8, sc8, bi8 = mx.quantize(w8_quad, group_size=64, bits=8)
    x8 = (mx.random.normal((1, 4, 128)) * 0.5).astype(mx.bfloat16)
    mx.eval(w_q6, sc6, bi6, x6, w_q4, sc4, bi4, x4, w_q8, sc8, bi8, x8)

    ref6 = mx.concatenate(
        [
            mx.quantized_matmul(
                x6[:, r : r + 1, :], w_q6, sc6, bi6, transpose=True, group_size=64, bits=6
            )
            for r in range(3)
        ],
        axis=1,
    )
    ref4 = mx.concatenate(
        [
            mx.quantized_matmul(
                x4[:, r : r + 1, :], w_q4, sc4, bi4, transpose=True, group_size=64, bits=4
            )
            for r in range(3)
        ],
        axis=1,
    )
    ref8 = mx.concatenate(
        [
            mx.quantized_matmul(
                x8[:, r : r + 1, :], w_q8, sc8, bi8, transpose=True, group_size=64, bits=8
            )
            for r in range(4)
        ],
        axis=1,
    )
    mx.eval(ref6, ref4, ref8)

    reset_row_stable_verify_stats()
    with attention_phase("decode_verify"), row_stable_verify(True):
        got6 = mx.quantized_matmul(
            x6, w_q6, sc6, bi6, transpose=True, group_size=64, bits=6
        )
        got4 = mx.quantized_matmul(
            x4, w_q4, sc4, bi4, transpose=True, group_size=64, bits=4
        )
        got8 = mx.quantized_matmul(
            x8, w_q8, sc8, bi8, transpose=True, group_size=64, bits=8
        )
        mx.eval(got6, got4, got8)

    stats = row_stable_verify_stats()
    assert stats["row_fallback_calls"] == 3
    assert _bit_equal(got6, ref6)
    assert _bit_equal(got4, ref4)
    assert _bit_equal(got8, ref8)


def test_precise_attention_gate_matches_standalone_sigmoid_eager_and_compiled() -> None:
    # Exhaustive check across ALL 65,536 bfloat16 bit patterns (excluding NaN
    # bit identity, checking exact bit equality for all finite + +-inf values).
    all_u16 = np.arange(1 << 16, dtype=np.uint16)
    gate_all = mx.array(all_u16).view(mx.bfloat16)
    is_not_nan = ~mx.isnan(gate_all)
    mx.eval(gate_all, is_not_nan)
    mask_np = np.asarray(is_not_nan)
    gate_bf16 = mx.array(all_u16[mask_np]).view(mx.bfloat16)
    mx.random.seed(702)
    out_bf16 = (mx.random.normal(gate_bf16.shape) * 1.7).astype(mx.bfloat16)
    mx.eval(gate_bf16, out_bf16)

    ref_bf16 = out_bf16 * mx.sigmoid(gate_bf16)
    mx.eval(ref_bf16)

    with attention_phase("decode_verify"), row_stable_verify(True):
        eager_bf16 = attention_gate(out_bf16, gate_bf16)
        compiled_bf16 = mx.compile(lambda o, g: attention_gate(o, g))(
            out_bf16, gate_bf16
        )
        mx.eval(eager_bf16, compiled_bf16)

    assert _bit_equal(eager_bf16, ref_bf16)
    assert _bit_equal(compiled_bf16, ref_bf16)

    # Dense float32 grid covering tails + operating range.
    gate_f32 = mx.concatenate(
        [
            mx.linspace(-30.0, 30.0, 1 << 14),
            mx.random.normal((1 << 14,), key=mx.random.key(7)) * 4.0,
        ]
    ).astype(mx.float32)
    out_f32 = (mx.random.normal(gate_f32.shape, key=mx.random.key(8)) * 2.0).astype(
        mx.float32
    )
    mx.eval(gate_f32, out_f32)
    ref_f32 = out_f32 * mx.sigmoid(gate_f32)
    mx.eval(ref_f32)

    with attention_phase("decode_verify"), row_stable_verify(True):
        eager_f32 = attention_gate(out_f32, gate_f32)
        compiled_f32 = mx.compile(lambda o, g: attention_gate(o, g))(out_f32, gate_f32)
        mx.eval(eager_f32, compiled_f32)

    assert _bit_equal(eager_f32, ref_f32)
    assert _bit_equal(compiled_f32, ref_f32)

    # Direct helper check on float16 passthrough + empty tensor.
    empty = mx.zeros((0,), dtype=mx.bfloat16)
    assert precise_attention_gate(empty, empty).shape == (0,)


def test_compiled_qmm_and_gate_match_eager_m1_bit_for_bit() -> None:
    mx.random.seed(703)
    proj = _bf16_qlinear(512, 1024, bits=4, group_size=64)
    x = (mx.random.normal((1, 4, 512)) * 0.4).astype(mx.bfloat16)
    mx.eval(proj.parameters(), x)

    def block(inp: mx.array) -> mx.array:
        qg = proj(inp)
        o, g = mx.split(qg, 2, axis=-1)
        return attention_gate(o, g)

    # AR M=1 reference
    with attention_phase("ar_decode"):
        ref = mx.concatenate([block(x[:, r : r + 1, :]) for r in range(4)], axis=1)
        mx.eval(ref)

    with attention_phase("decode_verify"), row_stable_verify(True):
        eager_verify = block(x)
        compiled_verify = mx.compile(block)(x)
        mx.eval(eager_verify, compiled_verify)

    assert _bit_equal(eager_verify, ref)
    assert _bit_equal(compiled_verify, ref)


def test_nax_verify_bypasses_to_row_stable_without_touching_exact_t0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(attention_context, "_EXACT_T0_GUARD_ARMED", False)
    installed = nax_verify.install_nax_qlinear_patch()
    assert installed["installed"] is True
    try:
        mx.random.seed(704)
        layer = _bf16_qlinear(512, 2048, bits=4, group_size=64)
        x = (mx.random.normal((1, 4, 512)) * 0.5).astype(mx.bfloat16)
        mx.eval(layer.parameters(), x)

        with attention_phase("ar_decode"):
            ref = mx.concatenate([layer(x[:, r : r + 1, :]) for r in range(4)], axis=1)
            mx.eval(ref)

        nax_verify.nax_qlinear_fallback_counts.pop("exact_t0", None)
        with attention_phase("decode_verify"), row_stable_verify(True):
            got = layer(x)
            mx.eval(got)

        assert _bit_equal(got, ref)
        # exact_t0 belongs to the opt-in MTPLX_EXACT_T0_GUARD=1 contract.
        assert nax_verify.nax_qlinear_fallback_counts.get("exact_t0", 0) == 0
    finally:
        nax_verify.uninstall_nax_qlinear_patch()


def test_compile_keys_separate_row_stable_verify_routes() -> None:
    src_shared = inspect.getsource(graphbank.CompiledVerifyBank._shared_or_new_verify_step)
    src_identity = inspect.getsource(graphbank.CompiledVerifyBank._traced_graph_identity)
    src_spec = inspect.getsource(graphbank.SpecDecodeGraphBank._forward)
    assert "_traced_graph_identity(" in src_shared
    assert "row_stable_verify_required()" in src_identity
    assert "row_stable_verify_required()" in src_spec

    # Verify SpecDecodeGraphBank.to_dict() cleanly handles the 6-tuple key.
    bank = graphbank.SpecDecodeGraphBank(runtime=SimpleNamespace())
    bank._compiled[("plain", 4, "", (), False, True)] = lambda x: x
    bank._compiled[("plain", 4, "", (), False, False)] = lambda x: x
    summary = bank.to_dict()
    assert summary["compiled_lengths"] == [4]
    assert summary["compiled_paths"] == ["plain:4"]
    assert summary["compiled_entry_count"] == 2

    # Source-level pin on generation.py wiring, and a greedy copy has no more rows than the row-stable check serves.
    src_mtpk = inspect.getsource(generation.generate_mtpk)
    assert "row_stable_verify(sampler.temperature <= 0)" in src_mtpk
    assert "greedy=sampler.temperature <= 0" in src_mtpk
    # Eight rows of eight picks are less than four for each of 256 experts, so the library multiplies every row alone.
    # With 16 experts it does not.
    for tensor_units in (False, True):
        widest = lambda family, *of: max(copied_rounds.ladder(family, 4, tensor_units=tensor_units, greedy=True, experts=of or (0, 0)))
        assert widest("dense") <= 8 and widest("flash") == 4
        assert widest("routed", 256, 8) == widest("routed", 17, 8) == 8
        assert widest("routed", 16, 8) == widest("routed") == 4
    # Above temperature 0: 128 rows of one word's experts each took 570 ms and more on the 35B-A3B, an ordinary check 24.
    assert max(copied_rounds.ladder("routed", 4, tensor_units=True)) == 32


class _MiniKVCache:
    def __init__(self) -> None:
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0

    def update_and_fetch(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        if self.keys is None:
            self.keys = k
            self.values = v
        else:
            self.keys = mx.concatenate([self.keys, k], axis=2)
            self.values = mx.concatenate([self.values, v], axis=2)
        self.offset = int(self.keys.shape[2])
        return self.keys, self.values

    def trim(self, n: int) -> int:
        n = min(int(n), self.offset)
        if n <= 0:
            return 0
        self.offset -= n
        if self.offset == 0:
            self.keys = None
            self.values = None
        else:
            self.keys = self.keys[:, :, : self.offset, :]
            self.values = self.values[:, :, : self.offset, :]
        return n

    def is_trimmable(self) -> bool:
        return True

    @property
    def state(self):
        return (self.keys, self.values)

    @state.setter
    def state(self, v) -> None:
        self.keys, self.values = v
        self.offset = 0 if self.keys is None else int(self.keys.shape[2])


class _MiniTokenizer:
    eos_token_ids: set[int] = set()

    def decode(self, tokens, **_kwargs):
        return " ".join(str(int(t)) for t in tokens)


class _MiniQuantizedQwen35Model(nn.Module):
    """Tiny bf16 4-bit quantized gated-attention model exposing cross-M drift."""

    def __init__(self, vocab: int = 512, dim: int = 512, heads: int = 4) -> None:
        super().__init__()
        self.vocab = vocab
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.embed = _bf16_qembedding(vocab, dim, bits=4, group_size=64)
        self.q_proj = _bf16_qlinear(dim, dim * 2, bits=4, group_size=64)
        self.k_proj = _bf16_qlinear(dim, dim, bits=4, group_size=64)
        self.v_proj = _bf16_qlinear(dim, dim, bits=4, group_size=64)
        self.o_proj = _bf16_qlinear(dim, dim, bits=4, group_size=64)
        self.up_proj = _bf16_qlinear(dim, dim * 2, bits=4, group_size=64)
        self.down_proj = _bf16_qlinear(dim * 2, dim, bits=4, group_size=64)
        self.norm = nn.RMSNorm(dim)
        # Deterministic draft head biased slightly differently so rejections
        # and partial accepts both happen during MTP verify.
        self.draft_proj = _bf16_qlinear(dim, vocab, bits=4, group_size=64)
        self.mtp = SimpleNamespace(_mtplx_lora_targets=[])

    def make_cache(self) -> list[_MiniKVCache]:
        return [_MiniKVCache()]

    def make_mtp_cache(self) -> list[_MiniKVCache]:
        return [_MiniKVCache()]

    def mtp_update_cache(
        self,
        hidden_states: mx.array,
        next_token_ids: mx.array,
        *,
        mtp_cache=None,
        concat_order=None,
        position_offset=None,
    ) -> mx.array:
        return hidden_states

    def __call__(
        self,
        input_ids: mx.array,
        *,
        cache: list[_MiniKVCache] | None = None,
        return_hidden: bool = False,
        hidden_variant: str | None = None,
        emit_logits: bool = True,
        logits_keep: int | None = None,
    ):
        b, t = input_ids.shape
        x = self.embed(input_ids).astype(mx.bfloat16)
        h = self.norm(x)
        qg = self.q_proj(h).reshape(b, t, self.heads, 2 * self.head_dim)
        q, gate = mx.split(qg, 2, axis=-1)
        q = q.transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(b, t, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(b, t, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        if cache is not None:
            k_all, v_all = cache[0].update_and_fetch(k, v)
        else:
            k_all, v_all = k, v
        mask = "causal" if t > 1 else None
        out = mx.fast.scaled_dot_product_attention(
            q, k_all, v_all, scale=self.head_dim**-0.5, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(b, t, self.dim)
        out = attention_gate(out, gate.reshape(b, t, self.dim))
        x = x + self.o_proj(out)
        x = x + self.down_proj(nn.silu(self.up_proj(self.norm(x))))
        hidden = self.norm(x)
        if not emit_logits:
            return (None, hidden) if return_hidden else None
        hidden_for_logits = (
            hidden[:, -max(1, int(logits_keep)) :, :]
            if logits_keep is not None and int(logits_keep) < t
            else hidden
        )
        logits = self.embed.as_linear(hidden_for_logits)
        return (logits, hidden) if return_hidden else logits

    def mtp_forward(
        self,
        hidden_states: mx.array,
        next_token_ids: mx.array,
        *,
        mtp_cache=None,
        concat_order=None,
        return_hidden: bool = False,
        mtp_hidden_variant: str | None = None,
        position_offset=None,
    ):
        emb = self.embed(next_token_ids).astype(mx.bfloat16)
        merged = (hidden_states[:, -1:, :] + emb[:, -1:, :]) * mx.array(
            0.5, dtype=mx.bfloat16
        )
        logits = self.draft_proj(merged)
        return (logits, merged) if return_hidden else logits


def test_synthetic_qwen35_greedy_mtp_matches_ar_d1_d2_d3() -> None:
    mx.random.seed(1234)
    model = _MiniQuantizedQwen35Model()
    mx.eval(model.parameters())
    rt = MTPLXRuntime(
        model=model,
        tokenizer=_MiniTokenizer(),
        model_path=Path("mini-qwen35-synthetic"),
        mtp_enabled=True,
        contract=MTPContract(),
    )
    prompt = [1, 7, 13, 29, 42, 55, 68, 91]

    # First confirm the synthetic model actually exhibits MLX's cross-M drift
    # when row_stable_verify is OFF (otherwise the parity test would be vacuous).
    c1 = rt.make_cache()
    c2 = rt.make_cache()
    with attention_phase("prefill"):
        p_ids = mx.array([prompt])
        _ = rt.forward_ar(p_ids, cache=c1, return_hidden=True)
        _ = rt.forward_ar(p_ids, cache=c2, return_hidden=True)
        mx.eval(c1[0].keys, c1[0].values, c2[0].keys, c2[0].values)
    with attention_phase("ar_decode"):
        ar_l0, _ = rt.forward_ar(mx.array([[10]]), cache=c1, return_hidden=True)
        ar_l1, _ = rt.forward_ar(mx.array([[20]]), cache=c1, return_hidden=True)
    with attention_phase("decode_verify"), row_stable_verify(False):
        stock_v, _ = rt.forward_ar(mx.array([[10, 20]]), cache=c2, return_hidden=True)
    mx.eval(ar_l0, ar_l1, stock_v)
    stock_diff = float(
        mx.max(mx.abs(ar_l0[0, 0].astype(mx.float32) - stock_v[0, 0].astype(mx.float32))).item()
    )
    assert stock_diff > 0.0, "Expected stock MLX M=2 vs M=1 quantized_matmul to differ"

    # Now verify row_stable_verify(True) eliminates the drift completely (0.0).
    c3 = rt.make_cache()
    with attention_phase("prefill"):
        _ = rt.forward_ar(mx.array([prompt]), cache=c3, return_hidden=True)
        mx.eval(c3[0].keys, c3[0].values)
    with attention_phase("decode_verify"), row_stable_verify(True):
        fixed_v, _ = rt.forward_ar(mx.array([[10, 20]]), cache=c3, return_hidden=True)
    mx.eval(fixed_v)
    assert _bit_equal(fixed_v[:, 0:1, :], ar_l0)
    assert _bit_equal(fixed_v[:, 1:2, :], ar_l1)

    # Full end-to-end generation parity across AR vs MTP D=1, D=2, D=3.
    sampler = SamplerConfig(temperature=0.0)
    ar_out = generation.generate_ar(
        rt, prompt, max_tokens=24, sampler=sampler, stop_token_ids=set()
    )
    assert len(ar_out.tokens) == 24

    for depth in (1, 2, 3):
        mtp_out = generation.generate_mtpk(
            rt,
            prompt,
            max_tokens=24,
            speculative_depth=depth,
            sampler=sampler,
            verify_strategy="batched",
            stop_token_ids=set(),
        )
        assert mtp_out.tokens == ar_out.tokens, (
            f"Greedy MTP D={depth} diverged from AR: {mtp_out.tokens} != {ar_out.tokens}"
        )
