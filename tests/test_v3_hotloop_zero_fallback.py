"""Wave 3A-Plus (W3P-2): Deep hot-loop & V3 kernel wiring zero-fallback audit suite.

CPU / mock / tiny-synthetic unit tests ONLY (Law 5 — zero real model weight loads,
zero GPU model launches). Covers all 8 audited hot-loop seams:
  1. 35B-A3B & Qwen3.5/3.6/3.8 Dense/MoE hot loop (cell-fenced MoE panel,
     auto-wired v3_dense_mlp, C2F sampler refresh + pin, prebound hot loop,
     lookup-copy & V3 verifier EOS/final token + stop-commit order).
  2. Direct C++/Metal V3RoundCoordinator, grammar mask routing, batch_size ABI.
  3. Qwen4 Day-Zero matrix (Dense H=5120 64L no-PLE, MoE 256E top_k=8 PLE,
     1M context, HF quantization_config, v3_dense_mlp & v3_affine_panel dispatch).
  4. Inkling-2-Mini (overnight harness env-var alias parity + C++ grammar mask
     nb::list conversion + complete RoundSlotInput population).
  5. Post-image turns (Law 1: RoundLane mtp_update_cache position_offset,
     generate_ar vision M-RoPE decode & tail scope, v3_paged_attention rope_delta).
  6. Multi-stream / batched B=2..16 (context-local prefill tokens without global
     os.environ mutation; multi-slot V3PagedKvLayerState & batched attention).
  7. S-Mode zero-leak isolation (P1-15: zero mtplx.smode import/alloc in LOSSLESS).
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
from collections import Counter
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("mlx.core")
import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_default_device(monkeypatch: pytest.MonkeyPatch):
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "off")
    try:
        yield
    finally:
        mx.set_default_device(previous)


# ---------------------------------------------------------------------------
# Helpers: tiny synthetic models & runtimes (CPU-only, zero real weights)
# ---------------------------------------------------------------------------


def _quantized_fp16_linear(in_dim: int, out_dim: int, *, bits: int = 4, group_size: int = 64):
    lin = nn.Linear(in_dim, out_dim, bias=False)
    lin.weight = lin.weight.astype(mx.float16)
    return lin.to_quantized(group_size=group_size, bits=bits)


class _TinyQuantDenseMLP(nn.Module):
    def __init__(self, hidden: int = 64, inter: int = 128, bits: int = 4, group_size: int = 64):
        super().__init__()
        self.gate_proj = _quantized_fp16_linear(hidden, inter, bits=bits, group_size=group_size)
        self.up_proj = _quantized_fp16_linear(hidden, inter, bits=bits, group_size=group_size)
        self.down_proj = _quantized_fp16_linear(inter, hidden, bits=bits, group_size=group_size)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyDenseLayer(nn.Module):
    def __init__(self, hidden: int = 64, inter: int = 128):
        super().__init__()
        self.is_linear = False
        self.mlp = _TinyQuantDenseMLP(hidden=hidden, inter=inter)


class _TinyDenseModel(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 64, inter: int = 128):
        super().__init__()
        self.args = SimpleNamespace(model_type="qwen3_5_text", tie_word_embeddings=False)
        self.model = SimpleNamespace(layers=[_TinyDenseLayer(hidden=hidden, inter=inter)])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)


class _TrimmableDummyCache:
    """Minimal trimmable cache for deterministic CPU generation tests."""

    def __init__(self) -> None:
        self.offset = 0
        self.tokens: list[int] = []

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n_trim = max(0, min(int(n), self.offset))
        self.offset -= n_trim
        if n_trim > 0:
            del self.tokens[-n_trim:]
        return n_trim


class _TinyScriptedRuntime:
    """Minimal synthetic MTPLXRuntime-compatible stub for deterministic CPU loop tests."""

    def __init__(
        self,
        *,
        vocab: int = 16,
        hidden: int = 16,
        next_token_fn: Any = None,
        mtp_enabled: bool = True,
        dense_model: Any = None,
    ) -> None:
        self.vocab = vocab
        self.hidden = hidden
        self.next_token_fn = next_token_fn or (lambda seq: (seq[-1] + 1) % vocab)
        self.mtp_enabled = mtp_enabled
        self.backend_id = "qwen3_5"
        self.model = (
            dense_model
            if dense_model is not None
            else SimpleNamespace(args=SimpleNamespace(model_type="qwen3_5"))
        )
        self.config = SimpleNamespace(model_type="qwen3_5", vocab_size=vocab, hidden_size=hidden)
        self.raw_config = {"model_type": "qwen3_5", "vocab_size": vocab, "hidden_size": hidden}
        self.contract = SimpleNamespace(
            concat_order="hidden_then_embed", mtp_hidden_variant="post_norm"
        )
        self.tokenizer = SimpleNamespace(
            eos_token_id=None,
            eos_token_ids=set(),
            decode=lambda ids, **_kw: " ".join(str(int(t)) for t in ids),
        )
        self.a3b_compiled_target_prefix_factory = None
        self.a3b_whole_moe_installed = False
        self.qwen4_relaxed_draft_ties = False
        self.mtp_adapter_path = None
        self.forward_ar_calls: list[dict[str, Any]] = []

    def make_cache(self):
        return [_TrimmableDummyCache()]

    def make_mtp_cache(self):
        return None

    def embed_tokens(self, input_ids: mx.array) -> mx.array:
        b, seq = int(input_ids.shape[0]), int(input_ids.shape[1])
        return mx.zeros((b, seq, self.hidden), dtype=mx.float32)

    def _one_hot_logits(self, token_id: int) -> mx.array:
        arr = np.full((self.vocab,), -10.0, dtype=np.float32)
        arr[int(token_id) % self.vocab] = 10.0
        return mx.array(arr)

    def forward_ar(
        self,
        input_ids: mx.array,
        *,
        cache: Any = None,
        return_hidden: bool = False,
        hidden_variant: str | None = None,
        input_embeddings: mx.array | None = None,
        **_kw: Any,
    ):
        from mtplx.dense_mrope import dense_mrope_state
        from mtplx.generation import current_prefill_context_tokens

        ids = [int(x) for x in np.asarray(input_ids).reshape(-1).tolist()]
        entry = cache[0]
        self.forward_ar_calls.append(
            {
                "ids": list(ids),
                "offset_before": int(entry.offset),
                "dense_mrope": dense_mrope_state(),
                "prefill_ctx_tokens": current_prefill_context_tokens(-1),
            }
        )
        rows = []
        for tok in ids:
            entry.tokens.append(tok)
            entry.offset += 1
            nxt = int(self.next_token_fn(list(entry.tokens)))
            rows.append(self._one_hot_logits(nxt))
        logits = mx.stack(rows, axis=0)[None, :, :]
        if return_hidden:
            hid = mx.zeros((1, len(ids), self.hidden), dtype=mx.float32)
            return logits, hid
        return logits

    def forward_ar_capture(
        self, input_ids: mx.array, *, cache: Any = None, return_hidden: bool = True, **kw: Any
    ):
        out = self.forward_ar(input_ids, cache=cache, return_hidden=return_hidden, **kw)
        if return_hidden:
            return out[0], out[1], None
        return out, None

    def draft_mtp(
        self, hidden: mx.array, token_ids: mx.array, *, mtp_cache: Any = None, **_kw: Any
    ):
        tok = int(np.asarray(token_ids).reshape(-1)[-1])
        logits = self._one_hot_logits((tok + 1) % self.vocab)[None, None, :]
        return logits, hidden


# ---------------------------------------------------------------------------
# SEAM 1: 35B-A3B & Qwen3.5/3.6/3.8 Dense/MoE hot loop
# ---------------------------------------------------------------------------


def test_seam1_v3_panel_supports_geometry_tuple_truthiness_and_zero_copy_residual(monkeypatch):
    from mtplx import generation
    from mtplx.kernels.expert_block import v3_panel

    class _FakeInner:
        def __init__(self, top_k: int = 8):
            self.block = SimpleNamespace()
            self.geometry = SimpleNamespace(top_k=top_k, experts=128, dtype=mx.float16)
            self.calls: list[tuple[int, int]] = []

        def __call__(self, h, x, *, draft: bool = False):
            self.calls.append((int(x.shape[0]), int(x.shape[1])))
            return x

    # 1. supports_geometry returning (False, "reason") MUST NOT be treated as truthy!
    stats = {
        "class_a_4launch_calls": 0,
        "v3_panel_calls": 0,
        "v3_panel_rows": 0,
        "stock_fallback_calls": 0,
        "v3_panel_errors": 0,
        "class_a_widths": set(),
        "v3_panel_widths": set(),
    }
    monkeypatch.setattr(v3_panel, "supports_geometry", lambda _g: (False, "unsupported_bits_2"))
    forward_called: list[Any] = []
    monkeypatch.setattr(
        v3_panel,
        "forward_v3_panel",
        lambda block, g, h, x: (forward_called.append(h), x)[1],
    )
    binding = generation._V3PanelFencedBinding(_FakeInner(top_k=8), stats)
    out = binding(None, mx.zeros((1, 8, 16)))
    assert out is None
    assert forward_called == []
    assert stats["v3_panel_calls"] == 0
    assert stats["stock_fallback_calls"] == 1
    assert stats["last_decline_reason"] == "unsupported_bits_2"

    # 2. Cell-fence: B=1, M=1..4, top_k=8 keeps Class-A; M>=8 / B>1 / top_k!=8 hits v3_panel
    #    with h=None passed directly (zero mx.zeros allocation).
    monkeypatch.setattr(v3_panel, "supports_geometry", lambda _g: (True, None))
    inner8 = _FakeInner(top_k=8)
    binding8 = generation._V3PanelFencedBinding(inner8, stats)
    assert binding8(None, mx.zeros((1, 4, 16))) is not None
    assert len(inner8.calls) == 1
    assert stats["class_a_4launch_calls"] == 1
    assert stats["v3_panel_calls"] == 0

    for shape in ((1, 8, 16), (2, 1, 16)):
        assert binding8(None, mx.zeros(shape)) is not None
    assert stats["v3_panel_calls"] == 2
    assert forward_called == [None, None]

    inner10 = _FakeInner(top_k=10)
    binding10 = generation._V3PanelFencedBinding(inner10, stats)
    assert binding10(None, mx.zeros((1, 1, 16))) is not None
    assert inner10.calls == []
    assert stats["v3_panel_calls"] == 3
    assert forward_called[-1] is None


def test_seam1_ensure_v3_dense_wiring_auto_installs_idempotently_and_cell_fences(monkeypatch):
    from mtplx import generation
    from mtplx.engine.contracts import ComputeMode
    from mtplx.kernels import v3_dense_mlp
    from mtplx.models import qwen35_v3_wiring as wiring
    from mtplx.sampling import SamplerConfig

    wiring.reset_v3_dense_route_counts()
    model = _TinyDenseModel(vocab=32, hidden=64, inter=128)
    rt = _TinyScriptedRuntime(vocab=32, hidden=64, dense_model=model)

    r1 = generation._ensure_v3_dense_wiring(rt, ComputeMode.LOSSLESS)
    assert r1["installed"] is True, r1
    assert r1["mlp_layers_wired"] == 1
    assert r1["mlp_cell_fence"] == [4, 8]
    wrapped_cls = type(model.model.layers[0].mlp)

    # Second call must be O(1) idempotent without double-wrapping mlp.__class__.
    r2 = generation._ensure_v3_dense_wiring(rt, ComputeMode.LOSSLESS)
    assert r2["installed"] is True
    assert type(model.model.layers[0].mlp) is wrapped_cls

    # Verify cell fence: M=1 -> stock, M=4/8 -> v3_dense_mlp, M=16 -> stock.
    # Stub _is_gpu_metal -> True and dense_mlp_forward so CPU unit test exercises exact gate.
    v3_calls: list[int] = []

    def _stub_dense_mlp(x, gate_proj, up_proj, down_proj, *, residual=None, mode="gemv"):
        v3_calls.append(int(x.shape[0]) * int(x.shape[1]))
        assert mode == "gemv"
        return mx.zeros_like(x)

    monkeypatch.setattr(wiring, "_is_gpu_metal", lambda: True)
    monkeypatch.setattr(v3_dense_mlp, "dense_mlp_forward", _stub_dense_mlp)
    mlp = model.model.layers[0].mlp
    _ = mlp(mx.zeros((1, 1, 64), dtype=mx.float16))
    _ = mlp(mx.zeros((1, 4, 64), dtype=mx.float16))
    _ = mlp(mx.zeros((2, 4, 64), dtype=mx.float16))  # B=2, S=4 -> M=8!
    _ = mlp(mx.zeros((1, 16, 64), dtype=mx.float16))
    assert v3_calls == [4, 8]
    counts = wiring.v3_dense_route_counts()
    assert counts["mlp.stock_m1_preserved"] == 1
    assert counts["mlp.v3_dense_verify"] == 2
    assert counts["mlp.stock_wide_m_preserved"] == 1

    # Env kill-switch disables cleanly.
    monkeypatch.setenv("MTPLX_V3_DENSE_WIRING", "0")
    assert generation._ensure_v3_dense_wiring(rt, ComputeMode.LOSSLESS) == {
        "installed": False,
        "reason": "env_disabled",
    }

    # generate_ar surfaces v3_dense_wiring in stats.v3_runtime_receipt.
    monkeypatch.setenv("MTPLX_V3_DENSE_WIRING", "1")
    out_ar = generation.generate_ar(
        rt,
        [1, 2, 3],
        max_tokens=2,
        sampler=SamplerConfig(temperature=0.0),
    )
    assert out_ar.stats.v3_runtime_receipt["v3_dense_wiring"]["installed"] is True


def test_seam1_c2f_refreshes_sampler_params_on_reuse_and_round_pins_full_head():
    from mtplx import generation, round_program
    from mtplx.sampling import SamplerConfig

    full_head = nn.Linear(32, 64, bias=False)
    fake_c2f = SimpleNamespace(
        full_head=full_head,
        screen_and_evaluate=lambda *a, **k: None,
        vocab_size=64,
        hidden_size=32,
        coarse_bits=3,
        coarse_group_size=64,
        shortlist_k=16,
        temperature=1.0,
        top_k=20,
        top_p=0.95,
        coarse_vocab_bytes=lambda: 1024,
    )

    class _FakeTextModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = nn.Linear(4, 4, bias=False)
            self._mtplx_coarse_to_fine_draft_head = fake_c2f
            self._mtplx_draft_lm_head = fake_c2f

    text = _FakeTextModule()
    rt = SimpleNamespace(model=text)

    head, receipt = generation._maybe_install_coarse_to_fine_draft_head(
        rt,
        sampler=SamplerConfig(temperature=0.7, top_k=40, top_p=0.9),
        draft_sampler=SamplerConfig(temperature=0.7, top_k=40, top_p=0.9),
    )
    assert head is fake_c2f
    assert receipt["reused"] is True
    assert fake_c2f.temperature == pytest.approx(0.7)
    assert fake_c2f.top_k == 40
    assert fake_c2f.top_p == pytest.approx(0.9)

    # _round_pins must include full_head.weight even though fake_c2f has no .parameters().
    pins = round_program._round_pins(rt)
    assert any(p is full_head.weight for p in pins)


def test_seam1_prebound_hotloop_zero_per_round_env_or_policy_lookups():
    from mtplx import generation

    src = inspect.getsource(generation.generate_mtpk)
    decode_loop = src.split("while len(tokens) < max_tokens:", 1)[1]
    for forbidden in (
        "adaptive_width_policy",
        '_env_int("MTPLX_LOOKUP_CHAIN_MAX_DRAFT_LEN"',
        '_env_truthy("MTPLX_SKIP_VERIFY_SNAPSHOT")',
        '_env_enabled_default_on("MTPLX_BATCHED_GREEDY_ACCEPT")',
        '_env_truthy("MTPLX_V3_VERIFIER")',
        "_omit_speculative_bonus_enabled()",
    ):
        assert forbidden not in decode_loop, f"hot loop must pre-bind {forbidden}"


def test_seam1_lookup_copy_and_v3_verifier_never_drop_eos_or_final_token(monkeypatch):
    from mtplx import generation
    from mtplx.sampling import SamplerConfig

    monkeypatch.setenv("MTPLX_LOOKUP_CHAIN", "1")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")

    # 1. Lookup-copy proposes [5, 6, 7] where 7 is EOS.
    #    Verify EOS is emitted (never dropped) and cache trims before/at stop.
    prompt = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4]

    def _next_tok(seq: list[int]) -> int:
        last = seq[-1]
        if last == 4:
            return 5
        if last == 5:
            return 6
        if last == 6:
            return 7  # EOS
        return 8

    rt = _TinyScriptedRuntime(vocab=16, hidden=16, next_token_fn=_next_tok)
    out = generation.generate_mtpk(
        rt,
        prompt,
        max_tokens=4,
        sampler=SamplerConfig(temperature=0.0),
        speculative_depth=2,
        verify_strategy="batched",
        stop_token_ids={7},
    )
    assert out.tokens == [5, 6, 7]
    assert out.finish_reason == "stop"

    # 2. Bonus/correction ITSELF is the exact final max_tokens token
    #    (v3_verifier sets bonus_token_id=10 and pending_input_token_id=None).
    prompt2 = [1, 2, 3, 4, 5, 9, 1, 2, 3, 4]

    def _next_tok2(seq: list[int]) -> int:
        last = seq[-1]
        if last == 4:
            return 5
        if last == 5:
            return 10  # disagrees with lookup draft 9 -> correction token = 10 at max_tokens=2!
        return 11

    rt2 = _TinyScriptedRuntime(vocab=16, hidden=16, next_token_fn=_next_tok2)
    out2 = generation.generate_mtpk(
        rt2,
        prompt2,
        max_tokens=2,
        sampler=SamplerConfig(temperature=0.0),
        speculative_depth=2,
        verify_strategy="batched",
        stop_token_ids=set(),
    )
    assert out2.tokens == [5, 10]
    assert out2.stats.v3_lookup_chain["rounds"] >= 1

    # 3. MTPLX_V3_VERIFIER=1 on MTP chain: bonus/correction at EOS/max_tokens preserved.
    monkeypatch.setenv("MTPLX_LOOKUP_CHAIN", "0")
    monkeypatch.setenv("MTPLX_V3_VERIFIER", "1")
    rt3 = _TinyScriptedRuntime(vocab=16, hidden=16, next_token_fn=lambda seq: (seq[-1] + 1) % 16)
    out3 = generation.generate_mtpk(
        rt3,
        [1, 2, 3],
        max_tokens=3,
        sampler=SamplerConfig(temperature=0.0),
        speculative_depth=1,
        verify_strategy="batched",
        stop_token_ids=set(),
    )
    assert out3.tokens == [4, 5, 6]
    assert out3.stats.v3_verifier["rounds"] >= 1


# ---------------------------------------------------------------------------
# SEAM 2: Direct C++/Metal V3RoundCoordinator & C++ grammar masking
# ---------------------------------------------------------------------------


def test_seam2_coordinator_grammar_masks_numpy_and_batch_size_abi():
    from mtplx.engine import contracts
    from mtplx.round_program import RoundCoverageTracker, V3RoundCoordinator

    coord = V3RoundCoordinator()
    logits = mx.array(np.arange(3 * 64, dtype=np.float32).reshape(1, 3, 64))
    raw_before = np.asarray(logits).copy()

    # Row 0 allows tokens 0, 5; Row 1 allows token 33; Row 2 allows token 63 (bit 31).
    bitmask = np.zeros((3, 2), dtype=np.uint32)
    bitmask[0, 0] = np.uint32((1 << 0) | (1 << 5))
    bitmask[1, 1] = np.uint32(1 << (33 - 32))
    bitmask[2, 1] = np.uint32(1 << (63 - 32))

    masked, receipt = coord.apply_grammar_masks_on_device(logits, bitmask, offset=7)
    mx.eval(masked)
    masked_np = np.asarray(masked)
    # Caller raw logits must remain untouched.
    assert np.array_equal(np.asarray(logits), raw_before)
    assert np.isfinite(masked_np[0, 0, 0]) and np.isfinite(masked_np[0, 0, 5])
    assert np.isneginf(masked_np[0, 0, 1])
    assert np.isfinite(masked_np[0, 1, 33]) and np.isneginf(masked_np[0, 1, 0])
    assert np.isfinite(masked_np[0, 2, 63]) and np.isneginf(masked_np[0, 2, 62])
    assert receipt["route"] in {"v3_round_builder_cb", "mlx_vectorized_fallback"}

    # apply_constraint_window_masks: custom vs llguidance-shaped constraint.
    class _CustomConstraint:
        def mask_window_logits(self, l, toks):
            return l

    _, rec_custom = coord.apply_constraint_window_masks(_CustomConstraint(), logits, [0, 1])
    assert rec_custom["route"] == "custom_constraint"
    assert rec_custom["gpu_grammar_masked"] is False

    class _LlgConstraint:
        _matcher = object()

        def _bind(self, v):
            pass

        def _check_matcher_error(self):
            pass

        def mask_window_logits(self, l, toks):
            return l

    _, rec_llg = coord.apply_constraint_window_masks(_LlgConstraint(), logits, [0, 1])
    assert rec_llg["route"] == "llg_metal_kernel"
    assert rec_llg["gpu_grammar_masked"] is True

    cov = RoundCoverageTracker()
    cov.record_round(native=True, route="v3_bank", grammar_masked_native=True)
    assert cov.to_dict()["grammar_masked_native_rounds"] == 1

    # Verify execute_two_cb_tree_commit forwards batch_size and committed_base_offset in ABI.
    captured_slot_bytes: list[bytes] = []

    class _StubBuilder:
        def execute_two_cb_round(self, slot_bytes, commit_bytes, **_kw):
            captured_slot_bytes.append(bytes(slot_bytes))
            return {
                "status": 0,
                "error": "",
                "commit_abi": bytes(commit_bytes),
                "flight_abi": bytes(contracts.DispatchFlightABI(cb_count=2)),
                "receipt_abi": bytes(contracts.RuntimeReceiptABI(native_rounds=1)),
                "timing": {},
            }

    coord._builder = _StubBuilder()
    coord._available = True
    commit_rec = coord.execute_two_cb_tree_commit(
        slot_id=0,
        width=4,
        path_row_indices=[0, 1],
        offset=42,
        batch_size=4,
    )
    assert commit_rec["native"] is True
    assert commit_rec["cb_count"] == 2
    assert captured_slot_bytes
    slot_abi = contracts.RoundSlotInputABI.from_buffer_copy(captured_slot_bytes[0])
    assert int(slot_abi.batch_size) == 4
    assert int(slot_abi.committed_base_offset) == 42


# ---------------------------------------------------------------------------
# SEAM 3: Qwen4 Day-Zero Matrix (Dense H=5120 64L, MoE 256E top_k=8, 1M ctx)
# ---------------------------------------------------------------------------


def test_seam3_fences_v3_plan_day0_qwen4_dense_moe_1m_and_hf_quantization_config():
    from mtplx.backends import fences

    # 1. Qwen4 Dense: H=5120, 64L, MTP, NO PLE, HF quantization_config, 1M context.
    qwen4_dense_cfg = {
        "model_type": "qwen4",
        "quantization_config": {"bits": 4, "group_size": 64},
        "text_config": {
            "model_type": "qwen4_text",
            "hidden_size": 5120,
            "num_hidden_layers": 64,
            "intermediate_size": 15360,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "mhc_num_streams": 4,
            "mhc_low_rank": 640,
            "qsa_num_heads": 4,
            "qsa_head_dim": 128,
            "qsa_kv_ratio": 4,
            "layer_types": (
                ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 16
            ),
            "max_position_embeddings": 1_048_576,
        },
    }
    plan_dense = fences.v3_plan(qwen4_dense_cfg, context_len=1_048_576, verify_width=4)
    assert plan_dense is not None
    assert plan_dense.serves("v3_dense_mlp")
    assert plan_dense.serves("v3_gdn_tree")
    assert plan_dense.serves("v3_hc_decode")
    assert plan_dense.serves("v3_qsa_index")
    assert plan_dense.serves("v3_gqa_paged_attend")

    # 2. Qwen4 MoE: 256 experts, top_k=8, layer-2 PLE, non-closed-set QSA dims, 1M context.
    qwen4_moe_cfg = {
        "model_type": "qwen4_moe",
        "quantization_config": {"bits": 4, "group_size": 64},
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 4096,
            "num_hidden_layers": 64,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 1024,
            "shared_expert_intermediate_size": 2048,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "mhc_num_streams": 4,
            "mhc_low_rank": 512,
            "qsa_num_heads": 8,
            "qsa_head_dim": 96,  # non-closed-set head_dim % 32 == 0!
            "qsa_kv_ratio": 8,  # non-closed-set ratio!
            "layer_types": (
                ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 16
            ),
            "max_position_embeddings": 1_048_576,
        },
    }
    plan_moe = fences.v3_plan(qwen4_moe_cfg, context_len=1_048_576, verify_width=4)
    assert plan_moe is not None
    assert plan_moe.serves("v3_affine_moe_panel")
    assert plan_moe.serves("v3_gdn_tree")
    assert plan_moe.serves("v3_hc_decode")
    assert plan_moe.serves("v3_qsa_index")
    assert plan_moe.serves("v3_gqa_paged_attend")


def test_seam3_qwen4_dense_mlp_cell_fences_v3_dense_mlp(monkeypatch):
    from mtplx.kernels import v3_dense_mlp
    from mtplx.models import qwen4_exp

    qwen4_exp.reset_v3_route_counters()
    args = qwen4_exp.TextArgs(hidden_size=64, intermediate_size=128)
    mlp = qwen4_exp.DenseMLP(args)
    mlp.gate_proj = _quantized_fp16_linear(64, 128, bits=4, group_size=64)
    mlp.up_proj = _quantized_fp16_linear(64, 128, bits=4, group_size=64)
    mlp.down_proj = _quantized_fp16_linear(128, 64, bits=4, group_size=64)

    dispatched_rows: list[int] = []

    def _stub_dense(x, gate_proj, up_proj, down_proj, *, residual=None, mode="gemv"):
        dispatched_rows.append(int(x.shape[0]) * int(x.shape[1]))
        assert mode == "gemv"
        return mx.zeros_like(x)

    monkeypatch.setattr(qwen4_exp, "_is_gpu_metal_context", lambda: True)
    monkeypatch.setattr(v3_dense_mlp, "dense_mlp_forward", _stub_dense)

    _ = mlp(mx.zeros((1, 1, 64), dtype=mx.float16))  # M=1 -> stock
    _ = mlp(mx.zeros((1, 4, 64), dtype=mx.float16))  # M=4 -> v3_dense_mlp
    _ = mlp(mx.zeros((4, 2, 64), dtype=mx.float16))  # B=4, S=2 -> M=8 -> v3_dense_mlp
    _ = mlp(mx.zeros((1, 16, 64), dtype=mx.float16))  # M=16 -> stock

    assert dispatched_rows == [4, 8]
    counters = qwen4_exp.v3_route_counters()
    assert counters["dense_mlp_stock_m1"] == 1
    assert counters["dense_mlp_v3_verify"] == 2
    assert counters["dense_mlp_stock_wide"] == 1

    monkeypatch.setenv("MTPLX_V3_DENSE_MLP", "0")
    _ = mlp(mx.zeros((1, 4, 64), dtype=mx.float16))
    assert dispatched_rows == [4, 8]


def test_seam3_qwen4_sparse_moe_routes_unfused_switch_glu_to_v3_affine_panel(monkeypatch):
    from mtplx.attention_context import attention_phase
    from mtplx.kernels import v3_affine_panel
    from mtplx.models import qwen4_exp

    qwen4_exp.reset_v3_route_counters()
    args = qwen4_exp.TextArgs(
        hidden_size=64,
        num_experts=16,
        num_experts_per_tok=10,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        norm_topk_prob=True,
    )
    moe = qwen4_exp.SparseMoeBlock(args)
    for name in ("gate_proj", "up_proj", "down_proj"):
        proj = getattr(moe.switch_mlp, name)
        proj.weight = proj.weight.astype(mx.float16)
        setattr(moe.switch_mlp, name, proj.to_quantized(group_size=64, bits=4))

    panel_calls: list[tuple[int, int]] = []

    def _stub_panel(flat_x, *, topk_expert_ids, **_kw):
        panel_calls.append((int(flat_x.shape[0]), int(topk_expert_ids.shape[1])))
        return mx.zeros_like(flat_x)

    monkeypatch.setattr(qwen4_exp, "_is_gpu_metal_context", lambda: True)
    monkeypatch.setattr(v3_affine_panel, "moe_affine_swiglu_block", _stub_panel)

    # Decode B=1, S=1 and batched B=4, S=2 must route through v3_affine_panel (top_k=10).
    _ = moe(mx.zeros((1, 1, 64), dtype=mx.float16))
    _ = moe(mx.zeros((4, 2, 64), dtype=mx.float16))
    assert panel_calls == [(1, 10), (8, 10)]
    assert qwen4_exp.v3_route_counters()["moe_v3_affine_panel"] == 2

    # Prefill stays off v3_affine_panel.
    with attention_phase("prefill"):
        _ = moe(mx.zeros((1, 4, 64), dtype=mx.float16))
    assert len(panel_calls) == 2

    # Kill-switch disables cleanly.
    monkeypatch.setenv("MTPLX_V3_MOE_PANEL", "0")
    _ = moe(mx.zeros((1, 1, 64), dtype=mx.float16))
    assert len(panel_calls) == 2


# ---------------------------------------------------------------------------
# SEAM 4: Inkling-2-Mini (env alias alignment + C++ grammar mask binding)
# ---------------------------------------------------------------------------


def test_seam4_inkling_overnight_qualify_env_aliases_activate_kernels(monkeypatch):
    from mtplx.models.inkling import generation as inkling_gen
    from mtplx.models.inkling.fast import attend_nax
    from mtplx.models.inkling.fast import round_program as inkling_rp

    for key in (
        "MTPLX_INKLING_EXP_BFLOAT_MMA",
        "MTPLX_INKLING_BFLOAT_MMA",
        "MTPLX_INKLING_EXP_CACHED_RESIDUAL_MIX",
        "MTPLX_INKLING_CACHED_RESIDUAL_MIX",
    ):
        monkeypatch.delenv(key, raising=False)

    # Exact env vars exported by scripts/v3_overnight_qualify.py MUST activate both kernels.
    monkeypatch.setenv("MTPLX_INKLING_BFLOAT_MMA", "1")
    monkeypatch.setenv("MTPLX_INKLING_CACHED_RESIDUAL_MIX", "1")
    assert attend_nax.exp_bfloat_mma_enabled() is True
    assert inkling_rp.cached_residual_mix_enabled() is True
    state = inkling_gen.v3_toggle_state()
    assert state["bfloat_mma"] is True
    assert state["cached_residual_mix"] is True

    # Explicit v3_toggles(...) sets primary MTPLX_INKLING_EXP_* and overrides aliases.
    with inkling_gen.v3_toggles(bfloat_mma=False, cached_residual_mix=False):
        assert attend_nax.exp_bfloat_mma_enabled() is False
        assert inkling_rp.cached_residual_mix_enabled() is False
    # Restored on exit.
    assert attend_nax.exp_bfloat_mma_enabled() is True
    assert inkling_rp.cached_residual_mix_enabled() is True


def test_seam4_inkling_v3_spec_verifier_grammar_masks_pass_python_list_to_builder():
    pytest.importorskip("llguidance.mlx")
    from mtplx.models.inkling import generation as inkling_gen
    from mtplx.models.inkling.fast import routes as inkling_routes
    from mtplx.sampling import SamplerConfig

    received_masks: list[Any] = []

    class _StrictNanobindBuilder:
        def set_grammar_row_masks(self, rows):
            # Mirror C++ nb::list requirement: reject mx.array / np.ndarray!
            if not isinstance(rows, list):
                raise TypeError(f"expected list, got {type(rows).__name__}")
            for row in rows:
                if not isinstance(row, list) or not all(isinstance(w, int) for w in row):
                    raise TypeError("expected list[list[int]]")
            received_masks.append(rows)

    class _StubLlgConstraint:
        def __init__(self, vocab: int = 32):
            self._vocab = vocab
            self._matcher = SimpleNamespace(
                is_stopped=lambda: False,
                unsafe_compute_mask_ptr_with_draft_token=self._fill,
            )

        def _bind(self, v):
            pass

        def _check_matcher_error(self):
            pass

        def _fill(self, ptr, stride, drafts):
            import ctypes

            n_rows = len(drafts) + 1
            words = (self._vocab + 31) // 32
            buf = (ctypes.c_int32 * (n_rows * words)).from_address(ptr)
            for i in range(n_rows * words):
                buf[i] = -1  # all bits set

    rt = SimpleNamespace(v3_round_builder=_StrictNanobindBuilder())
    logits = mx.zeros((3, 32), dtype=mx.float32)
    with inkling_routes.capture_counts() as captured:
        res = inkling_gen._verify_round_with_v3_spec_verifier(
            rt=rt,
            rows=logits,
            anchor=1,
            guesses=[2, 3],
            position=10,
            seed=42,
            sampler=SamplerConfig(temperature=0.0),
            constraint=_StubLlgConstraint(vocab=32),
            counts=Counter(),
            seen_tokens=[1, 2, 3],
            stop=set(),
            max_tokens_total=32,
            emitted_so_far=4,
            copied_round=False,
            commit_epoch=1,
        )
    assert res is not None
    assert len(received_masks) == 1
    assert captured.get("decision.v3_grammar_builder_synced", 0) == 1
    for key in captured:
        assert not key.startswith("decision.v3_grammar_builder_sync_err"), f"Unexpected sync error: {key}"


# ---------------------------------------------------------------------------
# SEAM 5: Post-image turns (Law 1)
# ---------------------------------------------------------------------------


def test_seam5_round_lane_propagates_rotary_position_offset_into_mtp_update_cache():
    from mtplx.graphbank import VERIFY_SPEC_KIND_FULL_ATTN
    from mtplx.round_program import RoundLane

    recorded_pos_offsets: list[tuple[str, Any]] = []

    class _FakeText:
        def mtp_update_cache(self, h, toks, *, mtp_cache, position_offset=None, **_kw):
            recorded_pos_offsets.append(("update", position_offset))
            L = int(h.shape[1])
            k_app = mx.zeros((1, 2, L, 4), dtype=mx.float16)
            v_app = mx.zeros((1, 2, L, 4), dtype=mx.float16)
            mtp_cache[0].update_and_fetch(k_app, v_app)

    class _FakeBank:
        def _unpack_outputs(self, verify, _read_plan):
            logits, hidden, final = verify
            return logits, hidden, [], final

        def _rebuild_captures(self, _c):
            return {}

    lane = object.__new__(RoundLane)
    lane.text = _FakeText()
    lane.head = None
    lane.attention = None
    lane.bank = _FakeBank()
    lane.geometry = (1, 1, 2, 4)
    lane.draft_variant = "post_norm"
    lane.order = "hidden_then_embed"
    lane.sampled = False
    lane.plan = None
    lane.read_plan = None
    lane.table = None
    lane.project = None
    lane.compact = False

    def _fake_verify_fn(toks, *leaves):
        w = int(toks.shape[1])
        logits = mx.zeros((1, w, 8), dtype=mx.float32)
        hidden = mx.zeros((1, w, 8), dtype=mx.float32)
        k_leaf, v_leaf, off_leaf = leaves[-3], leaves[-2], leaves[-1]
        return (logits, hidden, [k_leaf, v_leaf, off_leaf + w])

    spec = [(0, VERIFY_SPEC_KIND_FULL_ATTN, 3)]
    fn_lc = lane._function(
        ("k",),
        spec,
        _fake_verify_fn,
        extent=8,
        paged=[False],
        depth=2,
        has_rotary_input=True,
        has_rope_delta=False,
        is_lookup_copy=True,
    )
    h = mx.zeros((1, 1, 8), dtype=mx.float32)
    anchor = mx.array([[1]], dtype=mx.int32)
    k = mx.zeros((1, 2, 8, 4), dtype=mx.float16)
    v = mx.zeros((1, 2, 8, 4), dtype=mx.float16)
    offset = mx.array(2, dtype=mx.int32)
    rotary_base = mx.array(102, dtype=mx.int32)  # offset=2 + image rope_delta=100!
    tentative = mx.array([[2, 3]], dtype=mx.int32)
    leaves = [
        mx.zeros((1, 2, 8, 4), dtype=mx.float16),
        mx.zeros((1, 2, 8, 4), dtype=mx.float16),
        mx.array(2, dtype=mx.int32),
    ]
    _ = fn_lc(h, anchor, k, v, offset, rotary_base, tentative, *leaves)
    assert recorded_pos_offsets
    for _tag, pos in recorded_pos_offsets:
        assert pos is not None
        assert int(pos.item()) == 102


def test_seam5_generate_ar_arms_vision_rope_scope_during_decode_and_final_state():
    from mtplx import generation
    from mtplx.dense_mrope import DenseMRopeState
    from mtplx.sampling import SamplerConfig

    table = np.broadcast_to(np.arange(4, dtype=np.int32)[None, :], (3, 4)).copy()
    dm_state = DenseMRopeState(table=table, delta=123)
    vision_splice = SimpleNamespace(
        dense_mrope=dm_state,
        image_pad_token_id=999,
        embed_spans=(),
        remaining=lambda: 0,
    )

    rt = _TinyScriptedRuntime(vocab=16, hidden=16)
    out = generation.generate_ar(
        rt,
        [1, 2, 3, 4],
        max_tokens=3,
        sampler=SamplerConfig(temperature=0.0),
        capture_final_state=True,
        vision_splice=vision_splice,
    )
    assert len(out.tokens) == 3
    # Prefill chunks + 2 decode steps + 1 final-state tail forward >= 4 forward_ar calls.
    assert len(rt.forward_ar_calls) >= 4
    for idx, call in enumerate(rt.forward_ar_calls):
        assert call["dense_mrope"] is dm_state, f"forward_ar call #{idx} lost dense M-RoPE scope!"
        assert int(call["dense_mrope"].delta) == 123


def test_seam5_v3_paged_attention_applies_rope_delta():
    from mtplx.models import qwen35_v3_wiring as wiring

    wiring.reset_v3_dense_route_counts()
    seen_offsets: list[int] = []

    class _FakeAttn:
        num_attention_heads = 2
        num_key_value_heads = 2
        head_dim = 32
        scale = 32 ** -0.5

        def q_proj(self, x):
            B, W, _ = x.shape
            return mx.zeros((B, W, 2 * self.num_attention_heads * self.head_dim), dtype=x.dtype)

        def k_proj(self, x):
            B, W, _ = x.shape
            return mx.zeros((B, W, self.num_key_value_heads * self.head_dim), dtype=x.dtype)

        def v_proj(self, x):
            B, W, _ = x.shape
            return mx.zeros((B, W, self.num_key_value_heads * self.head_dim), dtype=x.dtype)

        def rope(self, x, *, offset=0):
            seen_offsets.append(int(offset))
            return x

        def q_norm(self, x):
            return x

        def k_norm(self, x):
            return x

        def o_proj(self, x):
            return x

    state = wiring.V3PagedKvLayerState(
        num_q_heads=2, num_kv_heads=2, head_dim=32, max_tokens=64, page_size=16, dtype=mx.float16
    )
    k0 = mx.zeros((1, 2, 5, 32), dtype=mx.float16)
    v0 = mx.zeros((1, 2, 5, 32), dtype=mx.float16)
    state.append_committed(k0, v0)
    out, payload = wiring.v3_paged_attention_layer(
        _FakeAttn(),
        mx.zeros((1, 2, 64), dtype=mx.float16),
        state,
        rope_delta=77,
    )
    mx.eval(out)
    assert out.shape == (1, 2, 64)
    assert seen_offsets == [5 + 77, 5 + 77]
    assert payload["base_offset"] == 5
    assert wiring.v3_dense_route_counts()["vision.mrope_delta_applied"] == 1


# ---------------------------------------------------------------------------
# SEAM 6: Multi-stream / batched B=2..16 & zero global os.environ mutation
# ---------------------------------------------------------------------------


def test_seam6_context_local_prefill_tokens_never_mutates_os_environ(monkeypatch):
    from mtplx import generation
    from mtplx.models.inkling.fast import prompt_flash
    from mtplx.sampling import SamplerConfig

    monkeypatch.setenv("MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS", "99999")

    # 1. Source check: generation.py must never assign os.environ["MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS"]
    #    outside _yield_prefill_chunk_to_higher_priority's save/restore.
    gen_src = inspect.getsource(generation)
    offending = [
        line.strip()
        for line in gen_src.splitlines()
        if 'os.environ["MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS"] =' in line
        and "saved_ctx_tokens" not in line
    ]
    assert offending == [], f"Unexpected global env mutation in generation.py: {offending}"

    # 2. Runtime check: context-local value flows to both generation and Inkling prompt_flash
    #    while os.environ remains untouched!
    with generation._prefill_context_tokens_scope(1234):
        assert generation.current_prefill_context_tokens(0) == 1234
        assert prompt_flash._prompt_tokens() == 1234
        assert os.environ["MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS"] == "99999"
    assert os.environ["MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS"] == "99999"

    # 3. End-to-end generate_ar and generate_mtpk never touch os.environ.
    rt = _TinyScriptedRuntime(vocab=16, hidden=16)
    _ = generation.generate_ar(
        rt, [1, 2, 3, 4, 5], max_tokens=2, sampler=SamplerConfig(temperature=0.0)
    )
    assert os.environ["MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS"] == "99999"
    assert rt.forward_ar_calls[0]["prefill_ctx_tokens"] == 5

    rt2 = _TinyScriptedRuntime(vocab=16, hidden=16)
    _ = generation.generate_mtpk(
        rt2,
        [1, 2, 3, 4, 5, 6],
        max_tokens=2,
        sampler=SamplerConfig(temperature=0.0),
        speculative_depth=1,
    )
    assert os.environ["MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS"] == "99999"
    assert rt2.forward_ar_calls[0]["prefill_ctx_tokens"] == 6


def test_seam6_v3_paged_kv_and_attention_support_batched_slots_b4(monkeypatch):
    from mtplx.kernels import v3_gqa_paged_attend as v3_attn
    from mtplx.models import qwen35_v3_wiring as wiring

    wiring.reset_v3_dense_route_counts()

    class _FakeAttn:
        num_attention_heads = 2
        num_key_value_heads = 2
        head_dim = 64
        scale = 64 ** -0.5

        def q_proj(self, x):
            B, W, _ = x.shape
            return mx.ones((B, W, 2 * self.num_attention_heads * self.head_dim), dtype=x.dtype) * 0.1

        def k_proj(self, x):
            B, W, _ = x.shape
            return mx.ones((B, W, self.num_key_value_heads * self.head_dim), dtype=x.dtype) * 0.1

        def v_proj(self, x):
            B, W, _ = x.shape
            return mx.ones((B, W, self.num_key_value_heads * self.head_dim), dtype=x.dtype) * 0.1

        def rope(self, x, *, offset=0):
            return x

        def q_norm(self, x):
            return x

        def k_norm(self, x):
            return x

        def o_proj(self, x):
            return x

    state = wiring.V3PagedKvLayerState(
        num_q_heads=2,
        num_kv_heads=2,
        head_dim=64,
        max_tokens=64,
        page_size=16,
        dtype=mx.float16,
        max_slots=4,
    )
    for slot_id, prefix_len in enumerate((3, 5, 7, 9)):
        state.append_committed(
            mx.zeros((1, 2, prefix_len, 64), dtype=mx.float16),
            mx.zeros((1, 2, prefix_len, 64), dtype=mx.float16),
            slot_id=slot_id,
        )
    assert [state.offset_for(s) for s in range(4)] == [3, 5, 7, 9]

    out, payload = wiring.v3_paged_attention_layer(
        _FakeAttn(),
        mx.zeros((4, 2, 128), dtype=mx.float16),
        state,
        slot_ids=[0, 1, 2, 3],
        commit_immediately=True,
    )
    mx.eval(out)
    assert out.shape == (4, 2, 128)
    assert payload["slot_ids"] == [0, 1, 2, 3]
    assert [state.offset_for(s) for s in range(4)] == [5, 7, 9, 11]
    assert wiring.v3_dense_route_counts()["attn.v3_paged_declined.cpu"] == 1

    # Also prove GPU Metal batched path increments attn.v3_paged_batched.
    monkeypatch.setattr(wiring, "_is_gpu_metal", lambda: True)
    monkeypatch.setattr(
        v3_attn,
        "paged_gqa_attention",
        lambda q, k_p, v_p, pt, cl, **_kw: mx.zeros_like(q),
    )
    out_gpu, _ = wiring.v3_paged_attention_layer(
        _FakeAttn(),
        mx.zeros((4, 2, 128), dtype=mx.float16),
        state,
        slot_ids=[0, 1, 2, 3],
        commit_immediately=False,
    )
    mx.eval(out_gpu)
    assert out_gpu.shape == (4, 2, 128)
    assert wiring.v3_dense_route_counts()["attn.v3_paged_batched"] == 1

    # Rolling back slot 2 must not disturb slots 0, 1, or 3.
    state.trim_to(6, slot_id=2)
    assert [state.offset_for(s) for s in range(4)] == [5, 7, 6, 11]


# ---------------------------------------------------------------------------
# SEAM 7: S-Mode zero-leak isolation (P1-15)
# ---------------------------------------------------------------------------


def test_seam7_lossless_hotloop_zero_smode_import_and_zero_allocation():
    script = """
import sys
import mlx.core as mx
import mlx.nn as nn
from types import SimpleNamespace
mx.set_default_device(mx.cpu)

from mtplx import generation, round_program
from mtplx.backends import fences
from mtplx.engine.contracts import ComputeMode
from mtplx.models import qwen35_v3_wiring, qwen4_exp
from mtplx.models.inkling import generation as inkling_gen
from mtplx.sampling import SamplerConfig

# Run v3_plan
cfg = {
    "model_type": "qwen4",
    "quantization_config": {"bits": 4, "group_size": 64},
    "text_config": {
        "model_type": "qwen4_text",
        "hidden_size": 5120,
        "num_hidden_layers": 4,
        "intermediate_size": 15360,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "mhc_num_streams": 4,
        "mhc_low_rank": 640,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    },
}
plan = fences.v3_plan(cfg)
assert plan is not None and plan.serves("v3_dense_mlp")

# Build tiny dense model and run lossless generate_ar + generate_mtpk
class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        for name, (d0, d1) in (("gate_proj", (64, 128)), ("up_proj", (64, 128)), ("down_proj", (128, 64))):
            lin = nn.Linear(d0, d1, bias=False)
            lin.weight = lin.weight.astype(mx.float16)
            setattr(self, name, lin.to_quantized(group_size=64, bits=4))
    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

model = SimpleNamespace(
    args=SimpleNamespace(model_type="qwen3_5_text"),
    model=SimpleNamespace(layers=[SimpleNamespace(is_linear=False, mlp=_MLP())]),
)

class _RT:
    mtp_enabled = True
    backend_id = "qwen3_5"
    config = SimpleNamespace(model_type="qwen3_5", vocab_size=16, hidden_size=64)
    raw_config = {"model_type": "qwen3_5", "vocab_size": 16, "hidden_size": 64}
    contract = SimpleNamespace(concat_order="hidden_then_embed", mtp_hidden_variant="post_norm")
    tokenizer = SimpleNamespace(eos_token_id=None, eos_token_ids=set(), decode=lambda ids, **k: "")
    a3b_compiled_target_prefix_factory = None
    a3b_whole_moe_installed = False
    qwen4_relaxed_draft_ties = False
    mtp_adapter_path = None
    def __init__(self):
        self.model = model
    def make_cache(self):
        return [SimpleNamespace(offset=0, is_trimmable=lambda: True, trim=lambda n: n)]
    def make_mtp_cache(self):
        return None
    def forward_ar(self, ids, *, cache=None, return_hidden=False, **k):
        n = int(ids.shape[1])
        cache[0].offset += n
        logits = mx.zeros((1, n, 16), dtype=mx.float32)
        return (logits, mx.zeros((1, n, 64), dtype=mx.float32)) if return_hidden else logits
    def forward_ar_capture(self, ids, *, cache=None, return_hidden=True, **k):
        l, h = self.forward_ar(ids, cache=cache, return_hidden=True)
        return l, h, None
    def draft_mtp(self, h, ids, **k):
        return mx.zeros((1, 1, 16), dtype=mx.float32), h

rt = _RT()
out_ar = generation.generate_ar(rt, [1, 2, 3], max_tokens=2, sampler=SamplerConfig(temperature=0.0))
out_mtp = generation.generate_mtpk(
    rt, [1, 2, 3], max_tokens=2, sampler=SamplerConfig(temperature=0.0), speculative_depth=1
)

smode_mods = [m for m in sys.modules if m == "mtplx.smode" or m.startswith("mtplx.smode.")]
assert smode_mods == [], f"S-Mode leaked into LOSSLESS path: {smode_mods}"
assert out_ar.stats.v3_smode["smode_pipelines_built"] == 0
assert out_ar.stats.v3_smode["smode_bytes_allocated"] == 0
assert out_mtp.stats.v3_runtime_receipt["smode_pipelines_built"] == 0
assert out_mtp.stats.v3_runtime_receipt["smode_bytes_allocated"] == 0
print("OK_ZERO_SMODE_LEAK")
"""
    env = dict(os.environ)
    env["MTPLX_COMPILED_VERIFY"] = "off"
    env.pop("MTPLX_COMPUTE_MODE", None)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "OK_ZERO_SMODE_LEAK" in proc.stdout
