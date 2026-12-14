"""Wave 3A-1: End-to-End 35B/Qwen Generation Loop Wiring & Live Real-Model 35B GPU Parity.

Verifies every MTPLX v3 Wave 3A-1 deliverable:
1. Law 2 default-ON 4-gram prompt & self-copy lookup chain (greedy & sampled,
   pre-draw selection, ADAPTIVE_DEPTH_DEFAULT == False fixed depth 3).
2. Coarse-to-fine exact draft vocabulary readout (memory-budget priced, exact top-1 /
   shortlist parity + counted full-head fallback).
3. Cell-fenced pure-Metal affine panel MoE (Class-A 4-launch for M=1..4 on 35B top_k=8;
   auto-routing M>=8, B>1, and top_k!=8 / Qwen4 geometries via forward_v3_panel).
4. Round program blocker elimination + native C++ v0.7.0 V3RoundBuilder (zero-Python
   grammar bitmask, explicit tree path_row_indices 2-CB commit, rope_delta images,
   dynamic depth/tail clamping, live native_round_pct & top_decline_reason receipts).
5. Opt-in S-Mode zero-overhead Lossless isolation (ZERO mtplx.smode import,
   smode_pipelines_built == 0, smode_bytes_allocated == 0) and opt-in S-Mode
   Standard & Extreme activation (tiered rotated KV, prefill-only W4A8 keyed by
   request prompt width, Dv GDN state compression, Extreme relaxed acceptance + KL).
6. Live real-model Qwen3.6-35B-A3B Metal GPU parity, route counters, lookup hit rate,
   and clearly labeled PROVISIONAL tok/s (strictly sequential loading per Law 5).
"""

from __future__ import annotations

import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mtplx import draft_lookup_chain as dlc
from mtplx import round_program as rp
from mtplx.attention_context import attention_phase
from mtplx.engine import contracts, runtime as engine_runtime
from mtplx.generation import (
    GenerationStats,
    _V3PanelFencedBinding,
    _V3PanelOnlyBinding,
    _ensure_v3_moe_panel_fence,
    _maybe_install_coarse_to_fine_draft_head,
    _resolve_v3_compute_mode,
    generate_ar,
    generate_mtpk,
)
from mtplx.mtp_patch import MTPContract
from mtplx.runtime import MTPLXRuntime, load as load_runtime
from mtplx.sampling import SamplerConfig

_LIVE_E2E_GPU_ENABLED = os.environ.get("MTPLX_RUN_LIVE_E2E_GPU") == "1"


def _resolve_model_35b_path() -> Path:
    override = os.environ.get("MTPLX_TEST_35B_MODEL_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    return (
        Path.home()
        / ".mtplx"
        / "models"
        / "Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed"
    )


MODEL_35B_PATH = _resolve_model_35b_path()


# ---------------------------------------------------------------------------
# Shared Synthetic Test Fixtures
# ---------------------------------------------------------------------------


class _SyntheticTokenizer:
    def decode(self, tokens, **_kwargs):
        return " ".join(f"t{int(t)}" for t in tokens)


class _ScriptedPatternModel:
    """Deterministic model emitting a repeating multi-segment rewrite pattern."""

    def __init__(self, vocab: int, next_map, *, draft_head: nn.Module | None = None, hidden_size: int = 128):
        self.vocab = vocab
        self.next_map = next_map
        self.hidden_size = hidden_size
        self.mtp = SimpleNamespace(_mtplx_lora_targets=[])
        if draft_head is not None:
            self._mtplx_draft_lm_head = draft_head

    def make_cache(self):
        return []

    def make_mtp_cache(self):
        return []

    def mtp_update_cache(self, hidden_states, next_token_ids, **_kwargs):
        return hidden_states

    def _logits_for(self, last_tokens: list[int]) -> mx.array:
        rows = []
        for token in last_tokens:
            row = [0.0] * self.vocab
            nxt = int(self.next_map(int(token))) % self.vocab
            row[nxt] = 12.0
            row[(nxt + 1) % self.vocab] = 1.0
            rows.append(row)
        return mx.array([rows], dtype=mx.float32)

    def __call__(
        self,
        input_ids,
        *,
        cache=None,
        return_hidden: bool = False,
        hidden_variant: str | None = None,
        emit_logits: bool = True,
        logits_keep: int | None = None,
    ):
        tokens = input_ids.reshape(-1).tolist()
        keep = len(tokens) if logits_keep is None else min(len(tokens), max(1, int(logits_keep)))
        logits = self._logits_for(tokens[-keep:]) if emit_logits else None
        hidden = mx.zeros((1, len(tokens), self.hidden_size), dtype=mx.float32)
        if not emit_logits:
            return (None, hidden) if return_hidden else None
        return (logits, hidden) if return_hidden else logits

    def mtp_forward(
        self,
        hidden_states,
        next_token_ids,
        *,
        mtp_cache=None,
        concat_order=None,
        return_hidden: bool = False,
        mtp_hidden_variant: str | None = None,
        position_offset=None,
    ):
        tokens = next_token_ids.reshape(-1).tolist()
        head = getattr(self, "_mtplx_draft_lm_head", None)
        if head is not None:
            # Build hidden features that align with head weights while keeping deterministic shape.
            bsz, seq_len = 1, len(tokens)
            h = mx.zeros((bsz, seq_len, self.hidden_size), dtype=mx.float16)
            for i, tok in enumerate(tokens):
                col = int(tok) % self.hidden_size
                h = h.at[0, i, col].add(mx.array(1.0, dtype=mx.float16))
            logits = head(h)
            hidden = h.astype(mx.float32)
        else:
            logits = self._logits_for(tokens)
            hidden = mx.zeros((1, len(tokens), self.hidden_size), dtype=mx.float32)
        return (logits, hidden) if return_hidden else logits


def _make_scripted_runtime(model) -> MTPLXRuntime:
    return MTPLXRuntime(
        model=model,
        tokenizer=_SyntheticTokenizer(),
        model_path=Path("synthetic-w3a"),
        contract=MTPContract(),
        mtp_enabled=True,
    )


def _clean_v3_env(monkeypatch) -> None:
    for key in (
        "MTPLX_LOOKUP_CHAIN",
        "MTPLX_CONTEXT_COPY",
        "MTPLX_CONTEXT_COPY_BATCHED",
        "MTPLX_COARSE_TO_FINE_DRAFT",
        "MTPLX_V3_MOE_PANEL",
        "MTPLX_COMPUTE_MODE",
        "MTPLX_V3_VERIFIER",
        "MTPLX_ROUND_PROGRAM",
        "MTPLX_SMODE_KV_CROSSOVER",
        "MTPLX_SMODE_PREFILL_W4A8_MIN_PROMPT_LEN",
        "MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX",
        "MTPLX_SMODE_FORCE_GDN_ROUNDTRIP",
        "MTPLX_SMODE_KV_TAIL_TOKENS",
        "MTPLX_SMODE_TIERED_KV_MIN_CONTEXT",
        "MTPLX_DROP_EVENTS",
    ):
        monkeypatch.delenv(key, raising=False)


# ---------------------------------------------------------------------------
# 1. Zero-Overhead Lossless S-Mode Isolation (Subprocess Import Check)
# ---------------------------------------------------------------------------


def test_lossless_zero_smode_import_and_zero_overhead_subprocess():
    """In default LOSSLESS mode, mtplx.smode is NEVER imported and allocates 0 bytes / 0 pipelines."""
    code = r"""
import json, sys
from pathlib import Path
from types import SimpleNamespace
import mlx.core as mx
from mtplx.generation import generate_ar, generate_mtpk
from mtplx.mtp_patch import MTPContract
from mtplx.runtime import MTPLXRuntime
from mtplx.sampling import SamplerConfig

class Tok:
    def decode(self, tokens, **_k): return ""

class M:
    def __init__(self):
        self.mtp = SimpleNamespace(_mtplx_lora_targets=[])
    def make_cache(self): return []
    def make_mtp_cache(self): return []
    def mtp_update_cache(self, h, t, **_k): return h
    def _l(self, toks):
        rows = []
        for t in toks:
            r = [0.0]*32; r[(int(t)+1)%32] = 10.0; rows.append(r)
        return mx.array([rows], dtype=mx.float32)
    def __call__(self, ids, *, cache=None, return_hidden=False, hidden_variant=None, emit_logits=True, logits_keep=None):
        toks = ids.reshape(-1).tolist()
        k = len(toks) if logits_keep is None else min(len(toks), logits_keep)
        l = self._l(toks[-k:]) if emit_logits else None
        h = mx.zeros((1, len(toks), 4), dtype=mx.float32)
        if not emit_logits: return (None, h) if return_hidden else None
        return (l, h) if return_hidden else l
    def mtp_forward(self, h, t, **_k):
        toks = t.reshape(-1).tolist()
        return self._l(toks), mx.zeros((1, len(toks), 4), dtype=mx.float32)

rt = MTPLXRuntime(
    model=M(), tokenizer=Tok(), model_path=Path("syn"),
    contract=MTPContract(),
    mtp_enabled=True,
)
prompt = list(range(20))
out_ar = generate_ar(rt, prompt, max_tokens=16, sampler=SamplerConfig(temperature=0.0), stop_token_ids=set())
out_mtp = generate_mtpk(rt, prompt, max_tokens=16, sampler=SamplerConfig(temperature=0.0), speculative_depth=3, stop_token_ids=set(), verify_strategy="capture_commit")

smode_loaded = [m for m in sys.modules if m == "mtplx.smode" or m.startswith("mtplx.smode.")]
print(json.dumps({
    "smode_loaded": smode_loaded,
    "ar_mode": out_ar.stats.compute_mode,
    "ar_smode": out_ar.stats.v3_smode,
    "mtp_mode": out_mtp.stats.compute_mode,
    "mtp_smode": out_mtp.stats.v3_smode,
    "mtp_receipt": out_mtp.stats.v3_runtime_receipt,
    "parity": list(out_ar.tokens) == list(out_mtp.tokens),
}))
"""
    env = dict(os.environ)
    env.pop("MTPLX_COMPUTE_MODE", None)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["smode_loaded"] == [], f"mtplx.smode leaked in LOSSLESS: {data['smode_loaded']}"
    assert data["ar_mode"] == "lossless"
    assert data["mtp_mode"] == "lossless"
    assert data["ar_smode"]["active"] is False
    assert data["ar_smode"]["smode_pipelines_built"] == 0
    assert data["ar_smode"]["smode_bytes_allocated"] == 0
    assert data["mtp_smode"]["active"] is False
    assert data["mtp_smode"]["smode_pipelines_built"] == 0
    assert data["mtp_smode"]["smode_bytes_allocated"] == 0
    assert data["mtp_receipt"]["smode_pipelines_built"] == 0
    assert data["mtp_receipt"]["smode_bytes_allocated"] == 0
    assert data["parity"] is True


# ---------------------------------------------------------------------------
# 2. Law 2 Default-ON 4-Gram Lookup Chain (Greedy & Sampled Pre-Draw Selection)
# ---------------------------------------------------------------------------


def test_4gram_lookup_chain_default_on_greedy_and_sampled_b5_exact_parity(monkeypatch):
    """4-gram lookup chain ships ON by default, activates on 4-5 gram & self-copy hits, and preserves exactness."""
    _clean_v3_env(monkeypatch)
    assert dlc.ADAPTIVE_DEPTH_DEFAULT is False

    # Build a prompt with 4-gram/5-gram rewrite chunks (length 24) where 6-gram prompt ccopy
    # misses at the edit boundary (only 4 tokens match before each edit) AND generated output
    # repeats tokens (self-copy).
    def next_tok(t: int) -> int:
        # Cycle 0..11 cleanly
        return (t + 1) % 12

    # Prompt contains 5-token pieces separated by markers so 6-gram misses
    # while 4-gram lookup hits immediately, AND generated output repeats (self-copy).
    # Use a realistic imperfect MTP drafter (predicts t+2 instead of t+1) so lookup
    # chain acceptance clearly boosts tokens/round over pure MTP.
    prompt = [0, 1, 2, 3, 4, 60, 5, 6, 7, 8, 9, 61, 10, 11, 0, 1, 2, 62, 3, 4, 5, 6, 7, 11]

    class _ImperfectDraftModel(_ScriptedPatternModel):
        def mtp_forward(self, hidden_states, next_token_ids, *, return_hidden=False, **_kwargs):
            toks = next_token_ids.reshape(-1).tolist()
            rows = []
            for tok in toks:
                row = [0.0] * self.vocab
                row[(int(tok) + 2) % 12] = 12.0
                rows.append(row)
            logits = mx.array([rows], dtype=mx.float32)
            hidden = mx.zeros((1, len(toks), self.hidden_size), dtype=mx.float32)
            return (logits, hidden) if return_hidden else logits

    model = _ImperfectDraftModel(64, next_tok)
    rt = _make_scripted_runtime(model)

    ar = generate_ar(rt, prompt, max_tokens=64, sampler=SamplerConfig(temperature=0.0), stop_token_ids=set())
    on = generate_mtpk(
        rt,
        prompt,
        max_tokens=64,
        sampler=SamplerConfig(temperature=0.0),
        speculative_depth=3,
        stop_token_ids=set(),
        verify_strategy="capture_commit",
    )
    monkeypatch.setenv("MTPLX_LOOKUP_CHAIN", "0")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    off = generate_mtpk(
        rt,
        prompt,
        max_tokens=64,
        sampler=SamplerConfig(temperature=0.0),
        speculative_depth=3,
        stop_token_ids=set(),
        verify_strategy="capture_commit",
    )

    assert list(on.tokens) == list(ar.tokens)
    assert list(on.tokens) == list(off.tokens)
    lc = on.stats.v3_lookup_chain
    assert lc["enabled"] is True
    assert lc["adaptive_depth_default"] is False
    assert lc["fixed_depth_baseline"] == 3
    assert lc["hits"] > 0
    assert lc["rounds"] > 0
    assert lc["zero_gpu_draft_dispatches"] == lc["rounds"]
    assert lc["b5_pre_draw_selections"] >= lc["rounds"]
    # Lookup chain accepts longer chains (up to 7+1 tokens/rd) than fixed-depth-3 MTP (4 tokens/rd).
    on_tok_per_rd = len(on.tokens) / max(1, on.stats.total_rounds)
    off_tok_per_rd = len(off.tokens) / max(1, off.stats.total_rounds)
    assert on_tok_per_rd > off_tok_per_rd, f"Expected higher tok/rd: {on_tok_per_rd:.2f} vs {off_tok_per_rd:.2f}"

    # Sampled turn (peaked logits => deterministic check + B5 pre-draw + Class B verifier).
    _clean_v3_env(monkeypatch)
    on_s = generate_mtpk(
        rt,
        prompt,
        max_tokens=48,
        sampler=SamplerConfig(temperature=0.6, top_p=0.95, top_k=8),
        speculative_depth=3,
        seed=42,
        stop_token_ids=set(),
        verify_strategy="capture_commit",
    )
    assert on_s.stats.v3_lookup_chain["enabled"] is True
    assert on_s.stats.v3_lookup_chain["rounds"] > 0
    assert on_s.stats.v3_lookup_chain["b5_pre_draw_selections"] > 0
    assert on_s.stats.v3_verifier["rounds"] > 0
    assert on_s.stats.v3_verifier["relaxed_enabled"] is False
    assert list(on_s.tokens) == list(ar.tokens[:48])


# ---------------------------------------------------------------------------
# 3. Coarse-to-Fine Exact Draft Vocabulary Readout
# ---------------------------------------------------------------------------


def test_coarse_to_fine_draft_head_budget_parity_and_fallback(monkeypatch):
    """CoarseToFineDraftLMHead installs via budget check, preserves top-1 parity, and counts calls/fallbacks."""
    _clean_v3_env(monkeypatch)
    monkeypatch.setenv("MTPLX_COARSE_TO_FINE_DRAFT", "1")
    monkeypatch.setenv("MTPLX_LOOKUP_CHAIN", "0")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")

    vocab, hidden = 1024, 128
    mx.random.seed(17)
    lin = nn.Linear(hidden, vocab, bias=False)
    qhead = nn.QuantizedLinear.from_linear(lin, bits=4, group_size=64)
    mx.eval(qhead.parameters())

    model = _ScriptedPatternModel(vocab, lambda t: (t + 3) % vocab, draft_head=qhead, hidden_size=hidden)
    rt = _make_scripted_runtime(model)

    c2f, install_receipt = _maybe_install_coarse_to_fine_draft_head(
        rt, sampler=SamplerConfig(temperature=0.0), draft_sampler=SamplerConfig(temperature=0.0)
    )
    assert c2f is not None
    assert install_receipt["installed"] is True
    assert install_receipt["coarse_vocab_bytes"] > 0
    assert rt.model._mtplx_draft_lm_head is c2f

    # Verify top-1 parity between CoarseToFineDraftLMHead and full_head on random queries.
    probe_x = mx.random.normal((4, 1, hidden), key=mx.random.key(99)).astype(mx.float16)
    res_c2f = c2f.screen_and_evaluate(probe_x)
    ref_top1 = mx.argmax(c2f.full_head(probe_x), axis=-1).astype(mx.int32)
    mx.eval(res_c2f.top1_ids, ref_top1)
    assert res_c2f.top1_ids.tolist() == ref_top1.tolist()

    # Run generate_mtpk and confirm receipt counters record live draft calls.
    out = generate_mtpk(
        rt,
        list(range(20)),
        max_tokens=16,
        sampler=SamplerConfig(temperature=0.0),
        speculative_depth=3,
        stop_token_ids=set(),
        verify_strategy="capture_commit",
    )
    c2f_stats = out.stats.v3_coarse_to_fine
    assert c2f_stats["installed"] is True
    assert c2f_stats["calls"] > 0
    assert c2f_stats["fast_path_hits"] + c2f_stats["full_fallbacks"] == c2f_stats["calls"]
    assert c2f_stats["coarse_vocab_bytes"] > 0


# ---------------------------------------------------------------------------
# 4. Cell-Fenced Pure-Metal Affine Panel MoE Routing
# ---------------------------------------------------------------------------


def _build_synthetic_moe_block(*, hidden: int = 256, inter: int = 128, shared_inter: int = 128, experts: int = 16, top_k: int = 8):
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU

    def _qlinear(in_d: int, out_d: int):
        lin = nn.Linear(in_d, out_d, bias=False)
        lin.weight = lin.weight.astype(mx.bfloat16)
        return nn.QuantizedLinear.from_linear(lin, bits=4, group_size=64)

    class _SharedMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = _qlinear(hidden, shared_inter)
            self.up_proj = _qlinear(hidden, shared_inter)
            self.down_proj = _qlinear(shared_inter, hidden)

        def __call__(self, x):
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    class _SyntheticSparseMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.top_k = top_k
            self.norm_topk_prob = True
            self.gate = _qlinear(hidden, experts)
            self.switch_mlp = SwitchGLU(hidden, inter, experts, bias=False)
            for proj_name in ("gate_proj", "up_proj", "down_proj"):
                proj = getattr(self.switch_mlp, proj_name)
                proj.weight = proj.weight.astype(mx.bfloat16)
                setattr(self.switch_mlp, proj_name, proj.to_quantized(group_size=64, bits=4))
            self.shared_expert = _SharedMLP()
            self.shared_expert_gate = _qlinear(hidden, 1)

        def __call__(self, x):
            gates = mx.softmax(self.gate(x), axis=-1, precise=True)
            k = self.top_k
            inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
            scores = mx.take_along_axis(gates, inds, axis=-1)
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)
            y = self.switch_mlp(x, inds)
            y = (y * scores[..., None]).sum(axis=-2).astype(y.dtype)
            shared_y = self.shared_expert(x)
            shared_y = mx.sigmoid(self.shared_expert_gate(x)) * shared_y
            return y + shared_y

    mx.random.seed(2026)
    blk = _SyntheticSparseMoE()
    mx.eval(blk.parameters())
    return blk


def test_cell_fenced_moe_panel_routing_m1_to_4_vs_m8_and_topk10():
    """Class-A 4-launch owns M=1..4 on top_k=8; M>=8, B>1, and top_k=10 route to pure-Metal v3_panel."""
    from mtplx.kernels.expert_block import geometry as eb_geometry, stock, v3_panel

    # 1. top_k=8 (35B geometry): test _V3PanelFencedBinding cell fence!
    blk8 = _build_synthetic_moe_block(top_k=8)
    g8 = eb_geometry.of_block(blk8)
    assert v3_panel.supports_geometry(g8)

    class _FakeClassABinding:
        def __init__(self, block, geometry):
            self.block = block
            self.geometry = geometry
            self.calls = 0

        def __call__(self, h, x, *, draft=False):
            del draft
            if int(x.shape[0]) == 1 and int(x.shape[1]) <= 4:
                self.calls += 1
                y = stock(self.block, x)
                return y if h is None else (h + y)
            return None

    inner = _FakeClassABinding(blk8, g8)
    stats = {
        "enabled": True,
        "fenced_layers": 1,
        "panel_only_layers": 0,
        "class_a_4launch_calls": 0,
        "v3_panel_calls": 0,
        "v3_panel_rows": 0,
        "stock_fallback_calls": 0,
        "v3_panel_errors": 0,
        "class_a_widths": set(),
        "v3_panel_widths": set(),
    }
    fenced = _V3PanelFencedBinding(inner, stats)

    # M=1..4, B=1 -> stays on Class-A 4-launch!
    with attention_phase("decode_verify"):
        x4 = mx.random.normal((1, 4, g8.hidden), key=mx.random.key(1)).astype(g8.dtype)
        h4 = mx.random.normal((1, 4, g8.hidden), key=mx.random.key(2)).astype(g8.dtype)
        y4 = fenced(h4, x4)
        mx.eval(y4)
        assert stats["class_a_4launch_calls"] == 1
        assert stats["v3_panel_calls"] == 0

        # M=8, B=1 -> automatically routes to pure-Metal forward_v3_panel!
        x8 = mx.random.normal((1, 8, g8.hidden), key=mx.random.key(3)).astype(g8.dtype)
        h8 = mx.random.normal((1, 8, g8.hidden), key=mx.random.key(4)).astype(g8.dtype)
        y8 = fenced(h8, x8)
        ref8 = h8 + stock(blk8, x8)
        mx.eval(y8, ref8)
        assert stats["v3_panel_calls"] == 1
        assert stats["v3_panel_rows"] == 8
        cos8 = float(
            (mx.sum(y8.astype(mx.float32) * ref8.astype(mx.float32))
             / mx.maximum(mx.sqrt(mx.sum(y8.astype(mx.float32) ** 2)) * mx.sqrt(mx.sum(ref8.astype(mx.float32) ** 2)), mx.array(1e-30))).item()
        )
        assert cos8 > 0.999, f"M=8 v3_panel parity cosine too low: {cos8}"

        # B=2, M=4 -> automatically routes to pure-Metal forward_v3_panel!
        xb = mx.random.normal((2, 4, g8.hidden), key=mx.random.key(5)).astype(g8.dtype)
        yb = fenced(None, xb)
        mx.eval(yb)
        assert stats["v3_panel_calls"] == 2
        assert stats["v3_panel_rows"] == 16

    # Prefill phase -> never intercepts!
    with attention_phase("prefill"):
        xp = mx.random.normal((1, 8, g8.hidden), key=mx.random.key(6)).astype(g8.dtype)
        assert fenced(None, xp) is None
        assert stats["v3_panel_calls"] == 2

    # 2. top_k=10 (Qwen4 geometry) via _V3PanelOnlyBinding!
    blk10 = _build_synthetic_moe_block(top_k=10)
    g10 = eb_geometry.of_block(blk10)
    assert v3_panel.supports_geometry(g10)
    only_binding = _V3PanelOnlyBinding(blk10, g10, stats)
    with attention_phase("decode_verify"):
        x10 = mx.random.normal((1, 4, g10.hidden), key=mx.random.key(7)).astype(g10.dtype)
        y10 = only_binding(None, x10)
        ref10 = stock(blk10, x10)
        mx.eval(y10, ref10)
        assert stats["v3_panel_calls"] == 3
        cos10 = float(
            (mx.sum(y10.astype(mx.float32) * ref10.astype(mx.float32))
             / mx.maximum(mx.sqrt(mx.sum(y10.astype(mx.float32) ** 2)) * mx.sqrt(mx.sum(ref10.astype(mx.float32) ** 2)), mx.array(1e-30))).item()
        )
        assert cos10 > 0.999, f"top_k=10 v3_panel parity cosine too low: {cos10}"


# ---------------------------------------------------------------------------
# 5. Native C++ v0.7.0 V3RoundCoordinator (Grammar Mask + Tree Commit + Coverage)
# ---------------------------------------------------------------------------


def test_round_program_v3_coordinator_grammar_mask_tree_commit_and_coverage_receipts():
    """Verify V3RoundCoordinator C++ grammar mask, 2-CB tree KV commit, rope_delta, and RoundCoverageTracker."""
    coord = rp.v3_round_coordinator()
    assert engine_runtime.available() is True
    assert coord.available is True

    # 1. Zero-Python on-device C++ per-row grammar bitmask (W=4, vocab=128)
    W, V = 4, 128
    rng = np.random.default_rng(123)
    raw_np = rng.standard_normal((W, V)).astype(np.float32)
    raw_mx = mx.array(raw_np)
    row_masks = []
    allowed_sets = []
    for r in range(W):
        allowed = {r, (r * 5 + 17) % V, 127 - r}
        allowed_sets.append(allowed)
        words = [0, 0, 0, 0]
        for tok in allowed:
            words[tok >> 5] |= 1 << (tok & 31)
        row_masks.append(words)

    masked, g_receipt = coord.apply_grammar_masks_on_device(
        raw_mx, row_masks, slot_id=1, rope_delta=-4, offset=16, capacity=64, has_image_history=True
    )
    mx.eval(masked)
    assert g_receipt["native_grammar_slot"] is True
    assert g_receipt["cb_count"] == 2
    assert g_receipt["python_crossings"] == 0
    got = np.asarray(masked)
    for r in range(W):
        for tok in range(V):
            if tok in allowed_sets[r]:
                assert got[r, tok] == pytest.approx(raw_np[r, tok], abs=1e-6)
            else:
                assert np.isneginf(got[r, tok])
    # Raw logits buffer must remain untouched.
    assert np.allclose(np.asarray(raw_mx), raw_np)

    # 2. Native C++ 2-CB explicit tree/chain path_row_indices paged KV commit with rope_delta & LOOKUP_COPY
    B, Hkv, page_size, num_pages, D = 1, 2, 4, 8, 32
    cap = num_pages * page_size
    offset = 5
    accepted_rows = [0, 2, 5]
    keys_init = np.full((B, Hkv, cap, D), -5.0, dtype=np.float16)
    vals_init = np.full((B, Hkv, cap, D), -3.0, dtype=np.float16)
    new_k_np = rng.standard_normal((B, Hkv, 8, D)).astype(np.float16)
    new_v_np = rng.standard_normal((B, Hkv, 8, D)).astype(np.float16)
    pmap_np = np.array([2, 0, 1, 3, 4, 5, 6, 7], dtype=np.int32)
    keys_mx, vals_mx = mx.array(keys_init), mx.array(vals_init)
    new_k_mx, new_v_mx, pmap_mx = mx.array(new_k_np), mx.array(new_v_np), mx.array(pmap_np)
    mx.eval(keys_mx, vals_mx, new_k_mx, new_v_mx, pmap_mx)

    c_res = coord.execute_two_cb_tree_commit(
        slot_id=2,
        compute_mode=contracts.ComputeMode.LOSSLESS,
        proposal_source=contracts.ProposalSource.LOOKUP_COPY,
        width=8,
        path_row_indices=accepted_rows,
        offset=offset,
        capacity=cap,
        rope_delta=-3,
        bonus_token_id=42,
        pending_input_token_id=42,
        has_grammar=True,
        has_image_history=True,
        kv_commit={
            "keys": keys_mx,
            "values": vals_mx,
            "new_k": new_k_mx,
            "new_v": new_v_mx,
            "page_map": pmap_mx,
            "page_size_tokens": page_size,
            "is_ring": False,
            "elem_bytes": 2,
        },
    )
    assert c_res["native"] is True
    assert c_res["cb_count"] == 2
    assert c_res["python_crossings"] == 0
    assert c_res["pipelines_created_while_serving"] == 0
    assert c_res["atomic_all_leaves"] is True
    assert c_res["committed_offset_after"] == offset + len(accepted_rows)
    assert c_res["path_row_indices"] == accepted_rows

    # Verify paged KV destination slots got exact rows [0, 2, 5]!
    got_k = np.asarray(keys_mx)
    for step_idx, src_row in enumerate(accepted_rows):
        logical = offset + step_idx
        phys_page = int(pmap_np[logical // page_size])
        phys_slot = phys_page * page_size + (logical % page_size)
        assert np.allclose(got_k[:, :, phys_slot, :], new_k_np[:, :, src_row, :])

    # 3. RoundCoverageTracker accounting (zero silent fallback)
    cov = rp.RoundCoverageTracker()
    cov.record_round(native=True, route="round_program", proposal_source="mtp", rope_delta_active=True)
    cov.record_round(native=True, route="v3_lookup_bank", proposal_source="lookup_copy")
    cov.record_round(native=False, route="eager_plain", decline_reason="warmup_trace", proposal_source="mtp")
    d = cov.to_dict()
    assert d["total_rounds"] == 3
    assert d["native_rounds"] == 2
    assert d["native_round_pct"] == pytest.approx(66.67, abs=0.02)
    assert d["top_decline_reason"] == "warmup_trace"
    assert d["lookup_copy_rounds"] == 1
    assert d["rope_delta_rounds"] == 1


# ---------------------------------------------------------------------------
# 6. Opt-In S-Mode Standard & Extreme Synthetic Verification
# ---------------------------------------------------------------------------


def test_smode_std_and_extreme_synthetic_hooks_and_kl_receipt(monkeypatch):
    """Verify load-time immutability, prefill-only W4A8, Dv GDN compression, and Extreme KL receipt."""
    from mlx_lm.models.switch_layers import SwitchGLU
    from mtplx.smode.profile import detect_chip_tier_and_dual_die

    _clean_v3_env(monkeypatch)
    monkeypatch.setenv("MTPLX_LOOKUP_CHAIN", "0")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")

    class _HybridSyntheticModel:
        def __init__(self, vocab: int = 32, hidden: int = 128, experts: int = 4):
            self.vocab = vocab
            self.hidden = hidden
            self.experts = experts
            self.args = SimpleNamespace(model_type="qwen3_5_moe", num_experts=experts)
            self.mtp = SimpleNamespace(_mtplx_lora_targets=[])
            lin = nn.Linear(hidden, hidden, bias=False)
            self.q_proj_q = nn.QuantizedLinear.from_linear(lin, bits=4, group_size=64)
            self.switch_mlp = SwitchGLU(hidden, hidden, experts, bias=False)
            for proj_name in ("gate_proj", "up_proj", "down_proj"):
                proj = getattr(self.switch_mlp, proj_name)
                proj.weight = proj.weight.astype(mx.float16)
                setattr(self.switch_mlp, proj_name, proj.to_quantized(group_size=64, bits=4))
            mx.eval(self.q_proj_q.parameters(), self.switch_mlp.parameters())
            self.model = SimpleNamespace(
                layers=[
                    SimpleNamespace(
                        is_linear=True,
                        linear_attn=SimpleNamespace(in_proj_qkv=self.q_proj_q),
                        mlp=SimpleNamespace(switch_mlp=self.switch_mlp),
                    )
                ]
            )

        def make_cache(self):
            # GDN cache entry: [conv_state, recurrent_state [B=1, Hv=2, Dv=64, Dk=64]]
            conv = mx.zeros((1, 3, 64), dtype=mx.float16)
            state = mx.random.normal((1, 2, 64, 64), key=mx.random.key(11)).astype(mx.float32)
            mx.eval(conv, state)
            return [[conv, state]]

        def make_mtp_cache(self):
            return []

        def mtp_update_cache(self, h, t, **_k):
            return h

        def _logits_for(self, n: int, *, shift: float = 0.0) -> mx.array:
            row = [0.0] * self.vocab
            row[2] = 2.0 + shift
            row[3] = 1.7 - shift
            row[4] = 0.5
            return mx.array([[row] * n], dtype=mx.float32)

        def __call__(self, ids, *, cache=None, return_hidden=False, hidden_variant=None, emit_logits=True, logits_keep=None):
            seq = int(ids.shape[1])
            # Run both dense quantized linear and routed SwitchGLU inside prefill so
            # prefill-only W4A8 dense and MoE hooks execute on real eligible geometries.
            x = mx.ones((1, seq, self.hidden), dtype=mx.float16) * 0.1
            idx_row = mx.arange(seq, dtype=mx.uint32)
            inds = mx.stack([idx_row % self.experts, (idx_row + 1) % self.experts], axis=-1)[None, :, :]
            y_q = self.q_proj_q(x)
            y_moe = self.switch_mlp(x, inds)
            mx.eval(y_q, y_moe)
            if cache and len(cache) > 0:
                cache[0][1] = cache[0][1] * 0.99 + 0.01
            k = seq if logits_keep is None else min(seq, logits_keep)
            l = self._logits_for(k, shift=0.0) if emit_logits else None
            h = mx.zeros((1, seq, self.hidden), dtype=mx.float32)
            if not emit_logits:
                return (None, h) if return_hidden else None
            return (l, h) if return_hidden else l

        def mtp_forward(self, h, t, **_k):
            seq = int(t.shape[1])
            # Slightly shifted draft distribution vs target so S-Mode Extreme relaxed
            # acceptance produces measurable non-zero analytic KL!
            return self._logits_for(seq, shift=0.4), mx.zeros((1, seq, self.hidden), dtype=mx.float32)

    rt = _make_scripted_runtime(_HybridSyntheticModel())
    # Verify load-time immutability enforcement:
    rt.compute_mode = contracts.ComputeMode.LOSSLESS
    with pytest.raises(RuntimeError, match="load-time immutable"):
        _resolve_v3_compute_mode(rt, "smode_extreme")
    rt.compute_mode = None

    chip_tier, _ = detect_chip_tier_and_dual_die()
    is_m5_nax = chip_tier == contracts.ChipTier.M5_NAX
    # 136 tokens satisfies the real default prefill_w4a8_min_prompt_len (128) without env overrides.
    prompt = [i % 32 for i in range(136)]

    # 1A. S-Mode Standard with real production defaults:
    #     - Routed MoE W4A8 prefill fires by default on qwen3_5_moe.
    #     - Dense W4A8 prefill stays fenced off on M5 NAX (native MLX NAX is faster) and active on M1-M4.
    #     - Live post_prefill/post_decode skips no-op in-place GDN FP32->INT8->FP32 round-trips by default.
    out_std = generate_mtpk(
        rt,
        prompt,
        max_tokens=16,
        sampler=SamplerConfig(temperature=0.8, top_p=0.95, top_k=8),
        speculative_depth=3,
        seed=7,
        stop_token_ids=set(),
        verify_strategy="batched",
        compute_mode="smode_std",
    )
    assert out_std.stats.compute_mode == "smode_std"
    sm_std = out_std.stats.v3_smode
    assert sm_std["active"] is True
    assert sm_std["vision_tower_untouched"] is True
    assert sm_std["prefill_w4a8"]["eligible"] is True
    assert sm_std["prefill_w4a8"]["errors"] == 0
    assert sm_std["prefill_w4a8"]["moe_calls"] > 0
    if is_m5_nax:
        assert sm_std["prefill_w4a8"]["calls"] == 0
    else:
        assert sm_std["prefill_w4a8"]["calls"] > 0
    assert sm_std["gdn_state_dv"]["bits"] == 8
    assert sm_std["gdn_state_dv"]["layers_compressed"] == 0
    assert sm_std["relaxed_acceptance"] is False

    # 1B. S-Mode Standard with explicit dense W4A8 + live 8-bit Dv GDN round-trip opt-ins:
    monkeypatch.setenv("MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX", "1")
    monkeypatch.setenv("MTPLX_SMODE_FORCE_GDN_ROUNDTRIP", "1")
    out_std_opt = generate_mtpk(
        rt,
        prompt,
        max_tokens=16,
        sampler=SamplerConfig(temperature=0.8, top_p=0.95, top_k=8),
        speculative_depth=3,
        seed=7,
        stop_token_ids=set(),
        verify_strategy="batched",
        compute_mode="smode_std",
    )
    sm_std_opt = out_std_opt.stats.v3_smode
    assert sm_std_opt["prefill_w4a8"]["eligible"] is True
    assert sm_std_opt["prefill_w4a8"]["calls"] > 0
    assert sm_std_opt["prefill_w4a8"]["moe_calls"] > 0
    assert sm_std_opt["prefill_w4a8"]["errors"] == 0
    assert sm_std_opt["gdn_state_dv"]["bits"] == 8
    assert sm_std_opt["gdn_state_dv"]["layers_compressed"] >= 1
    assert sm_std_opt["gdn_state_dv"]["compression_ratio"] > 1.5
    assert sm_std_opt["relaxed_acceptance"] is False

    # 2A. S-Mode Extreme with real defaults (relaxed acceptance + KL receipt + MoE W4A8):
    monkeypatch.delenv("MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX", raising=False)
    monkeypatch.delenv("MTPLX_SMODE_FORCE_GDN_ROUNDTRIP", raising=False)
    out_ext = generate_mtpk(
        rt,
        prompt,
        max_tokens=20,
        sampler=SamplerConfig(temperature=0.8, top_p=0.95, top_k=8),
        speculative_depth=3,
        seed=7,
        stop_token_ids=set(),
        verify_strategy="batched",
        compute_mode="smode_extreme",
    )
    assert out_ext.stats.compute_mode == "smode_extreme"
    sm_ext = out_ext.stats.v3_smode
    assert sm_ext["active"] is True
    assert sm_ext["vision_tower_untouched"] is True
    assert sm_ext["prefill_w4a8"]["eligible"] is True
    assert sm_ext["prefill_w4a8"]["moe_calls"] > 0
    assert sm_ext["prefill_w4a8"]["errors"] == 0
    if is_m5_nax:
        assert sm_ext["prefill_w4a8"]["calls"] == 0
    else:
        assert sm_ext["prefill_w4a8"]["calls"] > 0
    assert sm_ext["gdn_state_dv"]["bits"] == 4
    assert sm_ext["gdn_state_dv"]["layers_compressed"] == 0
    assert sm_ext["relaxed_acceptance"] is True
    assert out_ext.stats.v3_verifier["relaxed_enabled"] is True
    assert out_ext.stats.v3_verifier["rounds"] > 0
    assert out_ext.stats.v3_verifier["total_kl_nats"] >= 0.0

    # 2B. S-Mode Extreme with explicit dense W4A8 + 4-bit Dv GDN round-trip opt-ins:
    monkeypatch.setenv("MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX", "1")
    monkeypatch.setenv("MTPLX_SMODE_FORCE_GDN_ROUNDTRIP", "1")
    out_ext_opt = generate_mtpk(
        rt,
        prompt,
        max_tokens=20,
        sampler=SamplerConfig(temperature=0.8, top_p=0.95, top_k=8),
        speculative_depth=3,
        seed=7,
        stop_token_ids=set(),
        verify_strategy="batched",
        compute_mode="smode_extreme",
    )
    sm_ext_opt = out_ext_opt.stats.v3_smode
    assert sm_ext_opt["prefill_w4a8"]["calls"] > 0
    assert sm_ext_opt["prefill_w4a8"]["moe_calls"] > 0
    assert sm_ext_opt["prefill_w4a8"]["errors"] == 0
    assert sm_ext_opt["gdn_state_dv"]["bits"] == 4
    assert sm_ext_opt["gdn_state_dv"]["layers_compressed"] >= 1
    assert sm_ext_opt["gdn_state_dv"]["compression_ratio"] > 3.0
    assert sm_ext_opt["relaxed_acceptance"] is True
    assert out_ext_opt.stats.v3_verifier["relaxed_enabled"] is True
    assert out_ext_opt.stats.v3_verifier["rounds"] > 0
    assert out_ext_opt.stats.v3_verifier["total_kl_nats"] >= 0.0


# ---------------------------------------------------------------------------
# 7. Live Real-Model 35B-A3B Metal GPU Parity & Route Verification (Law 5!)
# ---------------------------------------------------------------------------


_CODE_REWRITE_PROMPT = """Rewrite the following Python function verbatim, keeping every single variable name, docstring, helper call, and comment identical, except change `timeout_s = 30.0` to `timeout_s = 60.0`. Output ONLY the Python code block with no explanation:

```python
def run_bounded_batch_pipeline(
    records: list[dict[str, float]],
    *,
    batch_size: int = 32,
    max_retries: int = 3,
    timeout_s: float = 30.0,
) -> dict[str, float]:
    \"\"\"Aggregate normalized latency and throughput metrics across record batches.\"\"\"
    total_latency_ms = 0.0
    total_tokens = 0.0
    completed_batches = 0
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        if not chunk:
            continue
        chunk_latency = sum(float(item.get("latency_ms", 0.0)) for item in chunk)
        chunk_tokens = sum(float(item.get("tokens", 0.0)) for item in chunk)
        total_latency_ms += chunk_latency
        total_tokens += chunk_tokens
        completed_batches += 1
    mean_latency_ms = total_latency_ms / max(1, completed_batches)
    throughput_tok_s = (total_tokens * 1000.0) / max(1e-6, total_latency_ms)
    return {
        "completed_batches": float(completed_batches),
        "total_tokens": float(total_tokens),
        "mean_latency_ms": float(mean_latency_ms),
        "throughput_tok_s": float(throughput_tok_s),
        "timeout_s": float(timeout_s),
    }
```

Rewritten Python code:
```python
"""


def _release_gpu_memory() -> None:
    """Law 5: reclaim Metal buffers AFTER the caller drops its runtime references."""
    gc.collect()
    try:
        mx.synchronize()
    except Exception:
        pass
    try:
        mx.clear_cache()
    except Exception:
        pass
    gc.collect()


@pytest.mark.skipif(
    not _LIVE_E2E_GPU_ENABLED,
    reason="Real-weight live GPU E2E tests require explicit MTPLX_RUN_LIVE_E2E_GPU=1",
)
@pytest.mark.skipif(
    not MODEL_35B_PATH.exists(),
    reason=f"Real 35B-A3B model pack not found at {MODEL_35B_PATH}",
)
def test_live_35b_lossless_code_rewrite_greedy_and_sampled_parity(monkeypatch):
    """Live M5 Max GPU verification of 35B-A3B Lossless: lookup chain, C2F, MoE panel, parity, zero S-Mode."""
    _clean_v3_env(monkeypatch)
    rt = load_runtime(str(MODEL_35B_PATH), mtp=True)
    try:
        prompt_ids = list(rt.tokenizer.encode(_CODE_REWRITE_PROMPT))
        max_toks = 96

        # 1. Greedy AR reference
        ar_out = generate_ar(
            rt,
            prompt_ids,
            max_tokens=max_toks,
            sampler=SamplerConfig(temperature=0.0),
        )
        # 2. Greedy MTP-3 Default Lossless (Law 2 ON: 4-gram lookup + C2F + MoE panel fence!)
        mtp_on = generate_mtpk(
            rt,
            prompt_ids,
            max_tokens=max_toks,
            sampler=SamplerConfig(temperature=0.0),
            speculative_depth=3,
        )
        # 3. Greedy MTP-3 with lookup & ccopy OFF (pure MTP baseline for tok/rd comparison)
        monkeypatch.setenv("MTPLX_LOOKUP_CHAIN", "0")
        monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
        mtp_pure = generate_mtpk(
            rt,
            prompt_ids,
            max_tokens=max_toks,
            sampler=SamplerConfig(temperature=0.0),
            speculative_depth=3,
        )
        # 3b. Greedy MTP-3 with MTPLX_ROUND_PROGRAM=1 (native single-CB round lane on 35B!)
        monkeypatch.setenv("MTPLX_ROUND_PROGRAM", "1")
        mtp_rp = generate_mtpk(
            rt,
            prompt_ids,
            max_tokens=64,
            sampler=SamplerConfig(temperature=0.0),
            speculative_depth=3,
            mtp_cache_policy="persistent",
            mtp_history_policy="committed",
            verify_strategy="capture_commit",
            verify_core="linear-gdn-from-conv-tape",
        )
        # 4. Sampled turn (Qwen 3.6 native sampler: temp=0.6, top_p=0.95, top_k=20) with Law 2 defaults ON!
        _clean_v3_env(monkeypatch)
        mtp_sampled = generate_mtpk(
            rt,
            prompt_ids,
            max_tokens=64,
            sampler=SamplerConfig(temperature=0.6, top_p=0.95, top_k=20),
            speculative_depth=3,
            seed=42,
        )

        # Strict parity check vs AR reference (non-empty, matched length, exact token equality)
        ar_tokens = list(ar_out.tokens)
        mtp_on_tokens = list(mtp_on.tokens)
        mtp_pure_tokens = list(mtp_pure.tokens)
        mtp_rp_tokens = list(mtp_rp.tokens)
        expected_rp_len = min(64, len(ar_tokens))
        greedy_exact_match = len(mtp_on_tokens) == len(ar_tokens) and mtp_on_tokens == ar_tokens
        pure_exact_match = len(mtp_pure_tokens) == len(ar_tokens) and mtp_pure_tokens == ar_tokens
        rp_exact_match = (
            len(mtp_rp_tokens) == expected_rp_len
            and mtp_rp_tokens == ar_tokens[:expected_rp_len]
        )

        on_tok_rd = len(mtp_on_tokens) / max(1, mtp_on.stats.total_rounds)
        pure_tok_rd = len(mtp_pure_tokens) / max(1, mtp_pure.stats.total_rounds)

        print(
            "\n[W3A-1 LIVE 35B-A3B LOSSLESS — PROVISIONAL (active laptop)]"
            f"\n  prompt_tokens={len(prompt_ids)} max_tokens={max_toks}"
            f"\n  AR greedy:          tokens={len(ar_tokens)} tok_s={ar_out.stats.decode_tok_s:.2f} (PROVISIONAL)"
            f"\n  MTP-3 Default ON:   tokens={len(mtp_on_tokens)} rounds={mtp_on.stats.total_rounds} "
            f"tok/rd={on_tok_rd:.2f} tok_s={mtp_on.stats.decode_tok_s:.2f} (PROVISIONAL)"
            f"\n  MTP-3 Pure (no-lc): tokens={len(mtp_pure_tokens)} rounds={mtp_pure.stats.total_rounds} "
            f"tok/rd={pure_tok_rd:.2f} tok_s={mtp_pure.stats.decode_tok_s:.2f} (PROVISIONAL) "
            f"native={mtp_pure.stats.native_rounds}/{mtp_pure.stats.total_rounds} "
            f"({mtp_pure.stats.native_round_pct:.1f}%) top_decline={mtp_pure.stats.top_decline_reason}"
            f"\n  MTP-3 RoundProg=1:  tokens={len(mtp_rp_tokens)} rounds={mtp_rp.stats.total_rounds} "
            f"tok_s={mtp_rp.stats.decode_tok_s:.2f} (PROVISIONAL) exact_vs_ar={rp_exact_match} "
            f"native={mtp_rp.stats.native_rounds}/{mtp_rp.stats.total_rounds} "
            f"({mtp_rp.stats.native_round_pct:.1f}%) top_decline={mtp_rp.stats.top_decline_reason} "
            f"declines={mtp_rp.stats.round_decline_counters}"
            f"\n  Parity vs AR:       on_exact={greedy_exact_match} pure_exact={pure_exact_match} rp_exact={rp_exact_match}"
            f"\n  Lookup chain:       {mtp_on.stats.v3_lookup_chain}"
            f"\n  Context copy:       rounds={mtp_on.stats.context_copy_rounds} acc={mtp_on.stats.context_copy_accepted_tokens}"
            f"\n  Coarse-to-fine:     {mtp_on.stats.v3_coarse_to_fine}"
            f"\n  MoE panel fence:    {mtp_on.stats.v3_moe_panel}"
            f"\n  Round coverage:     native={mtp_on.stats.native_rounds}/{mtp_on.stats.total_rounds} "
            f"({mtp_on.stats.native_round_pct:.1f}%) top_decline={mtp_on.stats.top_decline_reason} "
            f"declines={mtp_on.stats.round_decline_counters}"
            f"\n  S-Mode Lossless:    {mtp_on.stats.v3_smode}"
            f"\n  MTP-3 Sampled:      tokens={len(mtp_sampled.tokens)} rounds={mtp_sampled.stats.total_rounds} "
            f"tok/rd={len(mtp_sampled.tokens)/max(1, mtp_sampled.stats.total_rounds):.2f} "
            f"tok_s={mtp_sampled.stats.decode_tok_s:.2f} (PROVISIONAL) "
            f"native={mtp_sampled.stats.native_rounds}/{mtp_sampled.stats.total_rounds} "
            f"({mtp_sampled.stats.native_round_pct:.1f}%) lookup={mtp_sampled.stats.v3_lookup_chain}"
            f" smode={mtp_sampled.stats.v3_smode}",
            flush=True,
        )

        # Assertions (Law 2 + Law 6)
        assert len(ar_tokens) > 0, "AR greedy produced empty output"
        assert len(mtp_on_tokens) == len(ar_tokens), (
            f"MTP-3 Default ON length mismatch: {len(mtp_on_tokens)} vs AR {len(ar_tokens)}"
        )
        assert mtp_on_tokens == ar_tokens, "MTP-3 Default ON greedy tokens diverged from AR reference"
        assert len(mtp_pure_tokens) == len(ar_tokens), (
            f"MTP-3 Pure length mismatch: {len(mtp_pure_tokens)} vs AR {len(ar_tokens)}"
        )
        assert mtp_pure_tokens == ar_tokens, "MTP-3 Pure greedy tokens diverged from AR reference"
        assert len(mtp_rp_tokens) > 0, "MTPLX_ROUND_PROGRAM=1 produced empty output"
        assert len(mtp_rp_tokens) == expected_rp_len, (
            f"MTPLX_ROUND_PROGRAM=1 length mismatch: {len(mtp_rp_tokens)} vs expected {expected_rp_len}"
        )
        assert rp_exact_match, "MTPLX_ROUND_PROGRAM=1 diverged from AR greedy output"
        assert mtp_on.stats.v3_lookup_chain["enabled"] is True
        assert mtp_on.stats.v3_lookup_chain["adaptive_depth_default"] is False
        assert mtp_on.stats.v3_lookup_chain["probes"] >= mtp_on.stats.v3_lookup_chain["hits"]
        assert (
            mtp_on.stats.v3_lookup_chain["rounds"] > 0
            or mtp_on.stats.context_copy_rounds > 0
        ), "Expected prompt/lookup copy to fire on code-rewrite prompt!"
        assert on_tok_rd > pure_tok_rd, f"Expected lookup/copy to boost tok/rd: {on_tok_rd:.2f} vs {pure_tok_rd:.2f}"
        assert mtp_pure.stats.native_rounds > 0, f"Expected native Metal verify rounds on pure 35B MTP: {mtp_pure.stats.round_decline_counters}"
        assert mtp_on.stats.v3_moe_panel["enabled"] is True
        assert mtp_on.stats.v3_moe_panel["fenced_layers"] > 0
        assert mtp_on.stats.total_rounds > 0
        assert mtp_on.stats.compute_mode == "lossless"
        assert mtp_on.stats.v3_smode["active"] is False
        assert mtp_on.stats.v3_smode["smode_pipelines_built"] == 0
        assert mtp_on.stats.v3_smode["smode_bytes_allocated"] == 0

        # Sampled turn assertions
        assert len(mtp_sampled.tokens) > 0
        assert mtp_sampled.stats.total_rounds > 0
        assert mtp_sampled.stats.compute_mode == "lossless"
        assert mtp_sampled.stats.v3_smode["smode_pipelines_built"] == 0
        assert mtp_sampled.stats.v3_smode["smode_bytes_allocated"] == 0
    finally:
        rt = None
        _release_gpu_memory()


@pytest.mark.skipif(
    not _LIVE_E2E_GPU_ENABLED,
    reason="Real-weight live GPU E2E tests require explicit MTPLX_RUN_LIVE_E2E_GPU=1",
)
@pytest.mark.skipif(
    not MODEL_35B_PATH.exists(),
    reason=f"Real 35B-A3B model pack not found at {MODEL_35B_PATH}",
)
def test_live_35b_smode_std_and_extreme_sequential(monkeypatch):
    """Live M5 Max GPU verification of S-Mode Standard & Extreme sequentially on 35B-A3B (Law 5!)."""
    from mtplx.smode.profile import detect_chip_tier_and_dual_die

    _clean_v3_env(monkeypatch)
    # _CODE_REWRITE_PROMPT (~393 tokens) already exceeds the real default
    # prefill_w4a8_min_prompt_len (128). Keep pure MTP active by isolating copy/lookup.
    monkeypatch.setenv("MTPLX_LOOKUP_CHAIN", "0")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")

    chip_tier, _ = detect_chip_tier_and_dual_die()
    is_m5_nax = chip_tier == contracts.ChipTier.M5_NAX

    # ---- Arm 1: S-Mode Standard ----
    rt_std = load_runtime(str(MODEL_35B_PATH), mtp=True)
    out_std = None
    out_std_opt = None
    try:
        prompt_ids = list(rt_std.tokenizer.encode(_CODE_REWRITE_PROMPT))
        # Turn 1A: real production defaults (M5 NAX keeps dense W4A8 fenced so native NAX
        # quantized_matmul serves prefill; live post_prefill/post_decode skips no-op GDN round-trips).
        out_std = generate_mtpk(
            rt_std,
            prompt_ids,
            max_tokens=48,
            sampler=SamplerConfig(temperature=0.6, top_p=0.95, top_k=20),
            speculative_depth=3,
            seed=42,
            compute_mode="smode_std",
        )
        sm_std = out_std.stats.v3_smode
        print(
            "\n[W3A-1 LIVE 35B-A3B S-MODE STANDARD - PROVISIONAL (active laptop)]"
            f"\n  tokens={len(out_std.tokens)} rounds={out_std.stats.total_rounds} "
            f"tok/rd={len(out_std.tokens)/max(1, out_std.stats.total_rounds):.2f} "
            f"tok_s={out_std.stats.decode_tok_s:.2f} (PROVISIONAL)"
            f"\n  smode_std={sm_std}",
            flush=True,
        )
        assert len(out_std.tokens) > 0
        assert out_std.stats.compute_mode == "smode_std"
        assert sm_std["active"] is True
        assert sm_std["vision_tower_untouched"] is True
        assert sm_std["prefill_w4a8"]["eligible"] is True
        assert sm_std["prefill_w4a8"]["errors"] == 0
        if is_m5_nax:
            assert sm_std["prefill_w4a8"]["calls"] == 0
        else:
            assert sm_std["prefill_w4a8"]["calls"] > 0
        assert sm_std["gdn_state_dv"]["bits"] == 8
        assert sm_std["gdn_state_dv"]["layers_compressed"] == 0
        assert sm_std["kv_tiered_rot"]["active"] is False
        assert sm_std["relaxed_acceptance"] is False

        # Turn 1B: on the same loaded runtime, verify opt-in dense W4A8 + 8-bit Dv GDN hooks execute cleanly.
        monkeypatch.setenv("MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX", "1")
        monkeypatch.setenv("MTPLX_SMODE_FORCE_GDN_ROUNDTRIP", "1")
        out_std_opt = generate_mtpk(
            rt_std,
            prompt_ids,
            max_tokens=16,
            sampler=SamplerConfig(temperature=0.6, top_p=0.95, top_k=20),
            speculative_depth=3,
            seed=42,
            compute_mode="smode_std",
        )
        sm_std_opt = out_std_opt.stats.v3_smode
        assert len(out_std_opt.tokens) > 0
        assert out_std_opt.stats.compute_mode == "smode_std"
        assert sm_std_opt["active"] is True
        assert sm_std_opt["vision_tower_untouched"] is True
        assert sm_std_opt["prefill_w4a8"]["eligible"] is True
        assert sm_std_opt["prefill_w4a8"]["calls"] > 0
        assert sm_std_opt["prefill_w4a8"]["errors"] == 0
        assert sm_std_opt["gdn_state_dv"]["bits"] == 8
        assert sm_std_opt["gdn_state_dv"]["layers_compressed"] >= 30
        assert sm_std_opt["gdn_state_dv"]["compression_ratio"] > 1.5
        assert sm_std_opt["relaxed_acceptance"] is False
    finally:
        monkeypatch.delenv("MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX", raising=False)
        monkeypatch.delenv("MTPLX_SMODE_FORCE_GDN_ROUNDTRIP", raising=False)
        out_std = None
        out_std_opt = None
        rt_std = None
        _release_gpu_memory()

    # ---- Arm 2: S-Mode Extreme (strictly after unloading S-Mode Standard - Law 5!) ----
    monkeypatch.setenv("MTPLX_SMODE_KV_CROSSOVER", "64")
    monkeypatch.setenv("MTPLX_SMODE_KV_TAIL_TOKENS", "64")
    rt_ext = load_runtime(str(MODEL_35B_PATH), mtp=True)
    out_ext = None
    out_ext_opt = None
    try:
        prompt_ids = list(rt_ext.tokenizer.encode(_CODE_REWRITE_PROMPT))
        # Turn 2A: Extreme defaults (relaxed acceptance + KL + explicit rot_k5v4 KV crossover).
        out_ext = generate_mtpk(
            rt_ext,
            prompt_ids,
            max_tokens=48,
            sampler=SamplerConfig(temperature=0.6, top_p=0.95, top_k=20),
            speculative_depth=3,
            seed=42,
            compute_mode="smode_extreme",
        )
        sm_ext = out_ext.stats.v3_smode
        ver_ext = out_ext.stats.v3_verifier
        print(
            "\n[W3A-1 LIVE 35B-A3B S-MODE EXTREME - PROVISIONAL (active laptop)]"
            f"\n  tokens={len(out_ext.tokens)} rounds={out_ext.stats.total_rounds} "
            f"tok/rd={len(out_ext.tokens)/max(1, out_ext.stats.total_rounds):.2f} "
            f"tok_s={out_ext.stats.decode_tok_s:.2f} (PROVISIONAL)"
            f"\n  verifier_extreme={ver_ext}"
            f"\n  smode_extreme={sm_ext}",
            flush=True,
        )
        assert len(out_ext.tokens) > 0
        assert out_ext.stats.compute_mode == "smode_extreme"
        assert sm_ext["active"] is True
        assert sm_ext["vision_tower_untouched"] is True
        assert sm_ext["prefill_w4a8"]["eligible"] is True
        assert sm_ext["prefill_w4a8"]["errors"] == 0
        if is_m5_nax:
            assert sm_ext["prefill_w4a8"]["calls"] == 0
        else:
            assert sm_ext["prefill_w4a8"]["calls"] > 0
        assert sm_ext["gdn_state_dv"]["bits"] == 4
        assert sm_ext["gdn_state_dv"]["layers_compressed"] == 0
        assert sm_ext["kv_tiered_rot"]["active"] is True
        assert sm_ext["kv_tiered_rot"]["kv_mode"] == "rot_k5v4"
        assert sm_ext["relaxed_acceptance"] is True
        assert ver_ext["relaxed_enabled"] is True
        assert ver_ext["rounds"] > 0
        assert ver_ext["total_kl_nats"] >= 0.0

        # Turn 2B: on the same loaded runtime, verify opt-in dense W4A8 + 4-bit Dv GDN hooks execute cleanly.
        monkeypatch.setenv("MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX", "1")
        monkeypatch.setenv("MTPLX_SMODE_FORCE_GDN_ROUNDTRIP", "1")
        out_ext_opt = generate_mtpk(
            rt_ext,
            prompt_ids,
            max_tokens=16,
            sampler=SamplerConfig(temperature=0.6, top_p=0.95, top_k=20),
            speculative_depth=3,
            seed=42,
            compute_mode="smode_extreme",
        )
        sm_ext_opt = out_ext_opt.stats.v3_smode
        ver_ext_opt = out_ext_opt.stats.v3_verifier
        assert len(out_ext_opt.tokens) > 0
        assert out_ext_opt.stats.compute_mode == "smode_extreme"
        assert sm_ext_opt["active"] is True
        assert sm_ext_opt["vision_tower_untouched"] is True
        assert sm_ext_opt["prefill_w4a8"]["eligible"] is True
        assert sm_ext_opt["prefill_w4a8"]["calls"] > 0
        assert sm_ext_opt["prefill_w4a8"]["errors"] == 0
        assert sm_ext_opt["gdn_state_dv"]["bits"] == 4
        assert sm_ext_opt["gdn_state_dv"]["layers_compressed"] >= 30
        assert sm_ext_opt["gdn_state_dv"]["compression_ratio"] > 3.0
        assert sm_ext_opt["kv_tiered_rot"]["active"] is True
        assert sm_ext_opt["kv_tiered_rot"]["kv_mode"] == "rot_k5v4"
        assert sm_ext_opt["relaxed_acceptance"] is True
        assert ver_ext_opt["relaxed_enabled"] is True
        assert ver_ext_opt["rounds"] > 0
        assert ver_ext_opt["total_kl_nats"] >= 0.0
    finally:
        monkeypatch.delenv("MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX", raising=False)
        monkeypatch.delenv("MTPLX_SMODE_FORCE_GDN_ROUNDTRIP", raising=False)
        out_ext = None
        out_ext_opt = None
        rt_ext = None
        _release_gpu_memory()
