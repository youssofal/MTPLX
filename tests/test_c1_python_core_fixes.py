# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for C1 Python engine and harness fixes.

Covers:
1. C1.1 ThinkingGuard inside generate_block_draft (budget_tokens=31999 stays on
   block-drafter with 0 bypass; forced budgets 64 and 256 land </think> at exact
   budget with zero overrun inside 8-token blocks, then ban re-entry and resume
   block drafting once dormant; both non-fused and fused-round loops).
2. C1.2 v3_dense_mlp.py removes explicit mx.contiguous() slack-copy calls.
3. C1.3 T>0 native MTP draft readiness (5120 hidden dim, M1 704-thread cap,
   component-cut decoupling, native draft counters, launch_cuts toggle).
4. C1.5 DFlash2 ring persistence across warm RAM / near-prefix / SSD codec hits
   (bounded, zero leak) and _Qwen4ConcurrencyGate background-aux protection.
"""

from __future__ import annotations

import ast
import inspect
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mtplx import generation as gen
from mtplx.block_draft import serve_loop as sl
from mtplx.block_draft.chain import Sampler
from mtplx.block_draft.spec import BlockDrafterSpec, LayerAttention, ProposalHead
from mtplx.cache_bank import codec as cache_codec
from mtplx.cache_state import CacheSnapshot
from mtplx.kernels import draft_input_norms, draft_step, launch_cuts
from mtplx.sampling import SamplerConfig
from mtplx.server import openai as openai_mod
from mtplx.session_bank import SessionBank
from mtplx.thinking_guard import ThinkingGuardConfig

THINK_OPEN = 30
THINK_CLOSE = 31
BRIDGE = (28, 29)
EOS_TOKEN = 1
VOCAB = 32


@pytest.fixture(autouse=True)
def _force_cpu_device():
    """Guarantee zero GPU/Metal work during pure-CPU unit tests."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield prev
    finally:
        mx.set_default_device(prev)


def _make_spec(
    *,
    block_size: int = 8,
    vocab_size: int = VOCAB,
    hidden_size: int = 8,
    num_layers: int = 2,
    num_kv_heads: int = 2,
    head_dim: int = 4,
    window: int | None = 64,
    causal: bool = True,
) -> BlockDrafterSpec:
    return BlockDrafterSpec(
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_heads=num_kv_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        block_size=block_size,
        mask_token_id=0,
        tap_layers=(0,),
        target_layers=1,
        layers=tuple(
            LayerAttention(causal=causal, window=window) for _ in range(num_layers)
        ),
        head=ProposalHead.INDEPENDENT,
    )


class _CpuRing:
    def __init__(
        self,
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        window: int | None,
        capacity: int,
        dtype: mx.Dtype = mx.float32,
    ) -> None:
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.window = window
        self.bounded = window is not None
        self.capacity = capacity
        self.dtype = dtype
        self.start = 0
        self.end = 0
        self.initialized = False
        self.keys = [
            mx.zeros((1, num_kv_heads, capacity, head_dim), dtype=dtype)
            for _ in range(num_layers)
        ]
        self.values = [
            mx.zeros((1, num_kv_heads, capacity, head_dim), dtype=dtype)
            for _ in range(num_layers)
        ]

    @property
    def held(self) -> int:
        return self.end - self.start

    def clone(self) -> "_CpuRing":
        out = _CpuRing(
            num_layers=self.num_layers,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            window=self.window,
            capacity=self.capacity,
            dtype=self.dtype,
        )
        out.start = self.start
        out.end = self.end
        out.initialized = self.initialized
        out.keys = [mx.array(k) for k in self.keys]
        out.values = [mx.array(v) for v in self.values]
        return out

    def ensure_dtype(self, dtype: mx.Dtype) -> None:
        self.dtype = dtype


class _CpuDrafterRuntime:
    def __init__(self, spec: BlockDrafterSpec, *, preferred_token: int = 5) -> None:
        self.spec = spec
        self.preferred_token = int(preferred_token)
        self.quantization_info = {"bits": 4, "group_size": 64, "hadamard_h32": False}
        self._compiled_enabled = True
        self._native_enabled = True
        self._fused_kernels_enabled = False
        self._compact_head = None
        self._site = None
        self.propose_native = 0
        self.propose_compiled = 0
        self.propose_eager = 0
        self.observed_calls: list[tuple[int, int]] = []

    def _resolve_width(self, candidates: int | None) -> int:
        return int(candidates or 8)

    def _default_ring_dtype(self) -> mx.Dtype:
        return mx.float32

    def new_ring(
        self,
        *,
        initial_capacity: int | None = None,
        dtype: mx.Dtype | None = None,
        headroom: int = 0,
    ) -> _CpuRing:
        win = self.spec.context_window
        cap = (
            (int(win) + int(headroom))
            if win is not None
            else max(1, int(initial_capacity or 64))
        )
        return _CpuRing(
            num_layers=self.spec.num_layers,
            num_kv_heads=self.spec.num_kv_heads,
            head_dim=self.spec.head_dim,
            window=win,
            capacity=cap,
            dtype=dtype or mx.float32,
        )

    def observe(
        self, ring: _CpuRing, taps: mx.array, *, position: int, sync: bool = False
    ) -> None:
        n = int(taps.shape[0])
        self.observed_calls.append((int(position), n))
        for i in range(n):
            slot = (int(position) + i) % ring.capacity
            val = float(int(position) + i + 1)
            for l_idx in range(ring.num_layers):
                ring.keys[l_idx][:, :, slot : slot + 1, :] = val
                ring.values[l_idx][:, :, slot : slot + 1, :] = -val
        ring.end = int(position) + n
        ring.initialized = True
        if ring.bounded and ring.window is not None and (ring.end - ring.start) > ring.window:
            ring.start = ring.end - ring.window

    def propose(self, ring: _CpuRing, anchor: int, **kwargs: Any) -> Any:
        bw = int(kwargs.get("block_size_override") or self.spec.block_size)
        n_d = max(1, bw - 1)
        cands = np.zeros((n_d, 2), dtype=np.int64)
        trans = np.zeros((n_d, 2, 2), dtype=np.float32)
        for i in range(n_d):
            cands[i, 0] = self.preferred_token
            cands[i, 1] = 6
            trans[i, :, 0] = 20.0
            trans[i, :, 1] = -20.0
        self.propose_native += 1
        return SimpleNamespace(
            candidates=cands,
            transitions=trans,
            nucleus=False,
            vocab_size=self.spec.vocab_size,
        )

    def propose_with_observe(
        self,
        ring: _CpuRing,
        prev_taps: mx.array,
        prev_pos: int,
        anchor: int,
        **kwargs: Any,
    ) -> Any:
        self.observe(ring, prev_taps, position=prev_pos)
        return self.propose(ring, anchor, **kwargs)


class _DeterministicThinkingAdapter:
    """CPU-only BlockDraftTargetAdapter stub emitting a scripted token stream."""

    def __init__(
        self,
        rt: Any,
        *,
        tap_layers: tuple[int, ...],
        block_size: int,
        scripted_target: Any,
        reopen_after_close: bool = False,
        enable_fused: bool = False,
        **kwargs: Any,
    ) -> None:
        self.rt = rt
        self.tap_layers = tap_layers
        self.block_size = int(block_size)
        self.hidden_size = 8
        self.is_widened = enable_fused
        self.is_nemochonk = False
        self._can_compile_verify = enable_fused
        self._deferred_gdn_enabled = enable_fused
        self._has_ssd_ple = False
        self._pending_verify_finalize = None
        self.text_model = SimpleNamespace()
        self.length = 0
        self.rope_delta = None
        self.prefill_tokens_completed = 0
        self.prefill_chunks_total = 1
        self.prefill_chunks_tap_skipped = 0
        self.prefill_chunks_logits_dropped = 0
        self.prefill_tap_rows_captured = 0
        self.prefill_tap_rows_skipped = 0
        self.native_verify_rounds = 0
        self.compiled_verify_rounds = 0
        self.eager_verify_rounds = 0
        self.deferred_gdn_rounds = 0
        self.fused_round_rounds = 0
        self.fused_round_native_rounds = 0
        self.tap_capture_mode = "reduced"
        self.cache: list[Any] = []
        self._scripted_target = scripted_target
        self._reopen_after_close = reopen_after_close
        self._prompt_len = 0
        self._pending_keep_width = 0
        self.commit_history: list[int] = []
        self.steered_steps = 0
        self.verify_rounds = 0
        self.fused_rounds = 0
        self._closed_seen = False

    def _resolve_read_plan(self, sampler: Sampler) -> tuple[int, float, bool] | None:
        return None

    def _logits_row(self, token_id: int) -> np.ndarray:
        row = np.full((VOCAB,), -20.0, dtype=np.float32)
        row[int(token_id)] = 20.0
        # Give THINK_OPEN a competing high logit right after close when testing ban
        if self._reopen_after_close and self._closed_seen and int(token_id) != THINK_CLOSE:
            row[THINK_OPEN] = 25.0
            row[7] = 18.0
        return row

    def _next_token_at(self, gen_index: int) -> int:
        if callable(self._scripted_target):
            return int(self._scripted_target(gen_index))
        return int(self._scripted_target)

    def prefill(self, prompt_ids: Any, **kwargs: Any) -> tuple[mx.array, mx.array]:
        self._prompt_len = len(prompt_ids)
        self.length = self._prompt_len
        self.prefill_tokens_completed = self._prompt_len
        self.prefill_tap_rows_captured = self._prompt_len
        row = self._logits_row(self._next_token_at(0))
        taps = mx.ones((self._prompt_len, self.hidden_size), dtype=mx.float32)
        return mx.array(row), taps

    def verify(self, block: list[int], **kwargs: Any) -> sl.VerifyStepResult:
        self.verify_rounds += 1
        self.native_verify_rounds += 1
        width = len(block)
        self._pending_keep_width = width
        base_gen_idx = self.length - self._prompt_len + 1
        rows = [self._logits_row(self._next_token_at(base_gen_idx + i)) for i in range(width)]
        logits = mx.array(np.stack(rows, axis=0), dtype=mx.float32)
        taps = mx.ones((width, self.hidden_size), dtype=mx.float32)
        return sl.VerifyStepResult(logits=logits, taps=taps, route="native")

    def fused_round_greedy(
        self,
        *,
        drafter_rt: Any,
        ring: Any,
        prev_taps_3d: mx.array,
        prev_pos: int,
        anchor: int,
        pos: int,
        verify_width: int = 8,
        propose_width: int = 8,
        on_submitted: Any = None,
        **kwargs: Any,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, str]:
        if on_submitted is not None:
            on_submitted()
        self.fused_rounds += 1
        self.fused_round_rounds += 1
        self.fused_round_native_rounds += 1
        self.native_verify_rounds += 1
        drafter_rt.propose_native += 1
        self._pending_keep_width = int(verify_width)
        base_gen_idx = pos - self._prompt_len + 1
        targets = [self._next_token_at(base_gen_idx + i) for i in range(verify_width)]
        # Drafter proposes all matching tokens so the entire 8-token block accepts!
        block_list = [int(anchor), *targets[:-1]]
        block_ids = mx.array([block_list], dtype=mx.int32)
        greedy_ids = mx.array([targets], dtype=mx.int32)
        greedy_bad = mx.array([False] * verify_width)
        new_taps = mx.ones((1, verify_width, self.hidden_size), dtype=mx.float32)
        return block_ids, greedy_ids, greedy_bad, new_taps, "native"

    def step_single_steered(
        self, anchor: int, *, greedy: bool = False
    ) -> tuple[mx.array, mx.array]:
        self.steered_steps += 1
        if int(anchor) == THINK_CLOSE:
            self._closed_seen = True
        gen_idx = self.length - self._prompt_len + 1
        row = self._logits_row(self._next_token_at(gen_idx))
        self.length += 1
        tap = mx.ones((1, self.hidden_size), dtype=mx.float32)
        return mx.array(row), tap

    def commit(self, keep: int, *, committed_tokens: int) -> None:
        self.commit_history.append(int(keep))
        self.length += int(keep)

    def flush_deferred_gdn(self) -> bool:
        return False

    def finalize_pending_verify(self) -> None:
        pass

    def demote_final_cache(
        self, *, last_token: int | None = None
    ) -> tuple[list[Any], mx.array, mx.array]:
        if last_token is not None:
            self.length += 1
        return (
            [SimpleNamespace(offset=self.length)],
            mx.zeros((1, VOCAB), dtype=mx.float32),
            mx.ones((1, self.hidden_size), dtype=mx.float32),
        )


# ---------------------------------------------------------------------------
# C1.1: ThinkingGuard inside generate_block_draft (31999 passive + 64 / 256 exact)
# ---------------------------------------------------------------------------


def test_c1_1_large_budget_31999_stays_on_block_drafter_zero_bypass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """budget_tokens=31999 must NOT bypass DFlash2 to MTP; zero steered steps."""
    spec = _make_spec(block_size=8, window=64)
    drafter_rt = _CpuDrafterRuntime(spec, preferred_token=5)
    created_adapters: list[_DeterministicThinkingAdapter] = []

    def _scripted(gen_idx: int) -> int:
        if gen_idx < 12:
            return 5  # 12 thinking tokens (< 31999)
        if gen_idx == 12:
            return THINK_CLOSE
        if gen_idx < 25:
            return 7  # visible answer
        return EOS_TOKEN

    def _make_adapter(rt: Any, **kwargs: Any) -> _DeterministicThinkingAdapter:
        ad = _DeterministicThinkingAdapter(
            rt,
            tap_layers=kwargs["tap_layers"],
            block_size=kwargs["block_size"],
            scripted_target=_scripted,
        )
        created_adapters.append(ad)
        return ad

    monkeypatch.setattr(sl, "BlockDraftTargetAdapter", _make_adapter)
    monkeypatch.setattr(
        "mtplx.block_draft.resolve_block_drafter_path", lambda _p: Path("/fake/bd")
    )
    monkeypatch.setattr(
        "mtplx.block_draft.load_or_cached_block_drafter", lambda _rt, _p: drafter_rt
    )

    rt = SimpleNamespace(
        model_path=Path("/fake/qwen4"),
        mtp_enabled=True,
        tokenizer=None,
        backend_id="qwen4_moe",
    )
    guard_cfg = ThinkingGuardConfig(
        enabled=True,
        think_open_token=THINK_OPEN,
        think_close_token=THINK_CLOSE,
        budget_tokens=31999,
        forced_close_ids=(*BRIDGE, THINK_CLOSE),
        starts_in_think=True,
        reentry_ban_tokens=64,
    )
    bypass: dict[str, str] = {}
    out = gen._maybe_generate_block_draft(
        rt,  # type: ignore[arg-type]
        [2, 3, 4, 5],
        mode="mtp",
        max_tokens=40,
        sampler=SamplerConfig(temperature=0.0),
        seed=0,
        stop_token_ids={EOS_TOKEN},
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        smode_session=None,
        constraint=None,
        first_token_logprobs_top_k=None,
        thinking_guard=guard_cfg,
        speculation_mode="block-drafter",
        bypass_out=bypass,
    )
    assert out is not None
    assert bypass == {}
    assert out.stats.executed_speculation_mode == "block-drafter"
    assert out.stats.decline_counters == {}
    assert out.stats.thinking_guard["budget_tokens"] == 31999
    assert out.stats.thinking_guard["engaged"] is None
    assert out.stats.thinking_guard["forced_emitted"] == 0
    assert out.stats.thinking_guard["natural_closes"] == 1
    assert out.stats.thinking_guard["think_tokens"] == 12
    assert created_adapters[0].steered_steps == 0
    assert created_adapters[0].verify_rounds > 0


@pytest.mark.parametrize("budget", [64, 256])
@pytest.mark.parametrize("use_fused", [False, True])
def test_c1_1_forced_budgets_exact_cutoff_zero_overrun_inside_8tok_block(
    monkeypatch: pytest.MonkeyPatch,
    budget: int,
    use_fused: bool,
) -> None:
    """Forced budgets (64 and 256) with 8-token DFlash2 blocks land </think>
    at the EXACT budget with ZERO overrun, enforce re-entry ban, and resume
    block drafting once dormant."""
    spec = _make_spec(block_size=8, window=512)
    drafter_rt = _CpuDrafterRuntime(spec, preferred_token=5)
    created_adapters: list[_DeterministicThinkingAdapter] = []

    def _make_adapter(rt: Any, **kwargs: Any) -> _DeterministicThinkingAdapter:
        ad = _DeterministicThinkingAdapter(
            rt,
            tap_layers=kwargs["tap_layers"],
            block_size=kwargs["block_size"],
            scripted_target=5,  # model keeps thinking forever unless guard closes it
            reopen_after_close=True,  # tries to emit THINK_OPEN right after </think>
            enable_fused=use_fused,
        )
        created_adapters.append(ad)
        return ad

    monkeypatch.setattr(sl, "BlockDraftTargetAdapter", _make_adapter)
    monkeypatch.setattr(sl, "_env_flag", lambda name, default=True: True)
    if use_fused:
        # Allow can_fused_round under our pure-CPU test fixture by stubbing GPU check.
        monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)

    guard_cfg = ThinkingGuardConfig(
        enabled=True,
        think_open_token=THINK_OPEN,
        think_close_token=THINK_CLOSE,
        budget_tokens=budget,
        forced_close_ids=(*BRIDGE, THINK_CLOSE),
        starts_in_think=True,
        reentry_ban_tokens=6,
    )
    streamed: list[int] = []
    final_sink: dict[str, Any] = {}
    rt = SimpleNamespace(tokenizer=None)
    prompt = [2, 3, 4, 5, 6]
    max_toks = budget + len(BRIDGE) + 1 + 24

    res = sl.generate_block_draft(
        rt,
        prompt,
        drafter_rt=drafter_rt,  # type: ignore[arg-type]
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=max_toks,
        seed=0,
        stop_token_ids={EOS_TOKEN},
        token_callback=lambda chunk: streamed.extend(chunk),
        capture_final_state=True,
        final_state_out=final_sink,
        thinking_guard=guard_cfg,
    )

    ad = created_adapters[0]
    # 1. Exact budget cutoff: ZERO overrun! Bridge + </think> start at index == budget.
    assert res.tokens[:budget] == [5] * budget
    expected_close_seq = [*BRIDGE, THINK_CLOSE]
    assert res.tokens[budget : budget + len(expected_close_seq)] == expected_close_seq
    close_idx = res.tokens.index(THINK_CLOSE)
    assert close_idx == budget + len(BRIDGE)
    # 2. Streamed tokens match committed tokens exactly (no leaked overrun tokens).
    assert streamed == res.tokens
    # 3. Re-entry ban blocked THINK_OPEN during the 6-token post-close window!
    post_close = res.tokens[close_idx + 1 : close_idx + 1 + 6]
    assert THINK_OPEN not in post_close
    # 4. Guard summary reports exact engagement, forced emission, and dormancy.
    tg = res.extra["thinking_guard"]
    assert tg["engaged"] == "budget"
    assert tg["forced_emitted"] == len(expected_close_seq)
    assert tg["closed_at"] == close_idx + 1
    assert tg["dormant"] is True
    assert tg["reentry_banned_positions"] >= 6
    # 5. Block drafting ran BOTH before budget AND resumed after dormancy!
    if use_fused:
        assert ad.fused_rounds >= 2
    else:
        assert ad.verify_rounds >= 2
    # 6. Target adapter length & captured final ring stay 100% synchronized!
    assert "ring" in final_sink
    assert final_sink["ring"].end == len(prompt) + len(res.tokens)
    assert ad.length == len(prompt) + len(res.tokens)


def test_c1_1_sampled_t1_forced_budget_64_zero_overrun(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify sampled (T=1.0, top_p=0.95, top_k=20) mode also hits exact budget=64."""
    spec = _make_spec(block_size=8, window=256)
    drafter_rt = _CpuDrafterRuntime(spec, preferred_token=5)

    def _make_adapter(rt: Any, **kwargs: Any) -> _DeterministicThinkingAdapter:
        return _DeterministicThinkingAdapter(
            rt,
            tap_layers=kwargs["tap_layers"],
            block_size=kwargs["block_size"],
            scripted_target=5,
            reopen_after_close=True,
        )

    monkeypatch.setattr(sl, "BlockDraftTargetAdapter", _make_adapter)
    guard_cfg = ThinkingGuardConfig(
        enabled=True,
        think_open_token=THINK_OPEN,
        think_close_token=THINK_CLOSE,
        budget_tokens=64,
        forced_close_ids=(THINK_CLOSE,),
        starts_in_think=True,
        reentry_ban_tokens=4,
    )
    res = sl.generate_block_draft(
        SimpleNamespace(tokenizer=None),
        [2, 3, 4],
        drafter_rt=drafter_rt,  # type: ignore[arg-type]
        sampler=Sampler(temperature=1.0, top_p=0.95, top_k=20),
        max_tokens=80,
        seed=42,
        stop_token_ids={EOS_TOKEN},
        thinking_guard=guard_cfg,
    )
    assert res.tokens[:64] == [5] * 64
    assert res.tokens[64] == THINK_CLOSE
    assert THINK_OPEN not in res.tokens[65:69]
    assert res.extra["thinking_guard"]["think_tokens"] == 64
    assert res.extra["thinking_guard"]["engaged"] == "budget"
    assert res.extra["thinking_guard"]["dormant"] is True


# ---------------------------------------------------------------------------
# C1.2: v3_dense_mlp.py removes explicit mx.contiguous() buffer-slack copies
# ---------------------------------------------------------------------------


def test_c1_2_v3_dense_mlp_has_no_explicit_mx_contiguous_calls() -> None:
    """dense_gate_up_swiglu and dense_down_residual must not call mx.contiguous()."""
    path = Path(__file__).resolve().parents[1] / "mtplx" / "kernels" / "v3_dense_mlp.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    contiguous_calls: list[int] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "contiguous"
        ):
            contiguous_calls.append(node.lineno)
    assert contiguous_calls == [], f"Unexpected mx.contiguous() calls at lines {contiguous_calls}"


# ---------------------------------------------------------------------------
# C1.3: T>0 Native MTP Draft (5120 dim, M1 704 cap, counters, launch_cuts)
# ---------------------------------------------------------------------------


def test_c1_3_draft_step_and_input_norms_accept_5120_and_respect_m1_704_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """5120 hidden dim (Qwen 3.8 27B) is admitted and M1 704-thread cap is enforced."""
    for hidden_size in (2048, 2560, 4096, 5120):
        norm_e = nn.RMSNorm(hidden_size)
        norm_h = nn.RMSNorm(hidden_size)
        norm_q = nn.RMSNorm(256)
        norm_k = nn.RMSNorm(256)
        for n in (norm_e, norm_h, norm_q, norm_k):
            n.weight = n.weight.astype(mx.bfloat16)
        attn = SimpleNamespace(
            q_norm=norm_q,
            k_norm=norm_k,
            num_key_value_heads=4,
            num_attention_heads=16,
            head_dim=256,
            q_proj=SimpleNamespace(weight=mx.zeros((16 * 512, hidden_size), dtype=mx.bfloat16)),
            rope=nn.RoPE(64),
        )
        layer = SimpleNamespace(is_linear=False, self_attn=attn)
        mtp = SimpleNamespace(
            layers=[layer],
            pre_fc_norm_embedding=norm_e,
            pre_fc_norm_hidden=norm_h,
        )
        text = SimpleNamespace(mtp=mtp)
        geom = draft_step._geometry(text)
        assert geom == (mx.bfloat16, hidden_size, 4, 256), f"rejected hidden_size={hidden_size}"

    # Verify M1 704-thread cap and M2-M5 1024-thread cap in draft_input_norms
    monkeypatch.setattr(draft_input_norms, "device_threadgroup_cap", lambda: 704)
    threads_m1, strips_m1 = draft_input_norms._wide_threads_and_strips(5120)
    assert threads_m1 <= 704 and threads_m1 % 32 == 0
    assert 4 * threads_m1 * strips_m1 >= 5120

    monkeypatch.setattr(draft_input_norms, "device_threadgroup_cap", lambda: 1024)
    threads_m5, strips_m5 = draft_input_norms._wide_threads_and_strips(5120)
    assert threads_m5 == 1024 and strips_m5 == 2
    assert 4 * threads_m5 * strips_m5 >= 5120


def test_c1_3_launch_cuts_toggle_and_default_on_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """exact_draft_step & exact_proposal_chain ship ON in DEFAULT_ON and remain
    cleanly toggleable off via MTPLX_QWEN4_LAUNCH_CUTS without altering target verify cuts."""
    launch_cuts.load_all()
    assert "exact_draft_step" in launch_cuts.DEFAULT_ON
    assert "exact_proposal_chain" in launch_cuts.DEFAULT_ON
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    assert launch_cuts.requested("exact_draft_step") is True
    assert launch_cuts.requested("exact_proposal_chain") is True
    assert launch_cuts.requested("expert_block") is True
    # Target-verify cuts remain untouched (not forced on by draft cuts).
    assert launch_cuts.requested("verify_qk_norm") is False
    assert launch_cuts.requested("residual_norm") is False
    # Explicit rollback switches disable both cleanly.
    monkeypatch.setenv(launch_cuts.ENV, "a,-exact_draft_step,-exact_proposal_chain")
    assert launch_cuts.requested("exact_draft_step") is False
    assert launch_cuts.requested("exact_proposal_chain") is False
    monkeypatch.setenv(launch_cuts.ENV, "0")
    assert launch_cuts.requested("exact_draft_step") is False
    assert launch_cuts.requested("exact_proposal_chain") is False


def test_c1_3_generation_wires_exact_proposal_chain_native_counters() -> None:
    """Verify mtplx/generation.py wires _mtplx_native_draft_site native_calls
    into _draft_native_rounds so native exact_proposal_chain does not report
    sampled_chain_eager."""
    src = inspect.getsource(gen.generate_mtpk)
    assert "_qwen35_draft_site_native_calls" in src
    assert "_sc_used_exact_chain and _sc_exact_chain_native and not _sc_cut" in src
    assert "exact_proposal_chain_non_native" in src
    assert "_sc_exact_step_native_calls >= _sc_issued" in src


# ---------------------------------------------------------------------------
# C1.5: DFlash2 Ring Persistence (RAM / Near-Prefix / SSD Codec) & Concurrency Gate
# ---------------------------------------------------------------------------


def test_c1_5_ring_pack_restore_wraparound_near_prefix_and_ssd_codec(
    tmp_path: Path,
) -> None:
    """Pack + SSD codec round-trip + restore preserves exact circular K/V rows
    across wraparound, capacity/headroom change, and causal near-prefix trim."""
    spec = _make_spec(block_size=8, num_layers=2, num_kv_heads=2, head_dim=4, window=32)
    drafter_rt = _CpuDrafterRuntime(spec)
    ring = drafter_rt.new_ring(headroom=0)  # capacity = 32
    # Observe 50 positions so circular buffer wraps around [18..50).
    taps = mx.ones((50, spec.hidden_size), dtype=mx.float32)
    drafter_rt.observe(ring, taps, position=0)
    assert ring.start == 18 and ring.end == 50 and ring.held == 32

    packed = sl.pack_block_draft_ring_snapshot(ring)
    assert packed is not None
    assert packed["start"] == 18 and packed["end"] == 50
    assert tuple(packed["keys"][0].shape) == (1, 2, 32, 4)

    # Bounded byte cap enforcement: refuses oversized snapshots cleanly.
    assert sl.pack_block_draft_ring_snapshot(ring, max_bytes=16) is None

    # Full SSD codec round-trip through boundary_aux_state (real codec.py!).
    encoded = cache_codec.encode_payload(
        cache_snapshot=CacheSnapshot(states=(), meta_states=()),
        logits=mx.zeros((1, 4), dtype=mx.float32),
        hidden=None,
        mtp_history_snapshot=None,
        boundary_aux_state={50: {sl.BLOCK_DRAFT_RING_AUX_KEY: packed}},
    )
    decoded = cache_codec.decode_payload(
        encoded.spec, lambda rel: encoded.tensors[rel]
    )
    fake_entry = SimpleNamespace(
        prefix_len=50,
        boundary_aux_state=decoded.boundary_aux_state,
    )

    # 1. Exact SSD restore into DIFFERENT capacity (headroom=8 -> capacity=40).
    extracted_exact = sl.extract_ring_snapshot_from_entry(fake_entry, 50)
    assert extracted_exact is not None
    restored_40 = sl.restore_block_draft_ring_snapshot(
        extracted_exact, drafter_rt, expected_end=50, headroom=8
    )
    assert restored_40 is not None
    assert restored_40.capacity == 40
    assert restored_40.start == 18 and restored_40.end == 50
    for pos in range(18, 50):
        slot = pos % 40
        got_k = float(restored_40.keys[0][0, 0, slot, 0].item())
        got_v = float(restored_40.values[0][0, 0, slot, 0].item())
        assert got_k == pytest.approx(float(pos + 1))
        assert got_v == pytest.approx(float(-(pos + 1)))

    # 2. Causal near-prefix restore at pos=42 (18 < 42 < 50): exact [18..42)!
    extracted_near = sl.extract_ring_snapshot_from_entry(fake_entry, 42)
    assert extracted_near is not None
    restored_near = sl.restore_block_draft_ring_snapshot(
        extracted_near, drafter_rt, expected_end=42, headroom=8
    )
    assert restored_near is not None
    assert restored_near.start == 18 and restored_near.end == 42
    for pos in range(18, 42):
        slot = pos % 40
        assert float(restored_near.keys[0][0, 0, slot, 0].item()) == pytest.approx(
            float(pos + 1)
        )


def test_c1_5_session_bank_attach_boundary_aux_budget_and_openai_final_values() -> None:
    """SessionBank.attach_boundary_aux enforces budget + updates nbytes, and
    _generation_final_bank_values carries final_block_draft_ring into boundary_aux_state."""
    bank = SessionBank(max_entries=4, max_bytes=4 * 1024 * 1024)
    rt = SimpleNamespace(model_path="/fake/m", mtp_enabled=True)
    entry = bank.put(
        runtime=rt,  # type: ignore[arg-type]
        token_ids=[1, 2, 3, 4],
        cache=[],
        logits=mx.zeros((1, 4), dtype=mx.float32),
        hidden=None,
    )
    assert entry is not None
    before_bytes = entry.nbytes
    payload = {
        "version": 1,
        "start": 0,
        "end": 4,
        "keys": [mx.ones((1, 2, 4, 4), dtype=mx.float32)],
        "values": [mx.ones((1, 2, 4, 4), dtype=mx.float32)],
    }
    assert bank.attach_boundary_aux(entry, 4, sl.BLOCK_DRAFT_RING_AUX_KEY, payload) is True
    assert entry.nbytes > before_bytes
    assert sl.extract_ring_snapshot_from_entry(entry, 4) is not None

    # Refuses attachment that would exceed bank.max_bytes (zero OOM risk).
    tiny_bank = SessionBank(max_entries=4, max_bytes=128)
    tiny_entry = tiny_bank.put(
        runtime=rt,  # type: ignore[arg-type]
        token_ids=[1, 2, 3, 4],
        cache=[],
        logits=mx.zeros((1, 1), dtype=mx.float32),
        hidden=None,
    )
    assert tiny_entry is not None
    assert (
        tiny_bank.attach_boundary_aux(
            tiny_entry, 4, sl.BLOCK_DRAFT_RING_AUX_KEY, payload
        )
        is False
    )

    # _generation_final_bank_values persists final_block_draft_ring on postcommit.
    fs = gen.GenerationFinalState(
        final_trunk_cache=[],
        final_logits=mx.zeros((1, 4), dtype=mx.float32),
        final_hidden=None,
        final_committed_mtp_cache=None,
        generated_token_ids=(5, 6),
        safe_to_commit=True,
        finish_reason="stop",
        final_block_draft_ring={
            "version": 1,
            "start": 0,
            "end": 6,
            "keys": [mx.ones((1, 2, 6, 4), dtype=mx.float32)],
            "values": [mx.ones((1, 2, 6, 4), dtype=mx.float32)],
        },
    )
    fake_state = SimpleNamespace(runtime=SimpleNamespace(backend_id="qwen4_moe"))
    vals = openai_mod._generation_final_bank_values(
        fake_state,  # type: ignore[arg-type]
        fs,
        prompt_ids=[1, 2, 3, 4],
        final_token_ids=[1, 2, 3, 4, 5, 6],
    )
    assert 6 in vals["boundary_aux_state"]
    assert sl.BLOCK_DRAFT_RING_AUX_KEY in vals["boundary_aux_state"][6]


def test_c1_5_concurrency_gate_protects_main_dflash2_from_background_aux(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Background aux calls (title gen, background_request=True) must never
    demote an active/overlapping foreground DFlash2 turn into V3 batched MTP."""
    monkeypatch.setenv("MTPLX_QWEN4_COHORT_WAIT_MS", "5")
    gate = openai_mod._Qwen4ConcurrencyGate()
    adapter = SimpleNamespace(
        max_lanes=4,
        scheduler=SimpleNamespace(has_pending_work=lambda: False),
    )
    # 1. Active background_request (HTTP active=2, dashboard=2, active_background=1):
    # foreground request MUST stay on solo DFlash2 (enter_if_concurrent == False).
    state_bg = SimpleNamespace(
        _http_active_generation_requests=2,
        dashboard=SimpleNamespace(in_flight=SimpleNamespace(count=lambda: 2)),
    )
    assert gate.enter_if_concurrent(state_bg, adapter, {"background_request": True}) is False
    gate.enter_background()
    try:
        assert gate.active_solo == 0
        assert gate.active_background == 1
        assert gate.enter_if_concurrent(state_bg, adapter, {}) is False
        assert gate.active_v3 == 0
    finally:
        gate.leave_background()
    assert gate.active_background == 0

    # 2. Transient CPU-fast-path opencode_title (HTTP count drops 2 -> 1 in 1 ms):
    # foreground request waits briefly and stays on solo DFlash2!
    state_transient = SimpleNamespace(_http_active_generation_requests=2)

    def _finish_title() -> None:
        time.sleep(0.001)
        state_transient._http_active_generation_requests = 1

    t = threading.Thread(target=_finish_title)
    t.start()
    try:
        assert gate.enter_if_concurrent(state_transient, adapter, {}) is False
    finally:
        t.join(timeout=1.0)

    # 3. Genuine 2-foreground concurrency (persistent HTTP active=2, bg=0) STILL enters V3!
    state_real_2 = SimpleNamespace(_http_active_generation_requests=2)
    assert gate.enter_if_concurrent(state_real_2, adapter, {}) is True
    assert gate.active_v3 == 1
    gate.leave_v3()
    assert gate.active_v3 == 0


def test_c1_2_verify_kernels_and_nax_verify_omit_explicit_contiguous() -> None:
    """verify_kernels.py and nax_verify.py must not emit explicit mx.contiguous()
    calls before custom Metal kernels (causes ReplaySite signature_unstable on
    recycled Metal buffers with >16 KiB trailing slack)."""
    for rel in ("mtplx/verify_kernels.py", "mtplx/nax_verify.py"):
        src = (Path(__file__).resolve().parents[1] / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        contiguous_calls: list[int] = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "contiguous"
            ):
                contiguous_calls.append(node.lineno)
        assert contiguous_calls == [], f"{rel} still has mx.contiguous at lines {contiguous_calls}"


def test_c1_3_dense_verify_cut_admits_exact_draft_and_post_head_bind(
    monkeypatch: pytest.MonkeyPatch,
    _force_cpu_device: Any,
) -> None:
    """Dense QWEN3_5 verify_cut admission must include exact_draft_step &
    exact_proposal_chain, and bind_after_head_install must bind after the MTP
    head attaches on hybrid runtimes."""
    from mtplx.kernels import verify_cut

    src = inspect.getsource(verify_cut.install_hybrid)
    assert '"exact_draft_step"' in src
    assert '"exact_proposal_chain"' in src

    prog_src = inspect.getsource(draft_step.program)
    assert "_mtplx_dense_mlp" in prog_src

    # bind() before text.mtp attaches must not prematurely decline;
    # bind_after_head_install() binds once text.mtp is attached.
    installed_calls: list[Any] = []
    monkeypatch.setattr(draft_step, "install", lambda rt, proofs: (
        installed_calls.append((rt, proofs)),
        setattr(rt, "_mtplx_exact_draft", "bound_step"),
    ))
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    launch_cuts.reset_for_tests()

    text_without_mtp = SimpleNamespace()
    rt = SimpleNamespace(
        mtp_enabled=True,
        dense_verify_default=True,
        routed_moe_lane=False,
        model=SimpleNamespace(language_model=text_without_mtp),
        kernel_proofs=SimpleNamespace(),
    )
    hybrid = SimpleNamespace(runtime=rt, text=text_without_mtp, proofs=rt.kernel_proofs)
    draft_step.bind(hybrid)
    assert installed_calls == []
    assert getattr(rt, "_mtplx_exact_draft", None) is None

    # Attach MTP head: CPU default device refuses admission cleanly.
    text_without_mtp.mtp = SimpleNamespace(layers=[SimpleNamespace()])
    assert draft_step.bind_after_head_install(rt) is False
    assert installed_calls == []

    try:
        if _force_cpu_device == mx.gpu and mx.metal.is_available():
            mx.set_default_device(_force_cpu_device)
            for off_switch in ("0", f"a,-{draft_step.CUT}"):
                monkeypatch.setenv(launch_cuts.ENV, off_switch)
                assert draft_step.bind_after_head_install(rt) is False
                assert installed_calls == []
            monkeypatch.delenv(launch_cuts.ENV, raising=False)
            assert draft_step.bind_after_head_install(rt) is True
            assert len(installed_calls) == 1
            assert getattr(rt, "_mtplx_exact_draft", None) == "bound_step"
            # Idempotent once bound.
            assert draft_step.bind_after_head_install(rt) is True
            assert len(installed_calls) == 1
        else:
            assert launch_cuts.serves(draft_step.CUT) is False
            assert launch_cuts.requested(draft_step.CUT) is True
            monkeypatch.setenv(launch_cuts.ENV, f"a,-{draft_step.CUT}")
            assert launch_cuts.requested(draft_step.CUT) is False
            rt._mtplx_exact_draft = "bound_step"
            assert draft_step.bind_after_head_install(rt) is True
            assert installed_calls == []
    finally:
        mx.set_default_device(mx.cpu)
        launch_cuts.reset_for_tests()
