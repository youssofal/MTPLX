"""CPU-only unit tests for Wave 1 N3 hooks (pre-stop repair, full SSD restore, reverse stutter).

Covers all three Wave 1 N3 deliverables with zero model loads and zero GPU work:
1. Stop-token-safe pre-stop boundary capture & exact live handover verification
   (block drafter, AR, MTP-k, circular ring oldest-row recovery, fail-closed rejection).
2. Exact-vs-near RAM-vs-SSD complete-prefix selection BEFORE lease consumption
   (including the recorded 314,988 -> 339,455 and 228,995 -> 283,364 shapes,
   shorter-RAM fallback, and invalid/partial payload rejection).
3. Reverse-direction prefill stutter cooperation via ``owner_prefill_spans`` /
   ``peer_prefill_limit`` / ``peer_prefill_yield`` while keeping uncontended
   ``B=1`` solo prefill 100% untouched.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import mtplx.block_draft as bd_pkg
import mtplx.block_draft.serve_loop as serve_loop
import mtplx.generation as gen
import mtplx.ple_prefill_lookahead as ple_la_mod
from mtplx.batching.v3_scheduler import RoundContext, round_context_scope
from mtplx.block_draft.runtime import StaticContextRing
from mtplx.block_draft.serve_loop import (
    BlockDraftTargetAdapter,
    _capture_ring_pre_stop_evicted_row,
    derive_pre_stop_ring_snapshot,
    pack_block_draft_ring_snapshot,
)
from mtplx.cache_state import CacheSnapshot, snapshot_cache, snapshot_untrimmable_cache
from mtplx.models.qwen4_exp import QSACache
from mtplx.sampling import SamplerConfig
from mtplx.session_bank import SessionBank, SessionBankEntry, SessionBankRestore


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# Synthetic deterministic hybrid (attention KV + stateful recurrent) fixtures
# ---------------------------------------------------------------------------


class _SyntheticKVLayer:
    """Minimal trimmable KV cache whose rows record exact token IDs forwarded."""

    def __init__(self, max_len: int = 256, dim: int = 8) -> None:
        self.keys = mx.zeros((1, 1, max_len, dim), dtype=mx.float32)
        self.values = mx.zeros((1, 1, max_len, dim), dtype=mx.float32)
        self.offset = 0
        self.dim = dim
        self.step = max_len

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(max(0, int(n)), self.offset)
        self.offset -= n
        return n

    def append_tokens(self, token_ids: list[int]) -> None:
        if not token_ids:
            return
        vals = mx.array(
            [[[[float(t) + 0.1 * d for d in range(self.dim)] for t in token_ids]]],
            dtype=mx.float32,
        )
        start = self.offset
        end = start + len(token_ids)
        if end > int(self.keys.shape[2]):
            new_cap = max(end + 32, int(self.keys.shape[2]) * 2)
            new_k = mx.zeros((1, 1, new_cap, self.dim), dtype=mx.float32)
            new_v = mx.zeros((1, 1, new_cap, self.dim), dtype=mx.float32)
            copy_n = min(start, int(self.keys.shape[2]))
            if copy_n > 0:
                new_k[:, :, :copy_n, :] = self.keys[:, :, :copy_n, :]
                new_v[:, :, :copy_n, :] = self.values[:, :, :copy_n, :]
            self.keys = new_k
            self.values = new_v
        self.keys[:, :, start:end, :] = vals
        self.values[:, :, start:end, :] = vals * 2.0
        self.offset = end

    @property
    def state(self):
        return (self.keys[:, :, : self.offset, :], self.values[:, :, : self.offset, :])

    @state.setter
    def state(self, value) -> None:
        k, v = value
        n = int(k.shape[2])
        if n > int(self.keys.shape[2]):
            cap = max(n + 32, int(self.keys.shape[2]) * 2)
            self.keys = mx.zeros((1, 1, cap, self.dim), dtype=mx.float32)
            self.values = mx.zeros((1, 1, cap, self.dim), dtype=mx.float32)
        if n > 0:
            self.keys[:, :, :n, :] = k
            self.values[:, :, :n, :] = v
        self.offset = n


class _SyntheticRecurrentLayer:
    """Untrimmable recurrent layer whose state depends strictly on every token."""

    def __init__(self, dim: int = 8) -> None:
        self._state = [
            mx.zeros((1, dim), dtype=mx.float32),
            mx.zeros((1, dim), dtype=mx.float32),
        ]
        self.dim = dim

    def is_trimmable(self) -> bool:
        return False

    def step_tokens(self, token_ids: list[int]) -> mx.array:
        s0, s1 = self._state[0], self._state[1]
        for tok in token_ids:
            tv = float(int(tok))
            # Non-commutative nonlinear update so ANY 1-token-ahead stop leak
            # visibly alters every subsequent state & logit.
            s0 = s0 * 0.73 + mx.full((1, self.dim), tv * 0.19 + 0.05, dtype=mx.float32)
            s1 = s1 * 0.61 + s0 * 0.29 + mx.full((1, self.dim), (tv % 17) * 0.11, dtype=mx.float32)
        self._state = [s0, s1]
        return s1

    @property
    def state(self):
        return self._state

    @state.setter
    def state(self, value) -> None:
        self._state = [mx.array(x) for x in value]


class _SyntheticHybridRuntime:
    """CPU-only hybrid runtime whose logits depend on BOTH KV offset and recurrent state."""

    def __init__(
        self,
        *,
        vocab_size: int = 128,
        hidden_size: int = 8,
        forced_tokens: list[int] | None = None,
        decode_start_offset: int = 0,
        stop_token_id: int = 99,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.forced_tokens = list(forced_tokens or [])
        self.decode_start_offset = int(decode_start_offset)
        self._decode_step = 0
        self.model_path = "/fake/hybrid-cpu"
        self.backend_id = "qwen4"
        self.mtp_enabled = True
        self.qwen4_fixed_m4_compiled_verify = False
        self.one_copy_store = False
        self.diagnostic_counters: dict[str, int] = {}
        self.contract = SimpleNamespace(
            base_hidden_variant="post_norm",
            mtp_hidden_variant="post_norm",
        )
        self.tokenizer = SimpleNamespace(
            eos_token_id=stop_token_id,
            eos_token_ids={stop_token_id},
            pad_token_id=None,
            decode=lambda toks: " ".join(str(t) for t in toks),
        )
        self.model = SimpleNamespace(
            args=SimpleNamespace(vocab_size=vocab_size, hidden_size=hidden_size)
        )
        self.forward_calls: list[list[int]] = []

    def make_cache(self) -> list[Any]:
        return [_SyntheticKVLayer(dim=self.hidden_size), _SyntheticRecurrentLayer(dim=self.hidden_size)]

    def make_mtp_cache(self) -> list[Any]:
        return [_SyntheticKVLayer(dim=self.hidden_size)]

    def forward_ar(
        self,
        input_ids: mx.array,
        *,
        cache: list[Any],
        return_hidden: bool = False,
        hidden_variant: str | None = None,
        emit_logits: bool = True,
        logits_keep: int | None = None,
        input_embeddings: Any = None,
    ):
        toks = [int(t) for t in input_ids.reshape(-1).tolist()]
        self.forward_calls.append(toks)
        kv, rec = cache[0], cache[1]
        kv.append_tokens(toks)
        rec_out = rec.step_tokens(toks)  # [1, dim]
        seq_len = len(toks)
        if not emit_logits:
            hidden = mx.broadcast_to(rec_out[:, None, :], (1, seq_len, self.hidden_size))
            return (None, hidden) if return_hidden else None

        # Build deterministic logits that reflect exact KV offset + recurrent state.
        base = float(rec_out[0, 0].item()) + 0.01 * float(kv.offset)
        row = mx.arange(self.vocab_size, dtype=mx.float32) * 1e-4 + base
        if kv.offset >= self.decode_start_offset and self._decode_step < len(self.forced_tokens):
            chosen = self.forced_tokens[self._decode_step]
            self._decode_step += 1
            one_hot = (mx.arange(self.vocab_size, dtype=mx.int32) == chosen).astype(mx.float32) * 50.0
            row = row + one_hot
        keep_n = 1 if logits_keep == 1 else seq_len
        logits = mx.broadcast_to(row[None, None, :], (1, keep_n, self.vocab_size))
        if return_hidden:
            hidden = mx.broadcast_to(rec_out[:, None, :], (1, seq_len, self.hidden_size))
            return logits, hidden
        return logits


class _SyntheticBlockDraftTextModel:
    """Minimal TextModel for exercising BlockDraftTargetAdapter.demote_final_cache & prefill."""

    def __init__(self, *, vocab_size: int = 128, hidden_size: int = 8) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.args = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=2,
            eos_id=99,
        )
        self.model = SimpleNamespace(
            embed_tokens=nn.Embedding(vocab_size, hidden_size),
            layers=[SimpleNamespace(), SimpleNamespace()],
            args=self.args,
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.forward_chunks: list[list[int]] = []

    def __call__(
        self,
        chunk_ids: mx.array,
        cache: list[Any],
        input_embeddings: Any = None,
        taps: dict[Any, Any] | None = None,
    ) -> mx.array:
        toks = [int(t) for t in chunk_ids.reshape(-1).tolist()]
        self.forward_chunks.append(toks)
        kv, rec = cache[0], cache[1]
        kv.append_tokens(toks)
        # Step token-by-token so taps carry exact per-position recurrent state.
        rows = []
        for tok in toks:
            rec_out = rec.step_tokens([tok])
            rows.append(rec_out[:, None, :])
        h = mx.concatenate(rows, axis=1)  # [1, T, dim]
        if taps is not None:
            for layer_idx in list(taps.keys()):
                if isinstance(layer_idx, int):
                    taps[layer_idx] = h
        # Deterministic logits reflecting exact recurrent state + KV offset.
        off_bias = mx.full((1, h.shape[1], self.vocab_size), 0.01 * float(kv.offset), dtype=mx.float32)
        proj = mx.matmul(h, mx.ones((self.hidden_size, self.vocab_size), dtype=mx.float32))
        return proj + off_bias


def _make_qsa_cache_at(offset: int, *, capacity: int = 32, ratio: int = 4) -> list[Any]:
    qsa = QSACache(ratio)
    qsa.kv.step = 4
    qsa.kv.keys = mx.zeros((1, 1, capacity, 8), dtype=mx.bfloat16)
    qsa.kv.values = mx.zeros((1, 1, capacity, 8), dtype=mx.bfloat16)
    qsa.kv.offset = int(offset)
    qsa.raw_keys = mx.zeros((1, capacity, 8), dtype=mx.bfloat16)
    qsa.pooled = mx.zeros((1, max(1, capacity // ratio), 8), dtype=mx.bfloat16)
    qsa.pooled_len = int(offset) // ratio
    mx.eval(qsa.kv.keys, qsa.kv.values, qsa.raw_keys, qsa.pooled)
    rec = _SyntheticRecurrentLayer(dim=8)
    rec.step_tokens([int(offset % 97) + 1])
    return [qsa, rec]


# ===========================================================================
# GROUP A: Deliverable 1 - Stop-Token-Safe Pre-Stop State Retention & Handover
# ===========================================================================


def test_block_draft_terminal_stop_captures_pre_stop_and_rewinds_bit_identically():
    """Terminal stop token forwarded at demote_final_cache must preserve exact
    pre-stop recurrent state (zero KV copy) and rewind bit-identically on repair."""
    text_model = _SyntheticBlockDraftTextModel(vocab_size=128, hidden_size=8)
    rt = SimpleNamespace(
        model=text_model,
        model_path="/fake/qwen4",
        backend_id="qwen4",
        qwen4_fixed_m4_compiled_verify=False,
        one_copy_store=False,
    )
    adapter = BlockDraftTargetAdapter.__new__(BlockDraftTargetAdapter)
    adapter.rt = rt
    adapter.text_model = text_model
    adapter.inner = text_model.model
    adapter.tap_layers = (0,)
    adapter.hidden_size = 8
    adapter.tap_capture_mode = "hidden"
    adapter.smode_session = None
    adapter.vision_splice = None
    adapter._qsa_trim_entries = []
    adapter._ple_host_hist = None
    adapter._has_ssd_ple = False
    adapter._pending_verify_finalize = None
    adapter.finalize_pending_verify = lambda: None
    adapter.flush_deferred_gdn = lambda: None
    adapter._invalidate_layout_caches = lambda: None
    adapter._advance_ple_host_hist = lambda toks: None
    adapter._vision_scope_factory = lambda: contextlib.nullcontext()
    adapter._tap_rows = lambda arr, layer_idx: arr

    # Simulate Pass 1 having processed [1, 2, 3, 4], about to forward stop token 99.
    cache = [_SyntheticKVLayer(dim=8), _SyntheticRecurrentLayer(dim=8)]
    text_model(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache)
    adapter.cache = cache
    adapter.length = 4

    kv_keys_before = cache[0].keys
    rec_pre_stop_expected = [mx.array(x) for x in cache[1].state]

    pre_stop_sink: dict[str, Any] = {}
    demoted, tail_logits, last_tap = adapter.demote_final_cache(
        last_token=99, pre_stop_out=pre_stop_sink
    )
    assert adapter.length == 5
    assert demoted[0].offset == 5
    assert pre_stop_sink["length"] == 4
    assert pre_stop_sink["physical_offset"] == 4
    assert pre_stop_sink["stop_token_id"] == 99
    assert pre_stop_sink["has_recurrent"] is True
    # ZERO full-history KV copy: trimmable layer slot in snapshot MUST be None!
    assert pre_stop_sink["recurrent_snapshot"].states[0] is None
    assert pre_stop_sink["recurrent_snapshot"].states[1] is not None
    # Advancing stop token 99 visibly moved the live recurrent state 1 token ahead!
    assert not np.allclose(
        np.asarray(demoted[1].state[0]), np.asarray(rec_pre_stop_expected[0])
    )

    pre_stop_state = gen.PreStopBoundaryState(
        content_token_ids=(1, 2, 3, 4),
        physical_offset=4,
        stop_token_id=99,
        has_recurrent=True,
        recurrent_snapshot=pre_stop_sink["recurrent_snapshot"],
    )
    final_state = gen.GenerationFinalState(
        final_trunk_cache=demoted,
        final_logits=tail_logits,
        final_hidden=None,
        final_committed_mtp_cache=None,
        generated_token_ids=(3, 4, 99),
        safe_to_commit=True,
        finish_reason="stop",
        captured_content_token_ids=(1, 2, 3, 4, 99),
        captured_physical_offset=5,
        terminal_stop_token_id=99,
        pre_stop_state=pre_stop_state,
    )

    # Repair strips stop token 99 and appends [70, 71, 72] (exact Astra R3 P0 shape).
    repair_prompt = [1, 2, 3, 4, 70, 71, 72]
    check = gen.check_live_state_handover_compatibility(final_state, repair_prompt)
    assert check.compatible is True
    assert check.mode == "pre_stop_rewind"
    assert check.reason == "ok_pre_stop_rewind"
    assert check.reused_tokens == 4
    assert check.captured_content_token_ids == (1, 2, 3, 4)
    # Read-only check must NOT mutate cache or final_state!
    assert demoted[0].offset == 5
    assert final_state.safe_to_commit is True

    handover, reason = gen.prepare_live_state_handover(final_state, repair_prompt)
    assert handover is not None and reason == "ok_pre_stop_rewind"
    assert handover.handover_mode == "pre_stop_rewind"
    assert handover.physical_offset == 4
    assert handover.content_token_ids == (1, 2, 3, 4)
    # Rewind must keep exact same KV buffer (zero full-history copy) and invalidate Pass 1 commit!
    assert handover.trunk_cache[0].keys is kv_keys_before
    assert handover.trunk_cache[0].offset == 4
    assert final_state.safe_to_commit is False
    np.testing.assert_allclose(
        np.asarray(handover.trunk_cache[1].state[0]),
        np.asarray(rec_pre_stop_expected[0]),
    )

    # Forward repair suffix [70, 71, 72] onto rewound live cache and compare vs cold prefill!
    repaired_logits = text_model(
        mx.array([[70, 71, 72]], dtype=mx.int32), handover.trunk_cache
    )
    cold_cache = [_SyntheticKVLayer(dim=8), _SyntheticRecurrentLayer(dim=8)]
    cold_logits = text_model(mx.array([repair_prompt], dtype=mx.int32), cold_cache)
    np.testing.assert_allclose(
        np.asarray(repaired_logits[:, -1, :]),
        np.asarray(cold_logits[:, -1, :]),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(handover.trunk_cache[1].state[1]),
        np.asarray(cold_cache[1].state[1]),
        atol=1e-6,
    )


def test_no_stop_turn_skips_pre_stop_and_hands_over_final_exact():
    """Non-stop turns (e.g. finish_reason='length') skip pre-stop snapshot and
    hand over full state directly on exact content-keyed token equality."""
    rt = _SyntheticHybridRuntime(
        forced_tokens=[3, 4], decode_start_offset=2, stop_token_id=99
    )
    out = gen.generate_ar(
        rt,
        [1, 2],
        max_tokens=2,
        sampler=SamplerConfig(temperature=0.0),
        stop_token_ids={99},
        capture_final_state=True,
    )
    fs = out.final_state
    assert fs is not None
    assert out.tokens == [3, 4]
    assert fs.finish_reason == "length"
    assert fs.terminal_stop_token_id is None
    assert fs.pre_stop_state is None
    assert fs.captured_content_token_ids == (1, 2, 3, 4)
    assert fs.captured_physical_offset == 4

    repair_prompt = [1, 2, 3, 4, 70, 71, 72]
    check = gen.check_live_state_handover_compatibility(fs, repair_prompt)
    assert check.compatible is True
    assert check.mode == "final_exact"
    assert check.reused_tokens == 4

    handover, reason = gen.prepare_live_state_handover(fs, repair_prompt)
    assert handover is not None and reason == "ok_final_exact"
    assert fs.safe_to_commit is False

    rt_pass2 = _SyntheticHybridRuntime(
        forced_tokens=[80], decode_start_offset=len(repair_prompt), stop_token_id=99
    )
    repaired_out = gen.generate_ar(
        rt_pass2,
        repair_prompt,
        max_tokens=1,
        sampler=SamplerConfig(temperature=0.0),
        stop_token_ids={99},
        capture_final_state=True,
        live_handover=handover,
    )
    # Only the 3-token suffix [70, 71, 72] was prefilled (not the 4 reused tokens)!
    assert rt_pass2.forward_calls[0] == [70, 71] or sum(len(c) for c in rt_pass2.forward_calls[:-1]) == 3

    rt_cold = _SyntheticHybridRuntime(
        forced_tokens=[80], decode_start_offset=len(repair_prompt), stop_token_id=99
    )
    cold_out = gen.generate_ar(
        rt_cold,
        repair_prompt,
        max_tokens=1,
        sampler=SamplerConfig(temperature=0.0),
        stop_token_ids={99},
        capture_final_state=True,
    )
    assert repaired_out.tokens == cold_out.tokens
    assert repaired_out.final_state is not None and cold_out.final_state is not None
    np.testing.assert_allclose(
        np.asarray(repaired_out.final_state.final_logits),
        np.asarray(cold_out.final_state.final_logits),
        atol=1e-6,
    )


def test_ar_terminal_stop_end_to_end_live_handover_matches_cold_replay():
    """End-to-end AR Pass 1 stopping on token 99 -> stripped-stop Pass 2 handover
    must match cold prefill bit-for-bit on a hybrid recurrent+KV model."""
    rt1 = _SyntheticHybridRuntime(
        forced_tokens=[3, 4, 99], decode_start_offset=2, stop_token_id=99
    )
    out1 = gen.generate_ar(
        rt1,
        [1, 2],
        max_tokens=8,
        sampler=SamplerConfig(temperature=0.0),
        stop_token_ids={99},
        capture_final_state=True,
    )
    fs1 = out1.final_state
    assert fs1 is not None
    assert out1.tokens == [3, 4, 99]
    assert fs1.terminal_stop_token_id == 99
    assert fs1.captured_content_token_ids == (1, 2, 3, 4, 99)
    assert fs1.captured_physical_offset == 5
    assert fs1.pre_stop_state is not None
    assert fs1.pre_stop_state.pre_stop_len == 4
    assert fs1.pre_stop_state.content_token_ids is None  # zero duplicate tuple copy
    assert fs1.captured_content_token_ids[: fs1.pre_stop_state.pre_stop_len] == (1, 2, 3, 4)
    assert fs1.pre_stop_state.physical_offset == 4
    assert fs1.pre_stop_state.recurrent_snapshot is not None
    assert fs1.pre_stop_state.recurrent_snapshot.states[0] is None  # zero KV copy

    repair_prompt = [1, 2, 3, 4, 70, 71, 72]
    handover, reason = gen.prepare_live_state_handover(fs1, repair_prompt)
    assert handover is not None and reason == "ok_pre_stop_rewind"
    assert handover.handover_mode == "pre_stop_rewind"
    assert handover.physical_offset == 4

    rt2 = _SyntheticHybridRuntime(
        forced_tokens=[81, 82], decode_start_offset=len(repair_prompt), stop_token_id=99
    )
    out2 = gen.generate_ar(
        rt2,
        repair_prompt,
        max_tokens=2,
        sampler=SamplerConfig(temperature=0.0),
        stop_token_ids={99},
        capture_final_state=True,
        live_handover=handover,
    )
    assert out2.stats.cached_tokens == 4
    assert out2.stats.cache_source == "live_handover_pre_stop_rewind"

    rt_cold = _SyntheticHybridRuntime(
        forced_tokens=[81, 82], decode_start_offset=len(repair_prompt), stop_token_id=99
    )
    cold = gen.generate_ar(
        rt_cold,
        repair_prompt,
        max_tokens=2,
        sampler=SamplerConfig(temperature=0.0),
        stop_token_ids={99},
        capture_final_state=True,
    )
    assert out2.tokens == cold.tokens
    assert out2.final_state is not None and cold.final_state is not None
    np.testing.assert_allclose(
        np.asarray(out2.final_state.final_logits),
        np.asarray(cold.final_state.final_logits),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(out2.final_state.final_trunk_cache[1].state[1]),
        np.asarray(cold.final_state.final_trunk_cache[1].state[1]),
        atol=1e-6,
    )


def test_pre_stop_ring_derivation_preserves_full_circular_window_and_partial_window():
    """Both partial-window and full-window circular StaticContextRing recover
    the exact pre-stop ring snapshot via the single evicted-oldest-row capture."""
    # Case 1: Full circular window (capacity=4, window=4) where observing pos=4 overwrites slot 0!
    ring = StaticContextRing(
        num_layers=2,
        num_kv_heads=2,
        head_dim=4,
        capacity=4,
        bounded=True,
        dtype=mx.float32,
        window=4,
    )
    for pos in range(4):
        slot = pos % 4
        for layer in range(2):
            ring.keys[layer][:, :, slot : slot + 1, :] = float(pos + 1 + 10 * layer)
            ring.values[layer][:, :, slot : slot + 1, :] = float(100 + pos + 10 * layer)
    ring.start = 0
    ring.end = 4
    ring.initialized = True
    mx.eval(*ring.keys, *ring.values)

    expected_pre_stop_ring = pack_block_draft_ring_snapshot(ring, max_rows=4)
    assert expected_pre_stop_ring is not None
    assert expected_pre_stop_ring["start"] == 0 and expected_pre_stop_ring["end"] == 4

    evicted_oldest = _capture_ring_pre_stop_evicted_row(ring, pre_stop_len=4, max_rows=4)
    assert evicted_oldest is not None and evicted_oldest["position"] == 0

    # Now observe terminal stop token at pos=4 (overwrites slot 0 in circular buffer!).
    for layer in range(2):
        ring.keys[layer][:, :, 0:1, :] = 999.0
        ring.values[layer][:, :, 0:1, :] = 999.0
    ring.start = 1
    ring.end = 5
    mx.eval(*ring.keys, *ring.values)
    final_ring_snap = pack_block_draft_ring_snapshot(ring, max_rows=4)
    assert final_ring_snap is not None
    assert final_ring_snap["start"] == 1 and final_ring_snap["end"] == 5

    derived = derive_pre_stop_ring_snapshot(
        final_ring_snap, pre_stop_len=4, evicted_oldest=evicted_oldest
    )
    assert derived is not None
    assert derived["start"] == 0 and derived["end"] == 4
    for layer in range(2):
        np.testing.assert_array_equal(
            np.asarray(derived["keys"][layer]),
            np.asarray(expected_pre_stop_ring["keys"][layer]),
        )
        np.testing.assert_array_equal(
            np.asarray(derived["values"][layer]),
            np.asarray(expected_pre_stop_ring["values"][layer]),
        )

    # Case 2: Non-full window (held=2 < window=4) needs NO evicted row capture!
    ring2 = StaticContextRing(
        num_layers=1, num_kv_heads=1, head_dim=4, capacity=4, bounded=True, dtype=mx.float32, window=4
    )
    for pos in range(2):
        ring2.keys[0][:, :, pos : pos + 1, :] = float(pos + 1)
        ring2.values[0][:, :, pos : pos + 1, :] = float(pos + 10)
    ring2.start = 0
    ring2.end = 2
    ring2.initialized = True
    assert _capture_ring_pre_stop_evicted_row(ring2, pre_stop_len=2, max_rows=4) is None
    ring2.keys[0][:, :, 2:3, :] = 999.0
    ring2.values[0][:, :, 2:3, :] = 999.0
    ring2.end = 3
    derived2 = derive_pre_stop_ring_snapshot(
        pack_block_draft_ring_snapshot(ring2, max_rows=4), pre_stop_len=2
    )
    assert derived2 is not None and derived2["start"] == 0 and derived2["end"] == 2
    assert np.asarray(derived2["keys"][0]).shape == (1, 1, 2, 4)


def test_live_handover_fails_closed_on_all_mismatches_and_preserves_bank_fallback():
    """Token mismatch, vision-key mismatch, offset drift, missing recurrent
    pre-stop snapshot, undemoted adapter, and zero-suffix missing logits/ring
    must all fail closed without mutating Pass 1 state, falling back cleanly."""
    cache = [_SyntheticKVLayer(dim=8), _SyntheticRecurrentLayer(dim=8)]
    cache[0].append_tokens([1, 2, 3, 4])
    cache[1].step_tokens([1, 2, 3, 4])
    pre_rec = snapshot_untrimmable_cache(cache)
    cache[0].append_tokens([99])
    cache[1].step_tokens([99])

    base_fs = gen.GenerationFinalState(
        final_trunk_cache=cache,
        final_logits=mx.zeros((1, 128), dtype=mx.float32),
        final_hidden=None,
        final_committed_mtp_cache=None,
        generated_token_ids=(3, 4, 99),
        safe_to_commit=True,
        finish_reason="stop",
        captured_content_token_ids=(1, 2, 3, 4, 99),
        captured_physical_offset=5,
        terminal_stop_token_id=99,
        pre_stop_state=gen.PreStopBoundaryState(
            content_token_ids=(1, 2, 3, 4),
            physical_offset=4,
            stop_token_id=99,
            has_recurrent=True,
            recurrent_snapshot=pre_rec,
        ),
    )

    # 1. Same length, different token ID -> rejected!
    ho, reason = gen.prepare_live_state_handover(base_fs, [1, 2, 3, 5, 70, 71])
    assert ho is None and reason == "token_mismatch"
    assert base_fs.safe_to_commit is True and cache[0].offset == 5

    # 2. Content-keyed vision mismatch (different image surrogate key) -> rejected!
    ho, reason = gen.prepare_live_state_handover(
        base_fs,
        [1, 2, 3, 4, 70],
        target_content_ids=[1, (1 << 62) | 42, 3, 4, 70],
    )
    assert ho is None and reason == "token_mismatch"

    # 3. Missing pre-stop recurrent snapshot on recurrent model -> rejected!
    bad_rec_fs = gen.GenerationFinalState(
        **{
            **base_fs.__dict__,
            "pre_stop_state": gen.PreStopBoundaryState(
                content_token_ids=(1, 2, 3, 4),
                physical_offset=4,
                stop_token_id=99,
                has_recurrent=True,
                recurrent_snapshot=None,
            ),
        }
    )
    ho, reason = gen.prepare_live_state_handover(bad_rec_fs, [1, 2, 3, 4, 70])
    assert ho is None and reason == "missing_pre_stop_recurrent_snapshot"

    # 4. Stripped stop without pre_stop_state -> rejected!
    no_pre_fs = gen.GenerationFinalState(**{**base_fs.__dict__, "pre_stop_state": None})
    ho, reason = gen.prepare_live_state_handover(no_pre_fs, [1, 2, 3, 4, 70])
    assert ho is None and reason == "terminal_stop_stripped_without_pre_stop_state"

    # 5. Physical offset drift -> rejected!
    cache[0].offset = 6
    ho, reason = gen.prepare_live_state_handover(base_fs, [1, 2, 3, 4, 70])
    assert ho is None and reason == "physical_offset_drifted"
    cache[0].offset = 5

    # 6. Zero-suffix pre-stop without pre-stop logits -> rejected!
    ho, reason = gen.prepare_live_state_handover(base_fs, [1, 2, 3, 4])
    assert ho is None and reason == "missing_pre_stop_logits"

    # 7. Undemoted adapter layer -> rejected!
    undemoted = SimpleNamespace(demote=lambda: None, offset=5, is_trimmable=lambda: True)
    undemoted_fs = gen.GenerationFinalState(
        **{**base_fs.__dict__, "final_trunk_cache": [undemoted, cache[1]]}
    )
    ho, reason = gen.prepare_live_state_handover(undemoted_fs, [1, 2, 3, 4, 70])
    assert ho is None and reason == "undemoted_fixed_bank_cache"


def test_mtp_cache_pre_stop_rewind_and_pass2_cancel_keeps_prior_bank_lease_intact():
    """Pre-stop rewind trims committed_mtp_cache at the exact shifted offset
    (prefix_len - 1), refuses to mutate an already-banked Pass 1 live lease,
    and preserves a live one-copy prompt lease sharing the same cache list
    across Pass 2 cancellation (both right after rewind and after writing a
    replacement row), matching cold replay bit-for-bit."""
    rt = _SyntheticHybridRuntime(decode_start_offset=2, stop_token_id=99)

    # 1. Build a real one-copy-style shared cache list: prompt [1, 2] banked as
    #    a live_ref_only prompt lease with an anchor at 2, while Pass 1's answer
    #    [1, 2, 3, 4, 99] stays PRIVATE (not banked!).
    trunk = rt.make_cache()
    trunk[0].append_tokens([1, 2])
    trunk[1].step_tokens([1, 2])
    prompt_anchor_snap = snapshot_untrimmable_cache(trunk)
    mtp_cache = rt.make_mtp_cache()
    mtp_cache[0].append_tokens([2])  # shifted: 2 - 1 = 1 row for [1, 2]

    bank = SessionBank(max_entries=8, max_bytes=16 * 1024 * 1024)
    prompt_entry = bank.put(
        runtime=rt,
        token_ids=(1, 2),
        cache=trunk,
        logits=mx.zeros((1, 128), dtype=mx.float32),
        hidden=mx.zeros((1, 1, 8), dtype=mx.float32),
        hidden_variant="post_norm",
        keep_live_ref=True,
        session_id="sess-repair",
        template_hash="tmpl",
        mtp_history_policy="committed",
        mtp_history_snapshot=None,
        mtp_history_cache_ref=mtp_cache,
        gdn_boundaries=[(2, prompt_anchor_snap, mx.zeros((1, 1, 8), dtype=mx.float32))],
        draft_head_identity="draft",
        policy_fingerprint="fp",
    )
    assert prompt_entry is not None
    # Mark prompt_entry as a true one-copy live_ref_only prompt lease sharing trunk.
    prompt_entry.live_ref_only = True
    prompt_entry.cache_ref = trunk
    prompt_entry.mtp_history_cache_ref = mtp_cache
    prompt_entry.lease_kv_offset = 2
    prompt_entry.lease_mtp_offset = 1

    # Pass 1 decodes [3, 4] into the SAME shared trunk/mtp lists, captures pre-stop,
    # then forwards stop token 99.
    trunk[0].append_tokens([3, 4])
    trunk[1].step_tokens([3, 4])
    mtp_cache[0].append_tokens([3, 4])  # shifted: 4 - 1 = 3 rows for [1, 2, 3, 4]
    pre_rec = snapshot_untrimmable_cache(trunk)
    trunk[0].append_tokens([99])
    trunk[1].step_tokens([99])
    mtp_cache[0].append_tokens([99])  # shifted: 5 - 1 = 4 rows for [1, 2, 3, 4, 99]

    # (A) If Pass 1's 5-token answer WERE already banked on the SAME list,
    #     prepare_live_state_handover MUST fail closed with ZERO mutation!
    bank_with_pass1 = SessionBank(max_entries=8, max_bytes=16 * 1024 * 1024)
    pass1_entry = bank_with_pass1.put(
        runtime=rt,
        token_ids=(1, 2, 3, 4, 99),
        cache=trunk,
        logits=mx.zeros((1, 128), dtype=mx.float32),
        hidden=mx.zeros((1, 1, 8), dtype=mx.float32),
        hidden_variant="post_norm",
        keep_live_ref=True,
        session_id="sess-repair",
        template_hash="tmpl",
        mtp_history_policy="committed",
        mtp_history_cache_ref=mtp_cache,
        draft_head_identity="draft",
        policy_fingerprint="fp",
    )
    assert pass1_entry is not None
    pass1_entry.live_ref_only = True
    pass1_entry.cache_ref = trunk
    pass1_entry.mtp_history_cache_ref = mtp_cache

    fs = gen.GenerationFinalState(
        final_trunk_cache=trunk,
        final_logits=mx.zeros((1, 128), dtype=mx.float32),
        final_hidden=None,
        final_committed_mtp_cache=mtp_cache,
        generated_token_ids=(3, 4, 99),
        safe_to_commit=True,
        finish_reason="stop",
        mtp_history_policy="committed",
        captured_content_token_ids=(1, 2, 3, 4, 99),
        captured_physical_offset=5,
        terminal_stop_token_id=99,
        pre_stop_state=gen.PreStopBoundaryState(
            physical_offset=4,
            stop_token_id=99,
            has_recurrent=True,
            pre_stop_len=4,
            recurrent_snapshot=pre_rec,
            committed_mtp_offset=3,  # shifted: 4 - 1 = 3!
        ),
    )

    repair_prompt = [1, 2, 3, 4, 70, 71]
    blocked_ho, blocked_reason = gen.prepare_live_state_handover(
        fs,
        repair_prompt,
        require_committed_mtp_cache=True,
        session_bank=bank_with_pass1,
    )
    assert blocked_ho is None and blocked_reason == "cache_already_banked_as_live_lease"
    # Zero mutation on refusal!
    assert trunk[0].offset == 5 and mtp_cache[0].offset == 4 and fs.safe_to_commit is True

    # (B) With Pass 1 kept private (only earlier 2-token prompt lease anchored in
    #     ``bank``), handover succeeds and rewinds trunk -> 4, draft -> 3!
    handover, reason = gen.prepare_live_state_handover(
        fs,
        repair_prompt,
        require_committed_mtp_cache=True,
        session_bank=bank,
    )
    assert handover is not None and reason == "ok_pre_stop_rewind"
    assert handover.trunk_cache[0].offset == 4
    assert handover.committed_mtp_cache is not None
    assert handover.committed_mtp_cache[0].offset == 3
    assert fs.safe_to_commit is False
    # Re-calling prepare_live_state_handover on consumed state fails closed!
    ho2, reason2 = gen.prepare_live_state_handover(fs, repair_prompt)
    assert ho2 is None and reason2 == "final_state_unsafe"
    # Entry validation also rejects if the handover's cache is already banked as a 5-token lease!
    assert (
        gen._validate_live_handover_for_prompt(
            handover,
            repair_prompt,
            tuple(repair_prompt),
            require_committed_mtp_cache=True,
            session_bank=bank_with_pass1,
        )
        is False
    )

    # (C) Verify cancellation BOTH immediately after rewind (offset=4) AND after
    #     writing one replacement row [70] (offset=5): restoring the prior
    #     2-token prompt lease from ``bank`` matches cold replay bit-for-bit!
    cold_cache = rt.make_cache()
    cold_logits = rt.forward_ar(mx.array([[1, 2, 88]], dtype=mx.int32), cache=cold_cache)

    # Clone-mode restore right after rewind (offset=4 > 2): rewinds via anchor at 2!
    restored_imm = bank.restore(
        rt,
        (1, 2, 88),
        mode="clone",
        hidden_variant="post_norm",
        session_id="sess-repair",
        template_hash="tmpl",
        mtp_history_policy="committed",
        draft_head_identity="draft",
        policy_fingerprint="fp",
    )
    assert restored_imm is not None
    assert int(restored_imm.entry.prefix_len) == 2
    assert restored_imm.cache[0].offset == 2
    assert restored_imm.mtp_history_cache[0].offset == 1
    imm_logits = rt.forward_ar(mx.array([[88]], dtype=mx.int32), cache=restored_imm.cache)
    np.testing.assert_allclose(np.asarray(imm_logits), np.asarray(cold_logits[:, -1:, :]), atol=1e-6)

    # Now Pass 2 writes one replacement row [70] (offset -> 5, draft -> 4) and cancels!
    handover.trunk_cache[0].append_tokens([70])
    handover.trunk_cache[1].step_tokens([70])
    handover.committed_mtp_cache[0].append_tokens([70])
    assert trunk[0].offset == 5 and mtp_cache[0].offset == 4

    restored_after_write = bank.restore(
        rt,
        (1, 2, 88),
        mode="reference",
        hidden_variant="post_norm",
        session_id="sess-repair",
        template_hash="tmpl",
        mtp_history_policy="committed",
        draft_head_identity="draft",
        policy_fingerprint="fp",
    )
    assert restored_after_write is not None
    assert int(restored_after_write.entry.prefix_len) == 2
    assert restored_after_write.cache[0].offset == 2
    assert restored_after_write.mtp_history_cache[0].offset == 1
    after_logits = rt.forward_ar(
        mx.array([[88]], dtype=mx.int32), cache=restored_after_write.cache
    )
    np.testing.assert_allclose(np.asarray(after_logits), np.asarray(cold_logits[:, -1:, :]), atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(restored_after_write.cache[1].state[1]),
        np.asarray(cold_cache[1].state[1]),
        atol=1e-6,
    )


def test_shifted_committed_mtp_offset_validation_unwindowed_windowed_and_absolute():
    """Preparation (7226) and entry validation (7568) MUST validate shifted
    draft-history offsets against prefix_len - 1 (accounting for retained window
    and position_base), rejecting equal-to-trunk (4) and oversized (7) counts."""
    trunk = [_SyntheticKVLayer(dim=8), _SyntheticRecurrentLayer(dim=8)]
    trunk[0].append_tokens([1, 2, 3, 4])
    trunk[1].step_tokens([1, 2, 3, 4])

    def _make_fs(
        mtp_rows: int,
        *,
        policy: str = "committed",
        window: int = 0,
        position_base: int = 0,
        position_mode: str = "cache",
        trunk_tokens: tuple[int, ...] = (1, 2, 3, 4),
    ):
        t_cache = [_SyntheticKVLayer(dim=8), _SyntheticRecurrentLayer(dim=8)]
        t_cache[0].append_tokens(list(trunk_tokens))
        t_cache[1].step_tokens(list(trunk_tokens))
        m_cache = [_SyntheticKVLayer(dim=8)]
        if mtp_rows > 0:
            m_cache[0].append_tokens(list(range(100, 100 + mtp_rows)))
        return gen.GenerationFinalState(
            final_trunk_cache=t_cache,
            final_logits=mx.zeros((1, 128), dtype=mx.float32),
            final_hidden=mx.zeros((1, 1, 8), dtype=mx.float32),
            final_committed_mtp_cache=m_cache,
            generated_token_ids=trunk_tokens[2:],
            safe_to_commit=True,
            finish_reason="length",
            mtp_history_policy=policy,
            mtp_history_window_tokens=window,
            mtp_history_position_base=position_base,
            mtp_position_mode=position_mode,
            captured_content_token_ids=trunk_tokens,
            captured_physical_offset=len(trunk_tokens),
        )

    repair_4 = [1, 2, 3, 4, 70]
    # 1. Unwindowed 4-token prefix needs EXACTLY 3 draft rows: 4 and 7 MUST be rejected!
    for bad_rows in (2, 4, 7):
        fs_bad = _make_fs(bad_rows)
        ho_bad, reason_bad = gen.prepare_live_state_handover(
            fs_bad, repair_4, require_committed_mtp_cache=True
        )
        assert ho_bad is None and reason_bad == "committed_mtp_offset_mismatch"
        # Entry validation must ALSO reject a manually constructed handover with 4 or 7 rows!
        bad_handover = gen.LiveStateHandover(
            trunk_cache=fs_bad.final_trunk_cache,
            content_token_ids=(1, 2, 3, 4),
            physical_offset=4,
            logits=fs_bad.final_logits,
            committed_mtp_cache=fs_bad.final_committed_mtp_cache,
            mtp_history_policy="committed",
            mtp_history_window_tokens=0,
            mtp_history_position_base=0,
            mtp_position_mode="cache",
        )
        assert (
            gen._validate_live_handover_for_prompt(
                bad_handover, repair_4, tuple(repair_4), require_committed_mtp_cache=True
            )
            is False
        )

    # Exact shifted 3 rows succeeds in BOTH preparation and entry validation!
    fs_ok = _make_fs(3)
    ho_ok, reason_ok = gen.prepare_live_state_handover(
        fs_ok, repair_4, require_committed_mtp_cache=True
    )
    assert ho_ok is not None and reason_ok == "ok_final_exact"
    assert (
        gen._validate_live_handover_for_prompt(
            ho_ok, repair_4, tuple(repair_4), require_committed_mtp_cache=True
        )
        is True
    )

    # 2. Windowed prefix (10 tokens, window=4, position_base=5 in cache mode -> 4 rows).
    toks_10 = tuple(range(1, 11))
    repair_10 = list(toks_10) + [70]
    fs_win_bad = _make_fs(
        5, policy="last_window", window=4, position_base=5, trunk_tokens=toks_10
    )
    ho_wb, r_wb = gen.prepare_live_state_handover(
        fs_win_bad, repair_10, require_committed_mtp_cache=True
    )
    assert ho_wb is None and r_wb == "committed_mtp_offset_mismatch"
    fs_win_ok = _make_fs(
        4, policy="last_window", window=4, position_base=5, trunk_tokens=toks_10
    )
    ho_wo, r_wo = gen.prepare_live_state_handover(
        fs_win_ok, repair_10, require_committed_mtp_cache=True
    )
    assert ho_wo is not None and r_wo == "ok_final_exact"
    assert (
        gen._validate_live_handover_for_prompt(
            ho_wo, repair_10, tuple(repair_10), require_committed_mtp_cache=True
        )
        is True
    )

    # 3. Absolute position mode (origin=1): unwindowed 4-tok has base=1 -> 3 rows!
    fs_abs_bad_base = _make_fs(3, position_base=0, position_mode="absolute")
    assert gen.prepare_live_state_handover(
        fs_abs_bad_base, repair_4, require_committed_mtp_cache=True
    )[0] is None
    fs_abs_bad_rows = _make_fs(4, position_base=1, position_mode="absolute")
    assert gen.prepare_live_state_handover(
        fs_abs_bad_rows, repair_4, require_committed_mtp_cache=True
    )[0] is None
    fs_abs_ok = _make_fs(3, position_base=1, position_mode="absolute")
    ho_ao, r_ao = gen.prepare_live_state_handover(
        fs_abs_ok, repair_4, require_committed_mtp_cache=True
    )
    assert ho_ao is not None and r_ao == "ok_final_exact"
    assert (
        gen._validate_live_handover_for_prompt(
            ho_ao,
            repair_4,
            tuple(repair_4),
            require_committed_mtp_cache=True,
            mtp_position_mode="absolute",
        )
        is True
    )
    # Mode mismatch at entry (cache vs absolute) fails closed!
    assert (
        gen._validate_live_handover_for_prompt(
            ho_ao,
            repair_4,
            tuple(repair_4),
            require_committed_mtp_cache=True,
            mtp_position_mode="cache",
        )
        is False
    )


def test_mtp_deferred_gdn_flushed_before_pre_stop_capture_marker_exact(
    monkeypatch: pytest.MonkeyPatch,
):
    """Exact CPU marker reproduction of the R1 P0 finding:
    Prompt [1, 2], answer [3, 4, 99], 2 kept rows deferred in compiled_verify_bank,
    pending stop bonus 99. ``flush_deferred_gdn`` / ``reserve_fixed_m4_window``
    MUST run BEFORE pre-stop snapshot capture so saved recurrent marker == 4
    (matching attention == 4 and draft == 3), NOT stale 2."""

    class _MarkerRecurrentLayer:
        def __init__(self) -> None:
            self._state = [mx.array([0.0], dtype=mx.float32)]

        def is_trimmable(self) -> bool:
            return False

        @property
        def _marker(self) -> int:
            return int(round(float(self._state[0].item())))

        def advance(self, n: int) -> None:
            self._state = [mx.array([float(self._marker + int(n))], dtype=mx.float32)]

        @property
        def state(self):
            return self._state

        @state.setter
        def state(self, val) -> None:
            self._state = [mx.array(x) for x in val]

    class _DeferredMtpRuntime(_SyntheticHybridRuntime):
        def __init__(self) -> None:
            super().__init__(decode_start_offset=2, stop_token_id=99)
            self.compiled_verify_calls: list[str] = []
            self.model.commit_verified_window = self._commit_verified_window

        def make_cache(self):
            return [_SyntheticKVLayer(dim=self.hidden_size), _MarkerRecurrentLayer()]

        def _commit_verified_window(
            self, cache, pre_states, *, keep_tokens, verified_tokens, committed_tokens=0, defer_gdn=False
        ):
            # Attention already sits at pre_offset + verified_tokens; trim to keep_tokens.
            excess = int(verified_tokens) - int(keep_tokens)
            if excess > 0:
                cache[0].trim(excess)
            if not defer_gdn:
                cache[1].state = pre_states[1]
                cache[1].advance(int(keep_tokens))
            return True

        def forward_ar(
            self,
            input_ids: mx.array,
            *,
            cache: list[Any],
            return_hidden: bool = False,
            hidden_variant: str | None = None,
            emit_logits: bool = True,
            logits_keep: int | None = None,
            input_embeddings: Any = None,
        ):
            toks = [int(t) for t in input_ids.reshape(-1).tolist()]
            self.forward_calls.append(toks)
            kv, rec = cache[0], cache[1]
            kv.append_tokens(toks)
            rec.advance(len(toks))
            seq_len = len(toks)
            hidden = mx.full((1, seq_len, self.hidden_size), float(rec._marker), dtype=mx.float32)
            if not emit_logits:
                return (None, hidden) if return_hidden else None
            # When prompt [1, 2] finishes, predict primary=3. After verify [3, 4],
            # bonus=99. After stop 99, predict 7.
            target_tok = 3 if kv.offset == 2 else 7
            row = mx.zeros((self.vocab_size,), dtype=mx.float32)
            row = row + (mx.arange(self.vocab_size, dtype=mx.int32) == target_tok).astype(mx.float32) * 50.0
            keep_n = 1 if logits_keep == 1 else seq_len
            logits = mx.broadcast_to(row[None, None, :], (1, keep_n, self.vocab_size))
            return (logits, hidden) if return_hidden else logits

        def draft_mtp(
            self,
            hidden_states,
            next_token_ids,
            *,
            mtp_cache=None,
            return_hidden=True,
            mtp_hidden_variant=None,
            mtp_depth=0,
            position_offset=None,
        ):
            toks = [int(t) for t in next_token_ids.reshape(-1).tolist()]
            if mtp_cache is not None and toks:
                mtp_cache[0].append_tokens(toks)
            row = (mx.arange(self.vocab_size, dtype=mx.int32) == 4).astype(mx.float32) * 50.0
            logits = row[None, None, :]
            next_h = mx.ones((1, 1, self.hidden_size), dtype=mx.float32)
            return (logits, next_h) if return_hidden else logits

        def update_mtp_cache(
            self,
            hidden_states,
            next_token_ids,
            *,
            mtp_cache=None,
            mtp_hidden_variant=None,
            position_offset=None,
            input_embeddings=None,
        ):
            toks = [int(t) for t in next_token_ids.reshape(-1).tolist()]
            if mtp_cache is not None and toks:
                mtp_cache[0].append_tokens(toks)
            return hidden_states

        def forward_ar_capture(
            self, input_ids, *, cache, return_hidden=True, hidden_variant=None, **kw
        ):
            logits, hidden = self.forward_ar(
                input_ids,
                cache=cache,
                return_hidden=True,
                hidden_variant=hidden_variant,
            )
            return logits, hidden, None

    class _FakeDeferredVerifyBank:
        def __init__(self, call_log: list[str]) -> None:
            self.call_log = call_log
            self.pending_keep = 0
            self._settling_snapshot = None
            self._deferred_last = False
            self.stats = {"traces": 0, "compiled_calls": 0, "fallback_calls": 0}
            self.is_fixed_m4 = False
            self.fixed_m4_capacity_bucket = 0
            self.parity = False
            self.parity2 = False
            self.last_fallback_reason = None

        def set_step_read(self, *args, **kwargs) -> None:
            return None

        def fixed_m4_capacity_receipt(self):
            return None

        def last_dispatch_route(self, default: str = "compiled_bank") -> str:
            return default

        def reserve_fixed_m4_round(self, *args, **kwargs) -> None:
            return None

        def step_read_greedy_ids(self, *args, **kwargs):
            return None

        def can_defer_gdn_commit(self) -> bool:
            return self._deferred_last

        def defer_gdn_commit(self, cache, keep_tokens: int) -> bool:
            self.pending_keep = int(keep_tokens)
            self.call_log.append(f"defer:{self.pending_keep}")
            return True

        @contextlib.contextmanager
        def settling_into(self, snapshot):
            self._settling_snapshot = snapshot
            try:
                yield
            finally:
                self._settling_snapshot = None

        def flush_deferred_gdn(self, cache) -> bool:
            if self.pending_keep <= 0:
                return False
            self.call_log.append(f"flush:{self.pending_keep}")
            cache[1].advance(self.pending_keep)
            if self._settling_snapshot is not None:
                self._settling_snapshot.states[1][:] = cache[1].state
            self.pending_keep = 0
            self._deferred_last = False
            return True

        def reserve_fixed_m4_window(self, cache, *, committed_count=None, window_tokens=4, final_capture=False, for_deferred_m4=False):
            self.call_log.append(f"reserve:final={final_capture}")
            if not for_deferred_m4:
                self.flush_deferred_gdn(cache)

        def dispatch_committed_state(self) -> bool:
            return False

        def forward_ar_capture(self, input_ids, *, cache, return_hidden=True, hidden_variant=None, **kw):
            logits, hidden = self.verify_window(
                input_ids, cache=cache, return_hidden=return_hidden, hidden_variant=hidden_variant
            )
            return logits, hidden, None

        def verify_window(self, input_ids, *, cache, return_hidden=True, hidden_variant=None):
            toks = [int(t) for t in input_ids.reshape(-1).tolist()]
            # Advance ONLY attention KV (defer GDN marker!) so marker stays at 2
            # while attention advances to 4!
            cache[0].append_tokens(toks)
            self._deferred_last = True
            # Row 0 (after primary=3) confirms draft=4; row 1 (after draft=4) predicts bonus stop=99!
            r0 = (mx.arange(128, dtype=mx.int32) == 4).astype(mx.float32) * 50.0
            r1 = (mx.arange(128, dtype=mx.int32) == 99).astype(mx.float32) * 50.0
            logits = mx.stack([r0, r1], axis=0)[None, :, :]
            hidden = mx.full((1, len(toks), 8), 4.0, dtype=mx.float32)
            return logits, hidden

        def demote(self, cache, *, compact=True, keep_capacity=False):
            self.flush_deferred_gdn(cache)

        def to_dict(self):
            return {"traces": 0}

    rt = _DeferredMtpRuntime()
    call_log: list[str] = []
    fake_bank = _FakeDeferredVerifyBank(call_log)

    monkeypatch.setattr(gen, "_maybe_generate_block_draft", lambda *a, **k: None)
    monkeypatch.setattr(gen, "compiled_verify_mode", lambda *a, **k: "on")
    monkeypatch.setattr(gen, "CompiledVerifyBank", lambda *a, **k: fake_bank)
    monkeypatch.setattr(gen, "_generic_compiled_verify_enabled", lambda *a, **k: True, raising=False)
    rt.compiled_verify_supported = True
    # Drive generate_mtpk directly via rt.forward_ar + verify_window hook.
    def _verify_ar(input_ids, *, cache, return_hidden=False, hidden_variant=None, **kw):
        toks = [int(t) for t in input_ids.reshape(-1).tolist()]
        if len(toks) == 2 and toks == [3, 4]:
            return fake_bank.verify_window(input_ids, cache=cache, return_hidden=True)
        return _DeferredMtpRuntime.forward_ar(
            rt, input_ids, cache=cache, return_hidden=return_hidden, hidden_variant=hidden_variant, **kw
        )

    def _verify_ar_capture(input_ids, *, cache, return_hidden=True, hidden_variant=None, **kw):
        res = _verify_ar(
            input_ids, cache=cache, return_hidden=return_hidden, hidden_variant=hidden_variant, **kw
        )
        return res[0], res[1], None

    rt.forward_ar = _verify_ar  # type: ignore[method-assign]
    rt.forward_ar_capture = _verify_ar_capture  # type: ignore[attr-defined]
    out = gen.generate_mtpk(
        rt,
        [1, 2],
        max_tokens=8,
        speculative_depth=1,
        sampler=SamplerConfig(temperature=0.0),
        stop_token_ids={99},
        mtp_history_policy="committed",
        verify_strategy="capture_commit",
        capture_final_state=True,
    )
    fs = out.final_state
    assert out.tokens == [3, 4, 99]
    assert fs is not None and fs.safe_to_commit is True
    assert fs.pre_stop_state is not None
    # Recurrent marker MUST have been flushed from 2 -> 4 BEFORE pre-stop snapshot!
    assert "flush:2" in call_log
    assert call_log.index("flush:2") < call_log.index("reserve:final=True")
    assert fs.pre_stop_state.physical_offset == 4
    assert fs.pre_stop_state.pre_stop_len == 4
    assert fs.pre_stop_state.committed_mtp_offset == 3
    saved_marker = int(round(float(fs.pre_stop_state.recurrent_snapshot.states[1][0].item())))
    assert saved_marker == 4  # NOT stale 2!
    # Final live cache after forwarding stop token 99 sits at 5 (marker==5, draft==4).
    assert fs.final_trunk_cache[0].offset == 5
    assert fs.final_trunk_cache[1]._marker == 5
    assert fs.final_committed_mtp_cache[0].offset == 4

    # Handover rewinds to attention==4, marker==4, draft==3 and passes entry validation!
    repair_prompt = [1, 2, 3, 4, 70, 71]
    handover, reason = gen.prepare_live_state_handover(
        fs, repair_prompt, require_committed_mtp_cache=True
    )
    assert handover is not None and reason == "ok_pre_stop_rewind"
    assert handover.trunk_cache[0].offset == 4
    assert handover.trunk_cache[1]._marker == 4
    assert handover.committed_mtp_cache[0].offset == 3
    assert (
        gen._validate_live_handover_for_prompt(
            handover,
            repair_prompt,
            tuple(repair_prompt),
            require_committed_mtp_cache=True,
        )
        is True
    )


def test_mtp_accepted_draft_stop_captures_pre_stop_and_matches_cold_replay(
    monkeypatch: pytest.MonkeyPatch,
):
    """A stop token accepted inside ``draft_tokens`` (generation.py:28190,
    including extra draft tokens after the stop!) commits ONLY the pre-stop
    prefix, settles deferred GDN before pre-stop snapshot, advances the stop
    token once, and hands over a bit-identical rewound cache on repair."""

    class _DraftStopRuntime(_SyntheticHybridRuntime):
        def __init__(self, *, draft_seq: list[int], allow_rewind: bool = True) -> None:
            super().__init__(decode_start_offset=2, stop_token_id=99)
            self.draft_seq = list(draft_seq)
            self._draft_idx = 0
            if allow_rewind:
                self.model.commit_verified_window = self._commit_verified_window
                self.model.verify_capture_scope = lambda *a, **k: contextlib.nullcontext()

        def _commit_verified_window(
            self, cache, pre_states, *, keep_tokens, verified_tokens, committed_tokens=0, defer_gdn=False
        ):
            # Rewind KV by (verified_tokens - keep_tokens) and replay recurrent state
            # from pre_states for keep_tokens (recorded on last verify call).
            excess = int(verified_tokens) - int(keep_tokens)
            if excess > 0:
                cache[0].trim(excess)
            cache[1].state = pre_states[1]
            cache[1].step_tokens(self._last_verify_toks[: int(keep_tokens)])
            return True

        def forward_ar(
            self,
            input_ids: mx.array,
            *,
            cache: list[Any],
            return_hidden: bool = False,
            hidden_variant: str | None = None,
            emit_logits: bool = True,
            logits_keep: int | None = None,
            input_embeddings: Any = None,
        ):
            toks = [int(t) for t in input_ids.reshape(-1).tolist()]
            self.forward_calls.append(toks)
            kv, rec = cache[0], cache[1]
            kv.append_tokens(toks)
            # Step token-by-token so verify_hidden[i] matches state after toks[:i+1].
            h_rows = []
            for tok in toks:
                h_rows.append(rec.step_tokens([tok])[:, None, :])
            hidden = mx.concatenate(h_rows, axis=1)
            if not emit_logits:
                return (None, hidden) if return_hidden else None
            if len(toks) >= 2 and toks[0] == 3:
                self._last_verify_toks = list(toks)
                # Confirm every drafted token in toks[1:], then emit non-stop bonus 7.
                preds = list(toks[1:]) + [7]
                rows = [
                    (mx.arange(self.vocab_size, dtype=mx.int32) == p).astype(mx.float32) * 50.0
                    for p in preds
                ]
                logits = mx.stack(rows, axis=0)[None, :, :]
                return (logits, hidden) if return_hidden else logits
            # Prompt [1, 2] -> predict primary=3; single-row forwards use real state logits.
            if kv.offset == 2:
                row = (mx.arange(self.vocab_size, dtype=mx.int32) == 3).astype(mx.float32) * 50.0
            else:
                base = float(hidden[0, -1, 0].item()) + 0.01 * float(kv.offset)
                row = mx.arange(self.vocab_size, dtype=mx.float32) * 1e-4 + base
            keep_n = 1 if logits_keep == 1 else len(toks)
            logits = mx.broadcast_to(row[None, None, :], (1, keep_n, self.vocab_size))
            return (logits, hidden) if return_hidden else logits

        def draft_mtp(
            self,
            hidden_states,
            next_token_ids,
            *,
            mtp_cache=None,
            return_hidden=True,
            mtp_hidden_variant=None,
            mtp_depth=0,
            position_offset=None,
        ):
            toks = [int(t) for t in next_token_ids.reshape(-1).tolist()]
            if mtp_cache is not None and toks:
                mtp_cache[0].append_tokens(toks)
            tok = self.draft_seq[min(self._draft_idx, len(self.draft_seq) - 1)]
            self._draft_idx += 1
            row = (mx.arange(self.vocab_size, dtype=mx.int32) == tok).astype(mx.float32) * 50.0
            logits = row[None, None, :]
            next_h = mx.ones((1, 1, self.hidden_size), dtype=mx.float32)
            return (logits, next_h) if return_hidden else logits

        def update_mtp_cache(
            self,
            hidden_states,
            next_token_ids,
            *,
            mtp_cache=None,
            mtp_hidden_variant=None,
            position_offset=None,
            input_embeddings=None,
        ):
            toks = [int(t) for t in next_token_ids.reshape(-1).tolist()]
            if mtp_cache is not None and toks:
                mtp_cache[0].append_tokens(toks)
            return hidden_states

        def forward_ar_capture(
            self, input_ids, *, cache, return_hidden=True, hidden_variant=None, **kw
        ):
            logits, hidden = self.forward_ar(
                input_ids,
                cache=cache,
                return_hidden=True,
                hidden_variant=hidden_variant,
            )
            return logits, hidden, None

    monkeypatch.setattr(gen, "_maybe_generate_block_draft", lambda *a, **k: None)
    monkeypatch.setattr(gen, "compiled_verify_mode", lambda *a, **k: "off")
    monkeypatch.setenv("MTPLX_FAMILY_CAPTURE_COMMIT", "1")

    # 1. Stop accepted inside draft WITH trailing token [4, 99, 5] -> truncates to
    #    [3, 4, 99], captures exact pre-stop at 4, advances 99 once to 5, and
    #    repair handover on [1, 2, 3, 4, 70, 71] matches cold replay bit-for-bit!
    rt_ok = _DraftStopRuntime(draft_seq=[4, 99, 5], allow_rewind=True)
    out = gen.generate_mtpk(
        rt_ok,
        [1, 2],
        max_tokens=8,
        speculative_depth=3,
        sampler=SamplerConfig(temperature=0.0),
        stop_token_ids={99},
        mtp_history_policy="committed",
        capture_final_state=True,
    )
    assert out.tokens == [3, 4, 99]
    fs = out.final_state
    assert fs is not None and fs.safe_to_commit is True
    assert fs.captured_physical_offset == 5
    assert fs.final_trunk_cache[0].offset == 5
    assert fs.final_committed_mtp_cache[0].offset == 4
    assert fs.pre_stop_state is not None
    assert fs.pre_stop_state.physical_offset == 4
    assert fs.pre_stop_state.pre_stop_len == 4
    assert fs.pre_stop_state.committed_mtp_offset == 3

    repair_prompt = [1, 2, 3, 4, 70, 71]
    ho, reason = gen.prepare_live_state_handover(
        fs, repair_prompt, require_committed_mtp_cache=True
    )
    assert ho is not None and reason == "ok_pre_stop_rewind"
    assert ho.trunk_cache[0].offset == 4 and ho.committed_mtp_cache[0].offset == 3
    rep_logits = rt_ok.forward_ar(mx.array([[70, 71]], dtype=mx.int32), cache=ho.trunk_cache)
    cold_cache = rt_ok.make_cache()
    cold_logits = rt_ok.forward_ar(mx.array([repair_prompt], dtype=mx.int32), cache=cold_cache)
    np.testing.assert_allclose(
        np.asarray(rep_logits[:, -1, :]), np.asarray(cold_logits[:, -1, :]), atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(ho.trunk_cache[1].state[1]),
        np.asarray(cold_cache[1].state[1]),
        atol=1e-6,
    )

    # 1b. Stop accepted as the LAST draft token ([4, 99], depth=2 -> hits
    #     accepted_count == len(draft_tokens) at 28190!): also commits ONLY [3, 4],
    #     captures exact pre-stop at 4, advances 99 once to 5, matches cold replay!
    rt_last = _DraftStopRuntime(draft_seq=[4, 99], allow_rewind=True)
    out_last = gen.generate_mtpk(
        rt_last,
        [1, 2],
        max_tokens=8,
        speculative_depth=2,
        sampler=SamplerConfig(temperature=0.0),
        stop_token_ids={99},
        mtp_history_policy="committed",
        capture_final_state=True,
    )
    assert out_last.tokens == [3, 4, 99]
    fs_last = out_last.final_state
    assert fs_last is not None and fs_last.safe_to_commit is True
    assert fs_last.final_trunk_cache[0].offset == 5
    assert fs_last.final_committed_mtp_cache[0].offset == 4
    assert fs_last.pre_stop_state is not None
    assert fs_last.pre_stop_state.physical_offset == 4
    assert fs_last.pre_stop_state.committed_mtp_offset == 3
    ho_last, reason_last = gen.prepare_live_state_handover(
        fs_last, repair_prompt, require_committed_mtp_cache=True
    )
    assert ho_last is not None and reason_last == "ok_pre_stop_rewind"
    rep_last_logits = rt_last.forward_ar(
        mx.array([[70, 71]], dtype=mx.int32), cache=ho_last.trunk_cache
    )
    np.testing.assert_allclose(
        np.asarray(rep_last_logits[:, -1, :]),
        np.asarray(cold_logits[:, -1, :]),
        atol=1e-6,
    )

    # 2. Unrewindable recurrent lane (no commit_verified_window) with draft stop [4, 99]:
    #    marks pre_stop_state unavailable so repair fails closed cleanly!
    rt_norew = _DraftStopRuntime(draft_seq=[4, 99], allow_rewind=False)
    out_nr = gen.generate_mtpk(
        rt_norew,
        [1, 2],
        max_tokens=8,
        speculative_depth=2,
        sampler=SamplerConfig(temperature=0.0),
        stop_token_ids={99},
        mtp_history_policy="cycle",
        capture_final_state=True,
    )
    assert out_nr.tokens == [3, 4, 99]
    assert out_nr.final_state is not None
    assert out_nr.final_state.pre_stop_state is None
    ho_nr, reason_nr = gen.prepare_live_state_handover(out_nr.final_state, repair_prompt)
    assert ho_nr is None and reason_nr == "terminal_stop_stripped_without_pre_stop_state"


# ===========================================================================
# GROUP B: Deliverable 2 - Exact-vs-Near Full SSD Restore Selection
# ===========================================================================


class _StubSSDExactBank(SessionBank):
    """Real SessionBank with an injectable cold-tier stub matching the recorded
    314,988 / 228,995 shapes without allocating 10 GB of CPU RAM."""

    def __init__(
        self,
        *,
        ram_exact_len: int,
        cold_exact_len: int,
        ram_near_checkpoint: int | None = None,
        cold_restore_valid: bool = True,
        cold_return_partial_len: int | None = None,
        cold_uninit_recurrent: bool = False,
        cold_wrong_profile: bool = False,
        cold_missing_ring_at_exact: bool = False,
    ) -> None:
        super().__init__(max_entries=16, max_bytes=1024 * 1024 * 1024)
        self._ram_exact_len = int(ram_exact_len)
        self._cold_exact_len = int(cold_exact_len)
        self._ram_near_checkpoint = ram_near_checkpoint
        self._cold_restore_valid = cold_restore_valid
        self._cold_return_partial_len = cold_return_partial_len
        self._cold_uninit_recurrent = cold_uninit_recurrent
        self._cold_wrong_profile = cold_wrong_profile
        self._cold_missing_ring_at_exact = cold_missing_ring_at_exact
        self.ram_lease_consumed = False
        self.cold_full_restore_calls = 0
        self.ram_exact_restore_calls = 0
        self.near_restore_calls: list[int] = []

    def restore_plan(self, prompt_tokens, **kwargs) -> dict[str, Any]:
        if self._ram_exact_len > 0 and self._ram_exact_len <= len(prompt_tokens):
            return {
                "keys": {tuple(prompt_tokens[: self._ram_exact_len])},
                "reuse_tokens": self._ram_exact_len,
                "source": SimpleNamespace(prefix_len=self._ram_exact_len),
                "mode": "exact",
            }
        return {"keys": set(), "reuse_tokens": 0, "source": None, "mode": "none"}

    def cold_exact_prefix_len(self, token_ids, **kwargs) -> int:
        if self._cold_exact_len > 0 and self._cold_exact_len <= len(token_ids):
            return self._cold_exact_len
        return 0

    def _make_entry(
        self,
        token_ids: tuple[int, ...],
        *,
        source: str,
        model_path: str,
        checkpoint_pos: int | None = None,
        partial_snap_len: int | None = None,
        policy_fp: str | None = None,
    ) -> SimpleNamespace:
        rec_snap = CacheSnapshot(
            states=(None, [mx.ones((1, 8), dtype=mx.float32)]),
            meta_states=(None, None),
        )
        bounds = [(checkpoint_pos, rec_snap, None)] if checkpoint_pos else []

        def _probe(pos: int):
            best = [b for b in bounds if b[0] <= pos]
            return best[-1] if best else None

        return SimpleNamespace(
            token_ids=token_ids,
            prefix_len=len(token_ids),
            token_hash="stub",
            model_path=model_path,
            mtp_enabled=True,
            hidden_variant="post_norm",
            template_hash="tmpl",
            mtp_history_policy="cycle",
            draft_head_identity="draft",
            policy_fingerprint=policy_fp,
            trunk_fingerprint=policy_fp,
            bank_schema_version=self.bank_schema_version,
            execution_profile_digest=(
                "wrong_digest"
                if policy_fp == "WRONG_PROFILE"
                else self.execution_profile_digest
            ),
            kv_layout=self.kv_layout,
            compute_mode=self.compute_mode,
            has_recurrent=True,
            gdn_boundaries=bounds,
            recurrent_boundary_at_or_below=_probe,
            cache_source=source,
            ssd_cache_hit=(source == "ssd"),
            cache_snapshot_prefix_len=partial_snap_len,
            cache_ref=object() if source == "ram" else None,
            live_ref_only=(source == "ram"),
            boundary_aux_state={},
            lazy_kv=False,
            mtp_history_snapshot=None,
            mtp_history_cache_ref=None,
            hits=0,
        )

    def near_prefix_candidates(self, token_ids, **kwargs):
        out = []
        if (
            self._ram_near_checkpoint is not None
            and self._ram_near_checkpoint < len(token_ids)
        ):
            # A RAM entry longer than the prompt that shares up to checkpoint.
            ram_entry = self._make_entry(
                tuple(token_ids[: self._ram_near_checkpoint]) + (777, 778),
                source="ram",
                model_path=str(kwargs.get("model_path") or "/fake/qwen4"),
                checkpoint_pos=self._ram_near_checkpoint,
                policy_fp=kwargs.get("policy_fingerprint"),
            )
            out.append((ram_entry, self._ram_near_checkpoint))
        return out

    def restore_entry_prefix_cache(self, rt, entry, prefix_len, **kwargs):
        self.near_restore_calls.append(int(prefix_len))
        served_out = kwargs.get("served_out")
        b = entry.recurrent_boundary_at_or_below(prefix_len)
        if b is None:
            return None
        pt = int(b[0])
        cache = [_SyntheticKVLayer(max_len=8, dim=8), _SyntheticRecurrentLayer(dim=8)]
        cache[0].offset = pt
        cache[1].step_tokens([pt % 97 + 1])
        if isinstance(served_out, dict):
            served_out["boundary_used"] = True
            served_out["cache_offset"] = pt
        return (cache, None, "clone", pt, None)

    def restore_cold_exact(self, rt, token_ids, *, min_prefix_len: int = 0, **kwargs):
        return self.restore_cold(rt, token_ids, min_prefix_len=min_prefix_len, **kwargs)

    def restore_cold(self, rt, token_ids, **kwargs):
        self.cold_full_restore_calls += 1
        if not self._cold_restore_valid:
            return None
        n = self._cold_exact_len
        cache = [_SyntheticKVLayer(max_len=8, dim=8), _SyntheticRecurrentLayer(dim=8)]
        actual_off = (
            int(self._cold_return_partial_len)
            if self._cold_return_partial_len is not None
            else n
        )
        cache[0].offset = actual_off
        if self._cold_uninit_recurrent:
            cache[1]._state = [None, None]
        else:
            cache[1].step_tokens([n % 97 + 1])
        entry = self._make_entry(
            tuple(token_ids[:n]),
            source="ssd",
            model_path=str(rt.model_path),
            checkpoint_pos=self._ram_near_checkpoint,
            partial_snap_len=self._cold_return_partial_len,
            policy_fp="WRONG_PROFILE" if self._cold_wrong_profile else kwargs.get("policy_fingerprint"),
        )
        logits = None if (self._cold_missing_ring_at_exact and n == len(token_ids)) else mx.zeros((1, 16))
        return SessionBankRestore(
            entry=entry,
            cache=cache,
            logits=logits,
            hidden=mx.zeros((1, 1, 8)),
            restored_nbytes=1024,
            restore_mode="ssd_clone",
            cache_source="ssd",
            ssd_cache_hit=True,
            ssd_cached_tokens=n,
            ssd_restore_s=0.01,
        )

    def restore(self, rt, token_ids, **kwargs):
        self.ram_exact_restore_calls += 1
        if self._ram_exact_len <= 0:
            return None
        self.ram_lease_consumed = True
        n = self._ram_exact_len
        cache = [_SyntheticKVLayer(max_len=8, dim=8), _SyntheticRecurrentLayer(dim=8)]
        cache[0].offset = n
        cache[1].step_tokens([n % 97 + 1])
        entry = self._make_entry(
            tuple(token_ids[:n]),
            source="ram",
            model_path=str(rt.model_path),
            checkpoint_pos=None,
            policy_fp=kwargs.get("policy_fingerprint"),
        )
        return SessionBankRestore(
            entry=entry,
            cache=cache,
            logits=mx.zeros((1, 16)),
            hidden=mx.zeros((1, 1, 8)),
            restored_nbytes=512,
            restore_mode="reference_lease",
            cache_source="ram",
        )


@pytest.mark.parametrize(
    ("stored_ssd_len", "interior_ckpt", "prompt_len"),
    [
        (314_988, 249_280, 339_455),
        (228_995, 193_093, 283_364),
    ],
)
def test_complete_ssd_beats_shorter_ram_on_recorded_shapes_block_draft_and_prefill(
    monkeypatch: pytest.MonkeyPatch,
    stored_ssd_len: int,
    interior_ckpt: int,
    prompt_len: int,
):
    """Exact recorded 314,988 -> 339,455 and 228,995 -> 283,364 shapes:
    winning complete SSD prefix beats shorter RAM match + older interior
    checkpoint BEFORE consuming RAM lease, routed through FULL SSD restore."""
    # Scale down only the prompt list in memory while testing BOTH the exact
    # recorded lengths in select_exact_prefix_source AND full block-draft +
    # restore_or_prefill_prompt_state wiring!
    prompt_ids = [i % 97 for i in range(prompt_len)]
    rt = SimpleNamespace(
        model=SimpleNamespace(args=SimpleNamespace(model_type="qwen4_moe")),
        tokenizer=SimpleNamespace(eos_token_id=99, pad_token_id=None, decode=lambda toks: "ok"),
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        mtp_enabled=True,
        model_path="/fake/qwen4",
        backend_id="qwen4",
        diagnostic_counters={},
        qwen4_fixed_m4_compiled_verify=False,
        one_copy_store=False,
    )
    bank = _StubSSDExactBank(
        ram_exact_len=50_000,
        cold_exact_len=stored_ssd_len,
        ram_near_checkpoint=interior_ckpt,
        cold_restore_valid=True,
    )

    # 1. Selection compares RAM exact (50K) vs SSD complete (314.9K / 229K) BEFORE lease!
    sel = gen.select_exact_prefix_source(
        rt,
        tuple(prompt_ids),
        session_bank=bank,
        base_hidden_variant="post_norm",
        template_hash="tmpl",
        policies_to_try=("cycle",),
        draft_head_identity="draft",
        policy_fingerprint="fp",
        require_mtp_history=False,
        require_block_draft_ring=True,
    )
    assert sel.ram_exact_len == 50_000
    assert sel.cold_exact_len == stored_ssd_len
    assert sel.best_exact_len == stored_ssd_len
    assert sel.best_exact_on_ssd is True
    assert bank.ram_lease_consumed is False

    # 2. Block-drafter path routes winning complete SSD prefix through FULL restore!
    captured_bd_call: dict[str, Any] = {}

    def _fake_generate_block_draft(rt_arg, pids_arg, **kw):
        captured_bd_call["restored_length"] = kw["restored_length"]
        captured_bd_call["ssd_cache_hit"] = kw.get("ssd_cache_hit")
        captured_bd_call["cache_source"] = kw.get("cache_source")
        captured_bd_call["restored_cache_offset"] = kw["restored_cache"][0].offset
        return SimpleNamespace(
            tokens=[42], text="ok", prompt_tokens=len(pids_arg), generated_tokens=1,
            prefill_s=0.001, decode_s=0.001, total_s=0.002, rounds=1, accepted_drafts=0,
            propose_s=0.0, verify_s=0.0, commit_s=0.0, block_size=4, head="independent",
            quant_bits=4, tokens_per_round=1.0, accepted_per_round=0.0,
            propose_ms_per_round=0.0, verify_ms_per_round=0.0, commit_ms_per_round=0.0,
            native_propose_rounds=0, compiled_propose_rounds=0, eager_propose_rounds=0,
            native_verify_rounds=0, compiled_verify_rounds=0, eager_verify_rounds=1,
            extra={}, exactness_class="lossless", vision_active=False, rope_delta=0,
            ttft_s=0.001, smode_receipt=None, finish_reason="length",
        )

    fake_drafter_rt = SimpleNamespace(spec=SimpleNamespace(context_window=512))
    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda *a, **k: "/fake/drafter")
    monkeypatch.setattr(bd_pkg, "load_or_cached_block_drafter", lambda *a, **k: fake_drafter_rt)
    monkeypatch.setattr(bd_pkg, "generate_block_draft", _fake_generate_block_draft)
    monkeypatch.setattr(serve_loop, "is_block_drafter_disabled_by_env", lambda: False)

    out = gen._maybe_generate_block_draft(
        rt,
        prompt_ids,
        mode="mtp",
        max_tokens=1,
        sampler=SamplerConfig(temperature=0.0),
        seed=0,
        stop_token_ids={99},
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        smode_session=None,
        constraint=None,
        first_token_logprobs_top_k=None,
        session_bank=bank,
        session_id="sess-1",
        session_restore_mode="reference",
        session_template_hash="tmpl",
        session_draft_head_identity="draft",
        session_policy_fingerprint="fp",
        speculation_mode="block-drafter",
        store_prefix_snapshot=False,
    )
    assert out is not None
    assert captured_bd_call["restored_length"] == stored_ssd_len
    assert captured_bd_call["restored_cache_offset"] == stored_ssd_len
    assert out.stats.cached_tokens == stored_ssd_len
    assert out.stats.ssd_cache_hit is True
    assert bank.cold_full_restore_calls == 1
    assert bank.ram_lease_consumed is False
    assert bank.ram_exact_restore_calls == 0
    assert bank.near_restore_calls == []  # 249K / 193K checkpoint skipped!

    # 3. Also verify restore_or_prefill_prompt_state routes winning complete SSD
    #    prefix through FULL restore ahead of shorter RAM exact + RAM interior ckpt!
    rt_prefill = _SyntheticHybridRuntime()
    rt_prefill.model_path = "/fake/qwen4"
    scaled_prompt = [i % 97 for i in range(140)]
    bank_prefill = _StubSSDExactBank(
        ram_exact_len=30,
        cold_exact_len=110,
        ram_near_checkpoint=80,
        cold_restore_valid=True,
    )
    ps = gen.restore_or_prefill_prompt_state(
        rt_prefill,
        scaled_prompt,
        mtp_history_policy="cycle",
        session_bank=bank_prefill,
        restore_mode="reference",
        session_id="sess-prefill",
        template_hash="tmpl",
        draft_head_identity="draft",
        policy_fingerprint="fp",
        store_prefix_snapshot=False,
    )
    assert ps.cached_tokens == 110
    assert ps.ssd_cache_hit is True
    assert bank_prefill.cold_full_restore_calls == 1
    assert bank_prefill.ram_lease_consumed is False
    assert bank_prefill.ram_exact_restore_calls == 0
    assert bank_prefill.near_restore_calls == []


def test_invalid_or_partial_ssd_payload_rejected_and_falls_back_to_shorter_ram(
    monkeypatch: pytest.MonkeyPatch,
):
    """Invalid/partial SSD payloads (truncated snapshot, profile mismatch,
    uninitialized recurrent state, or decode failure) must be rejected cleanly
    without consuming the RAM lease early, falling back to RAM near checkpoint
    or shorter RAM exact match."""
    prompt_ids = [i % 53 for i in range(120)]
    rt = SimpleNamespace(
        model=SimpleNamespace(args=SimpleNamespace(model_type="qwen4_moe")),
        tokenizer=SimpleNamespace(eos_token_id=99, pad_token_id=None, decode=lambda toks: "ok"),
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        mtp_enabled=True,
        model_path="/fake/qwen4",
        backend_id="qwen4",
        diagnostic_counters={},
        qwen4_fixed_m4_compiled_verify=False,
        one_copy_store=False,
    )

    # 1. Partial/truncated SSD payload (offset 80 != prefix_len 100) -> rejected!
    partial_bank = _StubSSDExactBank(
        ram_exact_len=30,
        cold_exact_len=100,
        ram_near_checkpoint=None,
        cold_restore_valid=True,
        cold_return_partial_len=80,
    )
    assert (
        gen.restore_exact_cold_prefix(
            rt,
            tuple(prompt_ids),
            session_bank=partial_bank,
            hidden_variant="post_norm",
            template_hash="tmpl",
            mtp_history_policy="cycle",
            draft_head_identity="draft",
            policy_fingerprint="fp",
            require_mtp_history=False,
            min_prefix_len=30,
        )
        is None
    )

    # 2. Uninitialized recurrent state -> rejected!
    uninit_bank = _StubSSDExactBank(
        ram_exact_len=30, cold_exact_len=100, cold_uninit_recurrent=True
    )
    assert (
        gen.restore_exact_cold_prefix(
            rt,
            tuple(prompt_ids),
            session_bank=uninit_bank,
            hidden_variant="post_norm",
            template_hash="tmpl",
            mtp_history_policy="cycle",
            draft_head_identity="draft",
            policy_fingerprint="fp",
            require_mtp_history=False,
            min_prefix_len=30,
        )
        is None
    )

    # 3. Profile mismatch -> rejected!
    wrong_prof_bank = _StubSSDExactBank(
        ram_exact_len=30, cold_exact_len=100, cold_wrong_profile=True
    )
    assert (
        gen.restore_exact_cold_prefix(
            rt,
            tuple(prompt_ids),
            session_bank=wrong_prof_bank,
            hidden_variant="post_norm",
            template_hash="tmpl",
            mtp_history_policy="cycle",
            draft_head_identity="draft",
            policy_fingerprint="fp",
            require_mtp_history=False,
            min_prefix_len=30,
        )
        is None
    )

    # 4. End-to-end fallback on restore_or_prefill_prompt_state:
    #    (a) Corrupt SSD (100) + RAM near checkpoint (75) + shorter RAM exact (30) -> picks RAM 75!
    rt_ar = _SyntheticHybridRuntime(forced_tokens=[7], stop_token_id=99)
    rt_ar.model_path = "/fake/qwen4"
    bank_near_fb = _StubSSDExactBank(
        ram_exact_len=30,
        cold_exact_len=100,
        ram_near_checkpoint=75,
        cold_restore_valid=False,
    )
    ps_near = gen.restore_or_prefill_prompt_state(
        rt_ar,
        prompt_ids,
        mtp_history_policy="cycle",
        session_bank=bank_near_fb,
        restore_mode="reference",
        session_id="s1",
        template_hash="tmpl",
        draft_head_identity="draft",
        policy_fingerprint="fp",
        store_prefix_snapshot=False,
    )
    assert bank_near_fb.cold_full_restore_calls == 1
    assert ps_near.cached_tokens == 75
    assert bank_near_fb.ram_lease_consumed is False

    #    (b) Corrupt SSD (100) + NO RAM near checkpoint + shorter RAM exact (30) -> falls back to RAM 30!
    bank_ram_fb = _StubSSDExactBank(
        ram_exact_len=30,
        cold_exact_len=100,
        ram_near_checkpoint=None,
        cold_restore_valid=False,
    )
    ps_ram = gen.restore_or_prefill_prompt_state(
        rt_ar,
        prompt_ids,
        mtp_history_policy="cycle",
        session_bank=bank_ram_fb,
        restore_mode="reference",
        session_id="s1",
        template_hash="tmpl",
        draft_head_identity="draft",
        policy_fingerprint="fp",
        store_prefix_snapshot=False,
    )
    assert bank_ram_fb.cold_full_restore_calls == 1
    assert ps_ram.cached_tokens == 30
    assert bank_ram_fb.ram_lease_consumed is True


def test_ram_wins_without_ssd_io_and_image_unsafe_ssd_is_rejected():
    """RAM exact >= SSD exact skips SSD restore completely; SSD prefix ending
    inside an image span is rejected before tensor I/O."""
    prompt_ids = [i % 41 for i in range(100)]
    rt = _SyntheticHybridRuntime()
    rt.model_path = "/fake/qwen4"

    # RAM exact (80) >= SSD exact (60) -> zero SSD full restore calls!
    bank_ram_wins = _StubSSDExactBank(ram_exact_len=80, cold_exact_len=60)
    ps = gen.restore_or_prefill_prompt_state(
        rt,
        prompt_ids,
        mtp_history_policy="cycle",
        session_bank=bank_ram_wins,
        session_id="s1",
        template_hash="tmpl",
        draft_head_identity="draft",
        policy_fingerprint="fp",
        store_prefix_snapshot=False,
    )
    assert ps.cached_tokens == 80
    assert bank_ram_wins.cold_full_restore_calls == 0

    # SSD complete prefix landing strictly inside an image span -> rejected by select_exact_prefix_source!
    bank_img = _StubSSDExactBank(ram_exact_len=10, cold_exact_len=50)
    sel_img = gen.select_exact_prefix_source(
        rt,
        tuple(prompt_ids),
        session_bank=bank_img,
        base_hidden_variant="post_norm",
        template_hash="tmpl",
        policies_to_try=("cycle",),
        draft_head_identity="draft",
        policy_fingerprint="fp",
        vision_splice=SimpleNamespace(image_pad_token_id=999),
        inside_image=lambda ids, pos: pos == 50,
    )
    assert sel_img.cold_exact_len == 0
    assert sel_img.best_exact_on_ssd is False
    assert sel_img.best_exact_len == 10


def test_block_draft_near_prefix_routes_complete_ssd_entry_through_full_restore():
    """Directly invoking _restore_block_draft_near_prefix with a complete SSD
    entry (matched == entry_len < len(prompt_ids)) routes through validated
    full SSD restore rather than skipping or silently dropping full recurrent state."""
    prompt_ids = [i % 61 for i in range(120)]
    rt = _SyntheticHybridRuntime()
    rt.model_path = "/fake/qwen4"
    bank = _StubSSDExactBank(
        ram_exact_len=20,
        cold_exact_len=90,
        ram_near_checkpoint=60,
        cold_restore_valid=True,
    )

    def _cands_with_complete_ssd(token_ids, **kwargs):
        ssd_complete = bank._make_entry(
            tuple(token_ids[:90]),
            source="ssd",
            model_path=str(rt.model_path),
            checkpoint_pos=60,
            policy_fp="fp",
        )
        return [(ssd_complete, 90)]

    bank.near_prefix_candidates = _cands_with_complete_ssd  # type: ignore[method-assign]
    entry_out: dict[str, Any] = {}
    hit = gen._restore_block_draft_near_prefix(
        rt,
        prompt_ids,
        prompt_ids,
        session_bank=bank,
        session_id="s1",
        base_hidden_variant="post_norm",
        template_hash="tmpl",
        policies_to_try=("cycle",),
        draft_head_identity="draft",
        policy_fingerprint="fp",
        min_restore_tokens=20,
        vision_splice=None,
        inside_image=None,
        cache_factory=None,
        entry_out=entry_out,
    )
    assert hit is not None
    near_cache, restore_pt, source_label, is_ssd, _elapsed = hit
    assert restore_pt == 90  # full 90, NOT partial 60!
    assert near_cache[0].offset == 90
    assert is_ssd is True
    assert "ssd" in source_label
    assert bank.cold_full_restore_calls == 1
    assert bank.near_restore_calls == []


def test_real_v3_session_bank_and_cold_tier_selects_and_restores_longer_ssd_prefix(
    tmp_path,
):
    """End-to-end with a real V3-stamped SessionBank + real SessionBankColdTier:
    select_exact_prefix_source resolves the V3 policy fingerprint so a 32-token
    SSD entry beats a 12-token RAM entry and routes through validated full cold
    restore matching cold replay bit-for-bit."""
    from mtplx.cache_bank.cold_tier import SessionBankColdTier

    cold = SessionBankColdTier(
        base_dir=tmp_path / "cold",
        mode="on",
        max_bytes=32 * 1024 * 1024,
        min_prefix_tokens=4,
    )
    try:
        bank = SessionBank(
            max_entries=16,
            max_bytes=32 * 1024 * 1024,
            cold_tier=cold,
            execution_profile_digest="prof-v32-test",
            kv_layout="dense",
            compute_mode="lossless",
        )
        rt = _SyntheticHybridRuntime(stop_token_id=99)
        prompt = [i + 1 for i in range(40)]

        # 1. Spill a 32-token complete prefix to real SSD cold tier, then clear RAM.
        cache_32 = rt.make_cache()
        logits_32 = rt.forward_ar(mx.array([prompt[:32]], dtype=mx.int32), cache=cache_32)
        hidden_32 = mx.ones((1, 1, rt.hidden_size), dtype=mx.float32)
        entry_32 = bank.put(
            runtime=rt,
            token_ids=tuple(prompt[:32]),
            cache=cache_32,
            logits=logits_32[:, -1, :],
            hidden=hidden_32,
            hidden_variant="post_norm",
            session_id="sess-real",
            template_hash="tmpl",
            mtp_history_policy="cycle",
            draft_head_identity="draft",
            policy_fingerprint="fp-base",
        )
        assert entry_32 is not None
        assert cold.flush(timeout_s=5.0) is True
        bank.clear()

        # 2. Seed a SHORTER 12-token entry in RAM only (so RAM exact = 12, SSD exact = 32).
        bank.cold_tier = None
        cache_12 = rt.make_cache()
        logits_12 = rt.forward_ar(mx.array([prompt[:12]], dtype=mx.int32), cache=cache_12)
        bank.put(
            runtime=rt,
            token_ids=tuple(prompt[:12]),
            cache=cache_12,
            logits=logits_12[:, -1, :],
            hidden=hidden_32,
            hidden_variant="post_norm",
            session_id="sess-real",
            template_hash="tmpl",
            mtp_history_policy="cycle",
            draft_head_identity="draft",
            policy_fingerprint="fp-base",
        )
        bank.cold_tier = cold

        sel = gen.select_exact_prefix_source(
            rt,
            tuple(prompt),
            session_bank=bank,
            base_hidden_variant="post_norm",
            template_hash="tmpl",
            policies_to_try=("cycle",),
            draft_head_identity="draft",
            policy_fingerprint="fp-base",
            require_mtp_history=False,
        )
        assert sel.ram_exact_len == 12
        assert sel.cold_exact_len == 32
        assert sel.best_exact_on_ssd is True
        assert sel.best_exact_len == 32

        ps = gen.restore_or_prefill_prompt_state(
            rt,
            prompt,
            mtp_history_policy="cycle",
            session_bank=bank,
            restore_mode="clone",
            session_id="sess-real",
            template_hash="tmpl",
            draft_head_identity="draft",
            policy_fingerprint="fp-base",
            require_mtp_history=False,
            store_prefix_snapshot=False,
        )
        assert ps.cached_tokens == 32
        assert ps.ssd_cache_hit is True
        assert ps.trunk_cache[0].offset == 40

        # Verify bit-identical final logits & recurrent state vs cold prefill!
        rt_cold = _SyntheticHybridRuntime(stop_token_id=99)
        ps_cold = gen.restore_or_prefill_prompt_state(
            rt_cold,
            prompt,
            mtp_history_policy="cycle",
            session_bank=None,
            store_prefix_snapshot=False,
        )
        np.testing.assert_allclose(
            np.asarray(ps.logits), np.asarray(ps_cold.logits), atol=1e-6
        )
        np.testing.assert_allclose(
            np.asarray(ps.trunk_cache[1].state[1]),
            np.asarray(ps_cold.trunk_cache[1].state[1]),
            atol=1e-6,
        )
    finally:
        cold.close()


def test_ssd_restore_cold_exact_partial_empty_recurrent_no_reentry_and_clamped_target(
    monkeypatch: pytest.MonkeyPatch,
):
    """Covers all R1 P1 SSD findings:
    1. Calls N6's ``restore_cold_exact`` (passing inclusive ``min_prefix_len``).
    2. Rejects partial-empty recurrent layers (populated layer beside empty
       layer, or single None slot inside a recurrent pair) — NOT ``any()``.
    3. Rejects short physical attention offset (e.g. 314,987 < 314,988) with
       ZERO re-entry and ZERO double-credit on fallback (both with RAM absent
       and with a 50K RAM match preserved via ``prefer_longer_ssd=False``).
    4. Clamps ``restore_target`` at ``16140`` so a rejected SSD ``entry_len``
       end can NEVER become eligible again via ``min(matched, len(prompt)-1)``.
    """

    # 1. Partial-empty recurrent layer checks (all required recurrent layers must be populated).
    kv_ok = _SyntheticKVLayer(dim=8)
    kv_ok.offset = 100
    rec_pop = _SyntheticRecurrentLayer(dim=8)
    rec_pop.step_tokens([1])
    rec_empty = _SyntheticRecurrentLayer(dim=8)
    rec_empty._state = [None, None]
    rec_half = _SyntheticRecurrentLayer(dim=8)
    rec_half._state = [mx.ones((1, 8), dtype=mx.float32), None]

    assert gen._recurrent_entries_uninitialized([kv_ok, rec_pop, rec_empty]) is True
    assert gen._recurrent_entries_uninitialized([kv_ok, rec_pop, rec_half]) is True
    assert gen._recurrent_entries_uninitialized([kv_ok, rec_pop]) is False

    # 2. Stub exposing N6's ``restore_cold_exact`` + ``restore(..., prefer_longer_ssd=...)``
    #    returning a short-offset (advertised 314,988 vs physical 314,987) SSD payload.
    class _N6StyleSSDValidationBank(SessionBank):
        SUPPORTS_NEAR_PREFIX_MIN_RESTORE = True

        def __init__(
            self,
            *,
            ram_len: int,
            ssd_len: int,
            ssd_phys_len: int,
            interior_ckpt: int | None = None,
            alt_ssd_len: int | None = None,
        ) -> None:
            super().__init__(max_entries=16, max_bytes=1024 * 1024 * 1024)
            self._ram_len = int(ram_len)
            self._ssd_len = int(ssd_len)
            self._ssd_phys_len = int(ssd_phys_len)
            self._interior_ckpt = interior_ckpt
            self._alt_ssd_len = alt_ssd_len
            self.cold_exact_calls: list[dict[str, Any]] = []
            self.restore_calls: list[dict[str, Any]] = []
            self.near_candidate_calls: list[dict[str, Any]] = []
            self.near_ssd_full_decodes = 0
            self.record_accepted_restore_calls = 0

        def restore_plan(self, prompt_tokens, **kwargs) -> dict[str, Any]:
            if self._ram_len > 0 and self._ram_len <= len(prompt_tokens):
                return {
                    "keys": {tuple(prompt_tokens[: self._ram_len])},
                    "reuse_tokens": self._ram_len,
                    "source": SimpleNamespace(prefix_len=self._ram_len),
                    "mode": "exact",
                }
            return {"keys": set(), "reuse_tokens": 0, "source": None, "mode": "none"}

        def cold_exact_prefix_len(self, token_ids, **kwargs) -> int:
            return self._ssd_len if 0 < self._ssd_len <= len(token_ids) else 0

        def near_prefix_candidates(
            self,
            token_ids,
            *,
            min_restore_tokens: int = 0,
            excluded_exact_prefix_lens: set[int] | frozenset[int] | None = None,
            **kwargs,
        ):
            excl = frozenset(excluded_exact_prefix_lens or ())
            self.near_candidate_calls.append(
                {
                    "min_restore_tokens": int(min_restore_tokens),
                    "excluded_exact_prefix_lens": excl,
                }
            )
            out: list[tuple[Any, int]] = []
            floor = int(min_restore_tokens)
            policy_fp = kwargs.get("policy_fingerprint")
            model_path = str(kwargs.get("model_path") or "/fake/qwen4")
            if 0 < self._ssd_len < len(token_ids) and self._ssd_len > floor:
                if self._ssd_len not in excl:
                    # Only a non-excluded complete SSD entry triggers a near full decode.
                    self.near_ssd_full_decodes += 1
                    rec_snap = CacheSnapshot(
                        states=(None, [mx.ones((1, 8), dtype=mx.float32)]),
                        meta_states=(None, None),
                    )
                    bounds = (
                        [(int(self._interior_ckpt), rec_snap, None)]
                        if self._interior_ckpt
                        else []
                    )

                    def _probe(pos: int, _b=bounds):
                        best = [b for b in _b if b[0] <= pos]
                        return best[-1] if best else None

                    entry = SimpleNamespace(
                        token_ids=tuple(token_ids[: self._ssd_len]),
                        prefix_len=self._ssd_len,
                        token_hash="ssd-short",
                        model_path=model_path,
                        mtp_enabled=True,
                        hidden_variant="post_norm",
                        template_hash="tmpl",
                        mtp_history_policy="cycle",
                        draft_head_identity="draft",
                        policy_fingerprint=policy_fp,
                        trunk_fingerprint=policy_fp,
                        bank_schema_version=self.bank_schema_version,
                        execution_profile_digest=self.execution_profile_digest,
                        kv_layout=self.kv_layout,
                        compute_mode=self.compute_mode,
                        has_recurrent=True,
                        gdn_boundaries=bounds,
                        recurrent_boundary_at_or_below=_probe,
                        boundary_aux_state={},
                        cache_source="ssd",
                        ssd_cache_hit=True,
                        cache_snapshot=None,
                        cache_snapshot_prefix_len=None,
                        cache_ref=None,
                        live_ref_only=False,
                        lazy_kv=False,
                        mtp_history_snapshot=None,
                        mtp_history_cache_ref=None,
                        hits=0,
                    )
                    out.append((entry, self._ssd_len))
                elif self._interior_ckpt is not None and int(self._interior_ckpt) > floor:
                    # Excluded complete SSD entry still exposes a verified shorter interior checkpoint.
                    rec_snap = CacheSnapshot(
                        states=(None, [mx.ones((1, 8), dtype=mx.float32)]),
                        meta_states=(None, None),
                    )
                    ckpt = int(self._interior_ckpt)
                    bounds = [(ckpt, rec_snap, None)]

                    def _probe_int(pos: int, _b=bounds):
                        best = [b for b in _b if b[0] <= pos]
                        return best[-1] if best else None

                    entry = SimpleNamespace(
                        token_ids=tuple(token_ids[: self._ssd_len]),
                        prefix_len=self._ssd_len,
                        token_hash="ssd-short-interior",
                        model_path=model_path,
                        mtp_enabled=True,
                        hidden_variant="post_norm",
                        template_hash="tmpl",
                        mtp_history_policy="cycle",
                        draft_head_identity="draft",
                        policy_fingerprint=policy_fp,
                        trunk_fingerprint=policy_fp,
                        bank_schema_version=self.bank_schema_version,
                        execution_profile_digest=self.execution_profile_digest,
                        kv_layout=self.kv_layout,
                        compute_mode=self.compute_mode,
                        has_recurrent=True,
                        gdn_boundaries=bounds,
                        recurrent_boundary_at_or_below=_probe_int,
                        boundary_aux_state={},
                        cache_source="ssd",
                        ssd_cache_hit=True,
                        cache_snapshot=object(),
                        cache_snapshot_prefix_len=ckpt,
                        cache_ref=None,
                        live_ref_only=False,
                        lazy_kv=False,
                        mtp_history_snapshot=None,
                        mtp_history_cache_ref=None,
                        hits=0,
                    )
                    out.append((entry, ckpt))
            if (
                self._alt_ssd_len is not None
                and 0 < int(self._alt_ssd_len) < len(token_ids)
                and int(self._alt_ssd_len) > floor
                and int(self._alt_ssd_len) not in excl
            ):
                alt_len = int(self._alt_ssd_len)
                alt_entry = SimpleNamespace(
                    token_ids=tuple(token_ids[:alt_len]),
                    prefix_len=alt_len,
                    token_hash="ssd-alt",
                    model_path=model_path,
                    mtp_enabled=True,
                    hidden_variant="post_norm",
                    template_hash="tmpl",
                    mtp_history_policy="cycle",
                    draft_head_identity="draft",
                    policy_fingerprint=policy_fp,
                    trunk_fingerprint=policy_fp,
                    bank_schema_version=self.bank_schema_version,
                    execution_profile_digest=self.execution_profile_digest,
                    kv_layout=self.kv_layout,
                    compute_mode=self.compute_mode,
                    has_recurrent=True,
                    gdn_boundaries=[],
                    recurrent_boundary_at_or_below=lambda _pos: None,
                    boundary_aux_state={},
                    cache_source="ssd",
                    ssd_cache_hit=True,
                    cache_snapshot=object(),
                    cache_snapshot_prefix_len=None,
                    cache_ref=None,
                    live_ref_only=False,
                    lazy_kv=False,
                    mtp_history_snapshot=None,
                    mtp_history_cache_ref=None,
                    hits=0,
                )
                out.append((alt_entry, alt_len))
            return out

        def restore_entry_prefix_cache(
            self, rt, entry, prefix_len, *, commit_hit: bool = True, **kwargs
        ):
            served_out = kwargs.get("served_out")
            pt = int(prefix_len)
            if getattr(entry, "cache_snapshot_prefix_len", None) is not None:
                b = entry.recurrent_boundary_at_or_below(pt)
                if b is None:
                    return None
                pt = int(b[0])
            kv = _SyntheticKVLayer(max_len=max(8, pt + 4), dim=8)
            kv.offset = pt
            rec = _SyntheticRecurrentLayer(dim=8)
            rec.step_tokens([pt % 97 + 1])
            if isinstance(served_out, dict):
                served_out["boundary_used"] = True
                served_out["cache_offset"] = pt
            if commit_hit:
                self.record_accepted_restore_calls += 1
            return ([kv, rec], None, "clone", pt, None)

        def mark_prefix_hit(self, entry, *, source: str = "ram") -> None:
            self.record_accepted_restore_calls += 1

        def _make_short_ssd_restore(self, rt, token_ids, policy_fp):
            self.record_accepted_restore_calls += 1
            kv = _SyntheticKVLayer(max_len=8, dim=8)
            kv.offset = self._ssd_phys_len
            rec = _SyntheticRecurrentLayer(dim=8)
            rec.step_tokens([1])
            entry = SimpleNamespace(
                token_ids=tuple(token_ids[: self._ssd_len]),
                prefix_len=self._ssd_len,
                token_hash="ssd-short",
                model_path=str(rt.model_path),
                mtp_enabled=True,
                hidden_variant="post_norm",
                template_hash="tmpl",
                mtp_history_policy="cycle",
                draft_head_identity="draft",
                policy_fingerprint=policy_fp,
                trunk_fingerprint=policy_fp,
                bank_schema_version=self.bank_schema_version,
                execution_profile_digest=self.execution_profile_digest,
                kv_layout=self.kv_layout,
                compute_mode=self.compute_mode,
                has_recurrent=True,
                gdn_boundaries=[],
                boundary_aux_state={},
                cache_source="ssd",
                ssd_cache_hit=True,
                cache_snapshot_prefix_len=None,
                lazy_kv=False,
            )
            return SessionBankRestore(
                entry=entry,
                cache=[kv, rec],
                logits=mx.zeros((1, 16)),
                hidden=mx.zeros((1, 1, 8)),
                restored_nbytes=1024,
                restore_mode="ssd_clone",
                cache_source="ssd",
                ssd_cache_hit=True,
                ssd_cached_tokens=self._ssd_len,
                ssd_restore_s=0.01,
            )

        def restore_cold_exact(self, rt, token_ids, *, min_prefix_len: int = 0, **kwargs):
            self.cold_exact_calls.append({"min_prefix_len": min_prefix_len, **kwargs})
            return self._make_short_ssd_restore(rt, token_ids, kwargs.get("policy_fingerprint"))

        def restore(self, rt, token_ids, *, prefer_longer_ssd: bool = True, **kwargs):
            self.restore_calls.append({"prefer_longer_ssd": prefer_longer_ssd, **kwargs})
            if self._ram_len > 0:
                if prefer_longer_ssd:
                    return self._make_short_ssd_restore(
                        rt, token_ids, kwargs.get("policy_fingerprint")
                    )
                kv = _SyntheticKVLayer(max_len=8, dim=8)
                kv.offset = self._ram_len
                rec = _SyntheticRecurrentLayer(dim=8)
                rec.step_tokens([1])
                entry = SimpleNamespace(
                    token_ids=tuple(token_ids[: self._ram_len]),
                    prefix_len=self._ram_len,
                    token_hash="ram-ok",
                    model_path=str(rt.model_path),
                    mtp_enabled=True,
                    hidden_variant="post_norm",
                    template_hash="tmpl",
                    mtp_history_policy="cycle",
                    draft_head_identity="draft",
                    policy_fingerprint=kwargs.get("policy_fingerprint"),
                    trunk_fingerprint=kwargs.get("policy_fingerprint"),
                    bank_schema_version=self.bank_schema_version,
                    execution_profile_digest=self.execution_profile_digest,
                    kv_layout=self.kv_layout,
                    compute_mode=self.compute_mode,
                    has_recurrent=True,
                    gdn_boundaries=[],
                    boundary_aux_state={},
                    cache_source="ram",
                    ssd_cache_hit=False,
                    lazy_kv=False,
                )
                return SessionBankRestore(
                    entry=entry,
                    cache=[kv, rec],
                    logits=mx.zeros((1, 16)),
                    hidden=mx.zeros((1, 1, 8)),
                    restored_nbytes=512,
                    restore_mode="reference_lease",
                    cache_source="ram",
                )
            # RAM absent -> general restore's cold_fallback would retry the SAME corrupt SSD!
            return self._make_short_ssd_restore(rt, token_ids, kwargs.get("policy_fingerprint"))

    # (A) Block-draft caller: RAM absent + short-offset SSD (314,987 vs 314,988)
    #     -> rejects SSD, SKIPS general restore (no re-entry, no double-credit)!
    prompt_big = [i % 97 for i in range(339_455)]
    rt_bd = SimpleNamespace(
        model=SimpleNamespace(args=SimpleNamespace(model_type="qwen4_moe")),
        tokenizer=SimpleNamespace(eos_token_id=99, pad_token_id=None, decode=lambda toks: "ok"),
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        mtp_enabled=True,
        model_path="/fake/qwen4",
        backend_id="qwen4",
        diagnostic_counters={},
        qwen4_fixed_m4_compiled_verify=False,
        one_copy_store=False,
    )
    captured_bd: dict[str, Any] = {}

    def _fake_gen_bd(rt_arg, pids_arg, **kw):
        captured_bd["restored_length"] = kw["restored_length"]
        captured_bd["ssd_cache_hit"] = kw.get("ssd_cache_hit")
        return SimpleNamespace(
            tokens=[42], text="ok", prompt_tokens=len(pids_arg), generated_tokens=1,
            prefill_s=0.001, decode_s=0.001, total_s=0.002, rounds=1, accepted_drafts=0,
            propose_s=0.0, verify_s=0.0, commit_s=0.0, block_size=4, head="independent",
            quant_bits=4, tokens_per_round=1.0, accepted_per_round=0.0,
            propose_ms_per_round=0.0, verify_ms_per_round=0.0, commit_ms_per_round=0.0,
            native_propose_rounds=0, compiled_propose_rounds=0, eager_propose_rounds=0,
            native_verify_rounds=0, compiled_verify_rounds=0, eager_verify_rounds=1,
            extra={}, exactness_class="lossless", vision_active=False, rope_delta=0,
            ttft_s=0.001, smode_receipt=None, finish_reason="length",
        )

    fake_drafter_rt = SimpleNamespace(spec=SimpleNamespace(context_window=512))
    monkeypatch.setattr(bd_pkg, "resolve_block_draft_path", lambda *a, **k: "/fake/drafter", raising=False)
    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda *a, **k: "/fake/drafter")
    monkeypatch.setattr(bd_pkg, "load_or_cached_block_drafter", lambda *a, **k: fake_drafter_rt)
    monkeypatch.setattr(bd_pkg, "generate_block_draft", _fake_gen_bd)
    monkeypatch.setattr(serve_loop, "is_block_drafter_disabled_by_env", lambda: False)

    bank_no_ram = _N6StyleSSDValidationBank(ram_len=0, ssd_len=314_988, ssd_phys_len=314_987)
    out_no_ram = gen._maybe_generate_block_draft(
        rt_bd,
        prompt_big,
        mode="mtp",
        max_tokens=1,
        sampler=SamplerConfig(temperature=0.0),
        seed=0,
        stop_token_ids={99},
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        smode_session=None,
        constraint=None,
        first_token_logprobs_top_k=None,
        session_bank=bank_no_ram,
        session_id="s-noram",
        session_restore_mode="reference",
        session_template_hash="tmpl",
        session_draft_head_identity="draft",
        session_policy_fingerprint="fp",
        speculation_mode="block-drafter",
        store_prefix_snapshot=False,
    )
    assert out_no_ram is not None
    assert captured_bd["restored_length"] == 0
    assert not captured_bd.get("ssd_cache_hit")
    assert out_no_ram.stats.ssd_cache_hit is False
    assert len(bank_no_ram.cold_exact_calls) == 1
    assert bank_no_ram.restore_calls == []  # NO fallback retry of rejected SSD!
    assert bank_no_ram.record_accepted_restore_calls == 1  # ZERO double-credit!
    assert bank_no_ram.near_ssd_full_decodes == 0  # Excluded complete SSD NOT decoded again!
    # Exactly 2 near scans: pre-near at 314,988 and fallback at 0 (NO redundant final scan at 17702!).
    assert [c["min_restore_tokens"] for c in bank_no_ram.near_candidate_calls] == [314_988, 0]
    assert 314_988 in bank_no_ram.near_candidate_calls[1]["excluded_exact_prefix_lens"]

    # (B) Block-draft caller: 50K RAM present + short-offset SSD (314,987 vs 314,988)
    #     -> calls restore_cold_exact with min_prefix_len=50_001, rejects SSD, falls
    #     back to restore(..., prefer_longer_ssd=False) preserving the 50K RAM entry!
    bank_with_ram = _N6StyleSSDValidationBank(
        ram_len=50_000, ssd_len=314_988, ssd_phys_len=314_987
    )
    out_ram = gen._maybe_generate_block_draft(
        rt_bd,
        prompt_big,
        mode="mtp",
        max_tokens=1,
        sampler=SamplerConfig(temperature=0.0),
        seed=0,
        stop_token_ids={99},
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        smode_session=None,
        constraint=None,
        first_token_logprobs_top_k=None,
        session_bank=bank_with_ram,
        session_id="s-ram",
        session_restore_mode="reference",
        session_template_hash="tmpl",
        session_draft_head_identity="draft",
        session_policy_fingerprint="fp",
        speculation_mode="block-drafter",
        store_prefix_snapshot=False,
    )
    assert out_ram is not None
    assert captured_bd["restored_length"] == 50_000
    assert not captured_bd.get("ssd_cache_hit")
    assert out_ram.stats.ssd_cache_hit is False
    assert len(bank_with_ram.cold_exact_calls) == 1
    assert bank_with_ram.cold_exact_calls[0].get("min_prefix_len") == 50_001
    assert len(bank_with_ram.restore_calls) == 1
    assert bank_with_ram.restore_calls[0]["prefer_longer_ssd"] is False
    assert bank_with_ram.record_accepted_restore_calls == 1  # ZERO double-credit!
    assert bank_with_ram.near_ssd_full_decodes == 0
    # Exactly 2 near scans: pre-near at 314,988 and fallback at 50,000 (NO redundant scan at 17702!).
    assert [c["min_restore_tokens"] for c in bank_with_ram.near_candidate_calls] == [314_988, 50_000]
    assert 314_988 in bank_with_ram.near_candidate_calls[1]["excluded_exact_prefix_lens"]

    # (C) Ordinary prefill caller (restore_or_prefill_prompt_state): RAM absent +
    #     short-offset SSD (109 vs 110) -> rejects, skips restore(), cold prefills!
    rt_pf = _SyntheticHybridRuntime(stop_token_id=99)
    rt_pf.model_path = "/fake/qwen4"
    bank_pf_noram = _N6StyleSSDValidationBank(ram_len=0, ssd_len=110, ssd_phys_len=109)
    ps_cold = gen.restore_or_prefill_prompt_state(
        rt_pf,
        [i % 53 for i in range(140)],
        mtp_history_policy="cycle",
        session_bank=bank_pf_noram,
        restore_mode="reference",
        session_id="s-pf",
        template_hash="tmpl",
        draft_head_identity="draft",
        policy_fingerprint="fp",
        store_prefix_snapshot=False,
    )
    assert ps_cold.cached_tokens == 0
    assert ps_cold.ssd_cache_hit is False
    assert len(bank_pf_noram.cold_exact_calls) == 1
    assert bank_pf_noram.restore_calls == []
    assert bank_pf_noram.record_accepted_restore_calls == 1
    assert bank_pf_noram.near_ssd_full_decodes == 0
    # Exactly 2 near scans: pre-near at 110 and fallback at 0 (NO redundant final scan at 12594!).
    assert [c["min_restore_tokens"] for c in bank_pf_noram.near_candidate_calls] == [110, 0]
    assert 110 in bank_pf_noram.near_candidate_calls[1]["excluded_exact_prefix_lens"]

    # (C1b) Rejected complete SSD entry (228,995) STILL permits a verified shorter
    #       interior checkpoint (193,093) OR an alternate eligible SSD entry (200,000)
    #       across BOTH block-draft and ordinary prefill lanes without re-decoding 228,995!
    bank_bd_interior = _N6StyleSSDValidationBank(
        ram_len=50_000, ssd_len=228_995, ssd_phys_len=228_994, interior_ckpt=193_093
    )
    out_bd_int = gen._maybe_generate_block_draft(
        rt_bd,
        prompt_big[:283_364],
        mode="mtp",
        max_tokens=1,
        sampler=SamplerConfig(temperature=0.0),
        seed=0,
        stop_token_ids={99},
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        smode_session=None,
        constraint=None,
        first_token_logprobs_top_k=None,
        session_bank=bank_bd_interior,
        session_id="s-int",
        session_restore_mode="reference",
        session_template_hash="tmpl",
        session_draft_head_identity="draft",
        session_policy_fingerprint="fp",
        speculation_mode="block-drafter",
        store_prefix_snapshot=False,
    )
    assert out_bd_int is not None
    assert captured_bd["restored_length"] == 193_093
    assert bank_bd_interior.near_ssd_full_decodes == 0
    assert len(bank_bd_interior.cold_exact_calls) == 1
    assert bank_bd_interior.restore_calls == []

    bank_bd_alt = _N6StyleSSDValidationBank(
        ram_len=50_000, ssd_len=228_995, ssd_phys_len=228_994, alt_ssd_len=200_000
    )
    out_bd_alt = gen._maybe_generate_block_draft(
        rt_bd,
        prompt_big[:283_364],
        mode="mtp",
        max_tokens=1,
        sampler=SamplerConfig(temperature=0.0),
        seed=0,
        stop_token_ids={99},
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        smode_session=None,
        constraint=None,
        first_token_logprobs_top_k=None,
        session_bank=bank_bd_alt,
        session_id="s-alt",
        session_restore_mode="reference",
        session_template_hash="tmpl",
        session_draft_head_identity="draft",
        session_policy_fingerprint="fp",
        speculation_mode="block-drafter",
        store_prefix_snapshot=False,
    )
    assert out_bd_alt is not None
    assert captured_bd["restored_length"] == 200_000
    assert bank_bd_alt.near_ssd_full_decodes == 0
    assert len(bank_bd_alt.cold_exact_calls) == 1
    assert bank_bd_alt.restore_calls == []

    bank_pf_alt = _N6StyleSSDValidationBank(
        ram_len=20, ssd_len=110, ssd_phys_len=109, alt_ssd_len=90
    )
    ps_pf_alt = gen.restore_or_prefill_prompt_state(
        rt_pf,
        [i % 53 for i in range(140)],
        mtp_history_policy="cycle",
        session_bank=bank_pf_alt,
        restore_mode="reference",
        session_id="s-pf-alt",
        template_hash="tmpl",
        draft_head_identity="draft",
        policy_fingerprint="fp",
        store_prefix_snapshot=False,
    )
    assert ps_pf_alt.cached_tokens == 90
    assert bank_pf_alt.near_ssd_full_decodes == 0
    assert len(bank_pf_alt.cold_exact_calls) == 1
    assert bank_pf_alt.restore_calls == []

    # (C2) Even if a legacy bank without ``prefer_longer_ssd`` returns the short-offset
    #      SSD payload (228,994 < 228,995) from general ``restore()``, BOTH block-draft
    #      (16962) and ordinary prefill (11753) MUST reject it!
    class _LegacySneakyFallbackBank(_N6StyleSSDValidationBank):
        def restore(self, rt, token_ids, **kwargs):
            # Ignore prefer_longer_ssd and return the corrupt short-offset SSD payload!
            self.restore_calls.append(dict(kwargs))
            return self._make_short_ssd_restore(rt, token_ids, kwargs.get("policy_fingerprint"))

    bank_sneaky_bd = _LegacySneakyFallbackBank(ram_len=50, ssd_len=110, ssd_phys_len=109)
    out_sneaky = gen._maybe_generate_block_draft(
        rt_bd,
        [i % 53 for i in range(140)],
        mode="mtp",
        max_tokens=1,
        sampler=SamplerConfig(temperature=0.0),
        seed=0,
        stop_token_ids={99},
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        smode_session=None,
        constraint=None,
        first_token_logprobs_top_k=None,
        session_bank=bank_sneaky_bd,
        session_id="s-sneaky",
        session_restore_mode="reference",
        session_template_hash="tmpl",
        session_draft_head_identity="draft",
        session_policy_fingerprint="fp",
        speculation_mode="block-drafter",
        store_prefix_snapshot=False,
    )
    assert out_sneaky is not None
    assert captured_bd["restored_length"] == 0  # Rejected sneaky 109/110 SSD payload!
    assert out_sneaky.stats.ssd_cache_hit is False

    bank_sneaky_pf = _LegacySneakyFallbackBank(ram_len=50, ssd_len=110, ssd_phys_len=109)
    ps_sneaky = gen.restore_or_prefill_prompt_state(
        rt_pf,
        [i % 53 for i in range(140)],
        mtp_history_policy="cycle",
        session_bank=bank_sneaky_pf,
        restore_mode="reference",
        session_id="s-sneaky-pf",
        template_hash="tmpl",
        draft_head_identity="draft",
        policy_fingerprint="fp",
        store_prefix_snapshot=False,
    )
    assert ps_sneaky.cached_tokens == 0
    assert ps_sneaky.ssd_cache_hit is False

    # (D) Clamped restore_target in _restore_block_draft_near_prefix (16140):
    #     SSD entry of length 90 fails full restore and carries checkpoints at
    #     BOTH 60 (strict interior) and 90 (the rejected end!). Clamping existing
    #     restore_target keeps 89 (NOT overwritten to 90!), so only 60 is eligible,
    #     and when only 90 exists it returns None!
    prompt_120 = [i % 61 for i in range(120)]
    bank_clamp = _StubSSDExactBank(
        ram_exact_len=20,
        cold_exact_len=90,
        ram_near_checkpoint=60,
        cold_restore_valid=False,
    )
    rec_snap = CacheSnapshot(
        states=(None, [mx.ones((1, 8), dtype=mx.float32)]),
        meta_states=(None, None),
    )

    def _entry_with_bounds(bounds_list):
        e = bank_clamp._make_entry(
            tuple(prompt_120[:90]),
            source="ssd",
            model_path=str(rt_pf.model_path),
            checkpoint_pos=None,
            policy_fp="fp",
        )
        e.gdn_boundaries = bounds_list

        def _probe(pos: int):
            best = [b for b in bounds_list if b[0] <= pos]
            return best[-1] if best else None

        e.recurrent_boundary_at_or_below = _probe
        return e

    # With BOTH 60 and 90 checkpoints: rejected 90 end is excluded; interior 60 wins!
    e_both = _entry_with_bounds([(60, rec_snap, None), (90, rec_snap, None)])
    bank_clamp.near_prefix_candidates = lambda tids, **kw: [(e_both, 90)]  # type: ignore[method-assign]
    hit_interior = gen._restore_block_draft_near_prefix(
        rt_pf,
        prompt_120,
        prompt_120,
        session_bank=bank_clamp,
        session_id="s-clamp",
        base_hidden_variant="post_norm",
        template_hash="tmpl",
        policies_to_try=("cycle",),
        draft_head_identity="draft",
        policy_fingerprint="fp",
        min_restore_tokens=20,
        vision_splice=None,
        inside_image=None,
        cache_factory=None,
        rejected_ssd_lengths={90},
    )
    assert hit_interior is not None
    assert hit_interior[1] == 60  # interior 60 ONLY, NEVER rejected 90!
    assert bank_clamp.cold_full_restore_calls == 0  # already in rejected_ssd_lengths!

    # With ONLY a checkpoint at the rejected end (90): returns None!
    e_end_only = _entry_with_bounds([(90, rec_snap, None)])
    bank_clamp.near_prefix_candidates = lambda tids, **kw: [(e_end_only, 90)]  # type: ignore[method-assign]
    hit_none = gen._restore_block_draft_near_prefix(
        rt_pf,
        prompt_120,
        prompt_120,
        session_bank=bank_clamp,
        session_id="s-clamp2",
        base_hidden_variant="post_norm",
        template_hash="tmpl",
        policies_to_try=("cycle",),
        draft_head_identity="draft",
        policy_fingerprint="fp",
        min_restore_tokens=20,
        vision_splice=None,
        inside_image=None,
        cache_factory=None,
        rejected_ssd_lengths={90},
    )
    assert hit_none is None


@pytest.mark.parametrize("lane", ["prefill", "block"])
@pytest.mark.parametrize(
    ("fault", "qsa"),
    [
        ("valid", True),
        ("short", True),
        ("extra", True),
        ("empty", True),
        ("partial", True),
        ("partial-bad", True),
        ("extra", False),
    ],
)
def test_ssd_r2_fault_matrix_exact_offset_recurrent_and_no_repeat_decodes(
    monkeypatch: pytest.MonkeyPatch,
    lane: str,
    fault: str,
    qsa: bool,
):
    """Covers all R2 SSD P1 findings across BOTH ordinary prefill and block-draft:
    1. Exact logical KV offset equality for BOTH RAM and SSD full restores (rejecting
       extra/promoted 1,025-row entries while keeping spare capacity separate from offset).
    2. Ordinary near-prefix prefill AND block-draft reject empty/partial-empty required
       recurrent layers before forwarding and with ZERO hit credit via commit_hit=False.
    3. Rejected complete SSD entries are never re-decoded by redundant near scans or
       missing exclusions, while valid complete and valid partial checkpoints still win.
    """
    from mlx_lm.models.cache import ArraysCache, KVCache
    from mtplx.cache_bank import codec, cold_tier
    from mtplx.cache_state import snapshot_cache, snapshot_untrimmable_cache
    from mtplx.models.qwen4_exp import QSACache

    class _Done(BaseException):
        pass

    def _make(n: int = 0, *, missing: bool = False, extra_cap: int = 0):
        kv = QSACache(4) if qsa else KVCache()
        if n:
            x = mx.zeros((1, 1, n, 1))
            kv.state = (x, x, x[:, 0], x[:, 0, : n // 4]) if qsa else (x, x)
            if extra_cap > 0 and not qsa:
                # Spare backing capacity must remain independent of logical offset!
                pad = mx.zeros((1, 1, n + extra_cap, 1))
                kv.keys = pad
                kv.values = pad
                kv.offset = n
        a, b = ArraysCache(2), ArraysCache(2)
        a.state = [mx.ones((1, 2)), mx.ones((1, 2))]
        b.state = [None, None] if missing else list(a.state)
        return [kv, a, b]

    rt = _SyntheticHybridRuntime()
    rt.model.args.model_type = "qwen4_moe"
    rt.one_copy_store = qsa
    rt.make_cache = _make  # type: ignore[method-assign]

    ids = tuple(1 + i % 107 for i in range(1152))
    prompt = list(ids)
    partial = fault.startswith("partial")
    if partial:
        prompt[1023] = 999

    logits, hidden = mx.ones((1, 16)), mx.ones((1, 1, 2))
    events: list[Any] = []
    exact_decodes = 0
    near_full_decodes = 0
    hits = 0

    class _FaultMatrixBank(SessionBank):
        SUPPORTS_NEAR_PREFIX_MIN_RESTORE = True

        def __init__(self) -> None:
            super().__init__(max_entries=8, max_bytes=2**26)
            self._promoted_extra_in_ram = False
            self._bounds = (
                [(768, snapshot_untrimmable_cache(_make(768, missing=(fault == "partial-bad"))), None)]
                if partial
                else []
            )
            n = 1024 + {"short": -1, "extra": 1}.get(fault, 0)
            self._enc = codec.encode_payload(
                cache_snapshot=snapshot_cache(_make(n, missing=(fault == "empty"))),
                logits=logits,
                hidden=hidden,
                mtp_history_snapshot=None,
                gdn_boundaries=self._bounds,
                has_recurrent=True,
            )

        def _ram_256_entry(self):
            c256 = _make(256, extra_cap=64)
            snap256 = snapshot_cache(c256)
            return SimpleNamespace(
                token_ids=ids[:256],
                prefix_len=256,
                token_hash="ram-256",
                session_id="s",
                model_path=str(rt.model_path),
                mtp_enabled=True,
                hidden_variant="post_norm",
                template_hash=None,
                mtp_history_policy="cycle",
                draft_head_identity=None,
                policy_fingerprint=None,
                trunk_fingerprint=None,
                bank_schema_version=self.bank_schema_version,
                execution_profile_digest=self.execution_profile_digest,
                kv_layout=self.kv_layout,
                compute_mode=self.compute_mode,
                has_recurrent=True,
                gdn_boundaries=[(256, snapshot_untrimmable_cache(c256), None)],
                cache_snapshot=snap256,
                cache_snapshot_prefix_len=None,
                cache_source="ram",
                ssd_cache_hit=False,
                lazy_kv=False,
                hits=0,
            ), c256

        def restore_plan(self, prompt_tokens, **kwargs) -> dict[str, Any]:
            if len(prompt_tokens) >= 256 and tuple(prompt_tokens[:256]) == ids[:256]:
                return {
                    "keys": {ids[:256]},
                    "reuse_tokens": 256,
                    "source": SimpleNamespace(prefix_len=256),
                    "mode": "exact",
                }
            return {"keys": set(), "reuse_tokens": 0, "source": None, "mode": "none"}

        def cold_exact_prefix_len(self, token_ids, **kwargs) -> int:
            return 1024 if (len(token_ids) >= 1024 and tuple(token_ids[:1024]) == ids[:1024]) else 0

        def restore_cold_exact(self, runtime, token_ids, *, min_prefix_len: int = 0, **kwargs):
            nonlocal exact_decodes, hits
            if not (len(token_ids) >= 1024 and tuple(token_ids[:1024]) == ids[:1024]):
                return None
            if 1024 < int(min_prefix_len):
                return None
            exact_decodes += 1
            events.append("exact")
            dec = codec.decode_payload(self._enc.spec, self._enc.tensors.__getitem__, include_gdn_boundaries=True)
            cache = _make(0)
            from mtplx.cache_state import restore_cache as _rc

            _rc(cache, dec.cache_snapshot, restore_meta_state=True)
            if fault == "short":
                return None
            if fault == "extra" and not qsa:
                # Simulate a bank that promoted the 1,025-row SSD entry into RAM before N3 validates.
                self._promoted_extra_in_ram = True
            if fault == "valid":
                hits += 1
                events.append("hit")
            entry = SimpleNamespace(
                token_ids=ids[:1024],
                prefix_len=1024,
                token_hash="ssd-1024",
                _cold_entry_id="e",
                model_path=str(runtime.model_path),
                mtp_enabled=True,
                hidden_variant="post_norm",
                template_hash=None,
                mtp_history_policy="cycle",
                draft_head_identity=None,
                policy_fingerprint=None,
                trunk_fingerprint=None,
                bank_schema_version=self.bank_schema_version,
                execution_profile_digest=self.execution_profile_digest,
                kv_layout=self.kv_layout,
                compute_mode=self.compute_mode,
                has_recurrent=True,
                gdn_boundaries=list(dec.gdn_boundaries or ()),
                cache_snapshot=dec.cache_snapshot,
                cache_snapshot_prefix_len=None,
                cache_source="ssd",
                ssd_cache_hit=True,
                lazy_kv=False,
                hits=0,
            )
            return SessionBankRestore(
                entry=entry,
                cache=cache,
                logits=logits,
                hidden=hidden,
                restored_nbytes=self._enc.nbytes,
                restore_mode="ssd_clone",
                cache_source="ssd",
                ssd_cache_hit=True,
                ssd_cached_tokens=1024,
                ssd_restore_s=0.001,
            )

        def near_prefix_candidates(
            self,
            token_ids,
            *,
            min_restore_tokens: int = 0,
            excluded_exact_prefix_lens: set[int] | frozenset[int] | None = None,
            **kwargs,
        ):
            nonlocal near_full_decodes
            excl = frozenset(excluded_exact_prefix_lens or ())
            floor = int(min_restore_tokens)
            if partial and 768 > floor:
                events.append("near")
                dec = codec.decode_payload(self._enc.spec, self._enc.tensors.__getitem__, include_gdn_boundaries=True)
                bounds = list(dec.gdn_boundaries or ())

                def _probe(pos: int, _b=bounds):
                    best = [b for b in _b if b[0] <= pos]
                    return best[-1] if best else None

                entry = SimpleNamespace(
                    token_ids=ids[:1024],
                    prefix_len=1024,
                    token_hash="ssd-partial",
                    _cold_entry_id="e",
                    model_path=str(rt.model_path),
                    mtp_enabled=True,
                    hidden_variant="post_norm",
                    template_hash=None,
                    mtp_history_policy="cycle",
                    draft_head_identity=None,
                    policy_fingerprint=None,
                    trunk_fingerprint=None,
                    bank_schema_version=self.bank_schema_version,
                    execution_profile_digest=self.execution_profile_digest,
                    kv_layout=self.kv_layout,
                    compute_mode=self.compute_mode,
                    has_recurrent=True,
                    gdn_boundaries=bounds,
                    recurrent_boundary_at_or_below=_probe,
                    boundary_aux_state={},
                    cache_snapshot=dec.cache_snapshot,
                    cache_snapshot_prefix_len=768,
                    cache_source="ssd",
                    ssd_cache_hit=True,
                    cache_ref=None,
                    live_ref_only=False,
                    lazy_kv=False,
                    mtp_history_snapshot=None,
                    mtp_history_cache_ref=None,
                    hits=0,
                )
                return [(entry, 1023)]
            if not partial and 1024 > floor and 1024 not in excl:
                near_full_decodes += 1
                events.append("near")
            return []

        def restore_entry_prefix_cache(
            self, runtime, entry, prefix_len, *, commit_hit: bool = True, **kwargs
        ):
            served_out = kwargs.get("served_out")
            b = entry.recurrent_boundary_at_or_below(int(prefix_len))
            if b is None:
                return None
            pt, bsnap, bhid = int(b[0]), b[1], b[2]
            cache = _make(pt)
            from mtplx.cache_state import restore_cache as _rc

            _rc(cache, bsnap, restore_meta_state=True)
            if isinstance(served_out, dict):
                served_out["boundary_used"] = True
                served_out["cache_offset"] = pt
            if commit_hit:
                nonlocal hits
                hits += 1
                events.append("hit")
            return (cache, None, "clone", pt, bhid)

        def mark_prefix_hit(self, entry, *, source: str = "ram") -> None:
            nonlocal hits
            hits += 1
            events.append("hit")

        def restore(self, runtime, token_ids, *, prefer_longer_ssd: bool = True, **kwargs):
            if self._promoted_extra_in_ram:
                # Promoted corrupt 1,025-row entry labeled RAM must STILL be rejected by N3!
                bad_cache = _make(1025)
                bad_entry = SimpleNamespace(
                    token_ids=ids[:1024],
                    prefix_len=1024,
                    token_hash="ram-promoted-extra",
                    session_id="s",
                    model_path=str(runtime.model_path),
                    mtp_enabled=True,
                    hidden_variant="post_norm",
                    template_hash=None,
                    mtp_history_policy="cycle",
                    draft_head_identity=None,
                    policy_fingerprint=None,
                    trunk_fingerprint=None,
                    bank_schema_version=self.bank_schema_version,
                    execution_profile_digest=self.execution_profile_digest,
                    kv_layout=self.kv_layout,
                    compute_mode=self.compute_mode,
                    has_recurrent=True,
                    gdn_boundaries=[],
                    cache_snapshot_prefix_len=None,
                    cache_source="ram",
                    ssd_cache_hit=False,
                    lazy_kv=False,
                )
                return SessionBankRestore(
                    entry=bad_entry,
                    cache=bad_cache,
                    logits=logits,
                    hidden=hidden,
                    restored_nbytes=1024,
                    restore_mode="clone",
                    cache_source="ram",
                )
            ram_entry, c256 = self._ram_256_entry()
            return SessionBankRestore(
                entry=ram_entry,
                cache=c256,
                logits=logits,
                hidden=hidden,
                restored_nbytes=512,
                restore_mode="reference_lease",
                cache_source="ram",
            )

    bank = _FaultMatrixBank()
    result: dict[str, Any] = {}

    def _stop(cache, cached_len):
        result["cached"] = int(cached_len)
        result["cursor"] = None if cache is None else int(cache[0].offset)
        result["empty"] = False if cache is None else gen._recurrent_entries_uninitialized(cache)
        raise _Done

    try:
        if lane == "prefill":
            cached_seen = [0]

            def _sink(p):
                if p.get("cached_tokens"):
                    cached_seen[0] = int(p["cached_tokens"])

            rt.forward_ar = lambda *a, cache, **kw: _stop(cache, cached_seen[0])
            gen.restore_or_prefill_prompt_state(
                rt,
                prompt,
                session_bank=bank,
                session_id="s",
                restore_mode="reference",
                require_mtp_history=False,
                store_prefix_snapshot=False,
                prefill_callback=_sink,
            )
        else:
            monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda *a, **k: "/fake/drafter")
            monkeypatch.setattr(
                bd_pkg,
                "load_or_cached_block_drafter",
                lambda *a, **k: SimpleNamespace(spec=SimpleNamespace(context_window=512)),
            )
            monkeypatch.setattr(
                bd_pkg,
                "generate_block_draft",
                lambda *a, **kw: _stop(kw["restored_cache"], kw["restored_length"]),
            )
            monkeypatch.setattr(serve_loop, "is_block_drafter_disabled_by_env", lambda: False)
            gen._maybe_generate_block_draft(
                rt,
                prompt,
                mode="mtp",
                max_tokens=1,
                sampler=SamplerConfig(temperature=0.0),
                seed=0,
                stop_token_ids={99},
                token_callback=None,
                prefill_callback=None,
                vision_splice=None,
                smode_session=None,
                constraint=None,
                first_token_logprobs_top_k=None,
                session_bank=bank,
                session_id="s",
                session_restore_mode="reference",
                speculation_mode="block-drafter",
                store_prefix_snapshot=False,
            )
    except _Done:
        pass
    else:
        raise AssertionError(f"Expected intercept on {lane}/{fault}/{qsa}, events={events}")

    assert result["empty"] is False
    assert near_full_decodes == 0
    if fault == "valid":
        assert result["cached"] == 1024
        assert result["cursor"] == 1024
        assert exact_decodes == 1
        assert hits == 1
    elif fault == "partial":
        assert result["cached"] == 768
        assert result["cursor"] == 768
        assert exact_decodes == 0
        assert hits == 1
    elif fault == "partial-bad":
        assert result["cached"] == 256
        assert result["cursor"] == 256
        assert exact_decodes == 0
        assert hits == 0
    elif fault == "extra" and not qsa:
        # Promoted 1,025-row RAM entry MUST be rejected (never cached=1024 / cursor=1025)!
        assert result["cached"] == 0
        assert result["cursor"] in (0, None)
        assert exact_decodes == 1
        assert hits == 0
    else:
        # short / extra(QSA) / empty: rejected once, zero repeat decodes, RAM 256 wins!
        assert result["cached"] == 256
        assert result["cursor"] == 256
        assert exact_decodes == 1
        assert hits == 0


def test_text_only_finalization_o1_zero_full_sequence_rescan_and_no_duplicate_tuple(
    monkeypatch: pytest.MonkeyPatch,
):
    """Ordinary text-only finalization across block-draft, AR, and MTP MUST NOT
    run O(L) Python image-key scans or slice duplicate pre-stop tuples:
    ``vision_pad_count=0`` in O(1), ``pre_stop_state.content_token_ids is None``
    with integer ``pre_stop_len``, and real VisionSplice reads pad count in O(1)."""
    from mtplx.vision.splice import VisionSplice

    scan_calls = 0

    def _forbid_scan(*args, **kwargs):
        nonlocal scan_calls
        scan_calls += 1
        raise AssertionError("O(L) _count_content_image_pads must not run here!")

    monkeypatch.setattr(gen, "_count_content_image_pads", _forbid_scan)

    # 1. O(1) helper check on text-only and real VisionSplice.
    assert gen._vision_pad_count_from_splice(None) == 0
    vs = VisionSplice(
        image_pad_token_id=999,
        embeddings=mx.zeros((5, 8), dtype=mx.float32),
        image_digests=(111, 222),
        pad_counts=(2, 3),
    )
    assert gen._vision_pad_count_from_splice(vs) == 5
    keyed_text, text_pads = gen._content_keyed_token_ids((1, 2, 3, 4), None)
    assert keyed_text == (1, 2, 3, 4) and text_pads == 0

    # 2. AR terminal-stop finalization + handover: ZERO scans, ZERO pre-stop tuple slice!
    rt_ar = _SyntheticHybridRuntime(forced_tokens=[3, 4, 99], decode_start_offset=2, stop_token_id=99)
    ar_out = gen.generate_ar(
        rt_ar,
        [1, 2],
        max_tokens=8,
        sampler=SamplerConfig(temperature=0.0),
        stop_token_ids={99},
        capture_final_state=True,
    )
    assert ar_out.final_state is not None
    assert ar_out.final_state.vision_pad_count == 0
    assert ar_out.final_state.pre_stop_state is not None
    assert ar_out.final_state.pre_stop_state.vision_pad_count == 0
    assert ar_out.final_state.pre_stop_state.pre_stop_len == 4
    assert ar_out.final_state.pre_stop_state.content_token_ids is None
    ho_ar, r_ar = gen.prepare_live_state_handover(ar_out.final_state, [1, 2, 3, 4, 70])
    assert ho_ar is not None and r_ar == "ok_pre_stop_rewind" and ho_ar.vision_pad_count == 0

    # 3. Block-draft terminal-stop finalization + ring key reuse: ZERO scans, ZERO slice!
    rt_bd = SimpleNamespace(
        model=SimpleNamespace(args=SimpleNamespace(model_type="qwen4_moe")),
        tokenizer=SimpleNamespace(eos_token_id=99, pad_token_id=None, decode=lambda toks: "ok"),
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        mtp_enabled=True,
        model_path="/fake/qwen4",
        backend_id="qwen4",
        diagnostic_counters={},
        qwen4_fixed_m4_compiled_verify=False,
        one_copy_store=False,
    )
    bd_cache = [_SyntheticKVLayer(dim=8), _SyntheticRecurrentLayer(dim=8)]
    bd_cache[0].append_tokens([1, 2, 3, 4])
    bd_cache[1].step_tokens([1, 2, 3, 4])
    pre_rec_snap = snapshot_untrimmable_cache(bd_cache)
    bd_cache[0].append_tokens([99])
    bd_cache[1].step_tokens([99])

    def _fake_bd_with_final(rt_arg, pids_arg, **kw):
        sink = kw.get("final_state_out")
        if sink is not None:
            sink["trunk_cache"] = bd_cache
            sink["logits"] = mx.zeros((1, 16), dtype=mx.float32)
            sink["terminal_stop_token_id"] = 99
            sink["pre_stop"] = {
                "length": 4,
                "physical_offset": 4,
                "offsets_consistent": True,
                "has_recurrent": True,
                "recurrent_snapshot": pre_rec_snap,
            }
        return SimpleNamespace(
            tokens=[3, 4, 99], text="ok", prompt_tokens=len(pids_arg), generated_tokens=3,
            prefill_s=0.001, decode_s=0.001, total_s=0.002, rounds=1, accepted_drafts=0,
            propose_s=0.0, verify_s=0.0, commit_s=0.0, block_size=4, head="independent",
            quant_bits=4, tokens_per_round=1.0, accepted_per_round=0.0,
            propose_ms_per_round=0.0, verify_ms_per_round=0.0, commit_ms_per_round=0.0,
            native_propose_rounds=0, compiled_propose_rounds=0, eager_propose_rounds=0,
            native_verify_rounds=0, compiled_verify_rounds=0, eager_verify_rounds=1,
            extra={}, exactness_class="lossless", vision_active=False, rope_delta=0,
            ttft_s=0.001, smode_receipt=None, finish_reason="stop",
        )

    fake_drafter_rt = SimpleNamespace(spec=SimpleNamespace(context_window=512))
    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda *a, **k: "/fake/drafter")
    monkeypatch.setattr(bd_pkg, "load_or_cached_block_drafter", lambda *a, **k: fake_drafter_rt)
    monkeypatch.setattr(bd_pkg, "generate_block_draft", _fake_bd_with_final)
    monkeypatch.setattr(serve_loop, "is_block_drafter_disabled_by_env", lambda: False)

    bd_out = gen._maybe_generate_block_draft(
        rt_bd,
        [1, 2],
        mode="mtp",
        max_tokens=8,
        sampler=SamplerConfig(temperature=0.0),
        seed=0,
        stop_token_ids={99},
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        smode_session=None,
        constraint=None,
        first_token_logprobs_top_k=None,
        session_bank=SessionBank(max_entries=4, max_bytes=1024 * 1024),
        session_id="s-text-o1",
        session_restore_mode="clone",
        session_template_hash="tmpl",
        session_draft_head_identity="draft",
        session_policy_fingerprint="fp",
        capture_final_state=True,
        speculation_mode="block-drafter",
        store_prefix_snapshot=False,
    )
    assert bd_out is not None and bd_out.final_state is not None
    assert bd_out.final_state.vision_pad_count == 0
    assert bd_out.final_state.captured_content_token_ids == (1, 2, 3, 4, 99)
    assert bd_out.final_state.pre_stop_state is not None
    assert bd_out.final_state.pre_stop_state.vision_pad_count == 0
    assert bd_out.final_state.pre_stop_state.pre_stop_len == 4
    assert bd_out.final_state.pre_stop_state.content_token_ids is None

    # 4. MTP terminal-stop finalization: ZERO scans, ZERO pre-stop tuple slice!
    monkeypatch.setattr(gen, "_maybe_generate_block_draft", lambda *a, **k: None)
    monkeypatch.setattr(gen, "compiled_verify_mode", lambda *a, **k: "off")
    monkeypatch.setenv("MTPLX_FAMILY_CAPTURE_COMMIT", "1")
    rt_mtp = _SyntheticHybridRuntime(forced_tokens=[99], decode_start_offset=2, stop_token_id=99)
    rt_mtp.forward_ar_capture = lambda ids, *, cache, return_hidden=True, hidden_variant=None, **kw: (
        *rt_mtp.forward_ar(ids, cache=cache, return_hidden=True, hidden_variant=hidden_variant),
        None,
    )
    mtp_out = gen.generate_mtpk(
        rt_mtp,
        [1, 2],
        max_tokens=4,
        speculative_depth=1,
        sampler=SamplerConfig(temperature=0.0),
        stop_token_ids={99},
        mtp_history_policy="cycle",
        verify_strategy="batched",
        capture_final_state=True,
    )
    assert mtp_out.final_state is not None
    assert mtp_out.final_state.vision_pad_count == 0
    assert mtp_out.final_state.pre_stop_state is not None
    assert mtp_out.final_state.pre_stop_state.vision_pad_count == 0
    assert mtp_out.final_state.pre_stop_state.pre_stop_len == 2
    assert mtp_out.final_state.pre_stop_state.content_token_ids is None
    assert scan_calls == 0


# ===========================================================================
# GROUP C: Deliverable 3 - Reverse-Direction Prefill Stutter Hook
# ===========================================================================


def _make_prefill_adapter(
    *,
    has_ssd_ple: bool = False,
    vision_pad_id: int | None = None,
) -> tuple[BlockDraftTargetAdapter, _SyntheticBlockDraftTextModel]:
    text_model = _SyntheticBlockDraftTextModel(vocab_size=128, hidden_size=8)
    rt = SimpleNamespace(
        model=text_model,
        model_path="/fake/qwen4",
        backend_id="qwen4",
        qwen4_fixed_m4_compiled_verify=False,
        one_copy_store=False,
    )
    adapter = BlockDraftTargetAdapter.__new__(BlockDraftTargetAdapter)
    adapter.rt = rt
    adapter.text_model = text_model
    adapter.inner = text_model.model
    adapter.tap_layers = (0,)
    adapter.hidden_size = 8
    adapter.block_size = 4
    adapter.is_widened = False
    adapter.tap_capture_mode = "hidden"
    adapter.smode_session = None
    adapter.vision_splice = (
        SimpleNamespace(
            image_pad_token_id=vision_pad_id,
            cursor=0,
            remaining=lambda: 0,
        )
        if vision_pad_id is not None
        else None
    )
    adapter._has_ssd_ple = has_ssd_ple
    adapter._target_stream_dtype = mx.float32
    adapter._qsa_trim_entries = []
    adapter._ple_host_hist = None
    adapter._cached_ple_groups = None
    adapter._invalidate_layout_caches = lambda: None
    adapter._init_ple_host_hist = lambda pids: None
    adapter._setup_compiled_verify = lambda **kw: None
    adapter._build_qsa_capacity_plan = lambda ctx, res: (res, None)
    adapter._vision_scope_factory = lambda: contextlib.nullcontext()
    adapter._tap_rows = lambda arr, layer_idx: arr
    return adapter, text_model


def test_reverse_prefill_stutter_active_peer_splits_chunk0_yields_and_preserves_parity(
    monkeypatch: pytest.MonkeyPatch,
):
    """When a V3 peer is active (peer_prefill_limit > 0), solo block-draft prefill
    splits from chunk 0 (even with SSD PLE lookahead enabled!), yields via
    peer_prefill_yield when no callback is passed, avoids pool-clear thrash and
    redundant GDN snapshots, preserves gdn_boundary_edges, and matches solo
    uncontended prefill bit-for-bit."""
    monkeypatch.setattr(serve_loop, "_resolve_prefill_chunk_size", lambda total: 8)
    monkeypatch.setattr(
        serve_loop,
        "_make_prefill_cache",
        lambda rt, tm, total: [_SyntheticKVLayer(dim=8), _SyntheticRecurrentLayer(dim=8)],
    )
    monkeypatch.setattr(ple_la_mod, "enabled", lambda: True)

    lookahead_calls: list[int] = []

    @contextlib.contextmanager
    def _spy_la(_rt, _ids, _spans):
        lookahead_calls.append(len(_spans))
        yield None

    monkeypatch.setattr(gen, "_ple_prefill_lookahead_scope", _spy_la)

    clear_calls = 0
    orig_clear = mx.clear_cache

    def _count_clear():
        nonlocal clear_calls
        clear_calls += 1
        orig_clear()

    monkeypatch.setattr(mx, "clear_cache", _count_clear)
    monkeypatch.setattr(
        "mtplx.server.prefill_safety.should_skip_prefill_cache_clear",
        lambda **kw: False,
    )

    prompt = [i % 64 + 1 for i in range(40)]  # 5 uncontended chunks of 8

    # 1. Uncontended B=1 solo baseline (peer_prefill_limit returns 0).
    solo_adapter, solo_tm = _make_prefill_adapter(has_ssd_ple=True)
    solo_yields: list[float] = []
    solo_ctx = RoundContext(
        0, 0, "solo", "prefill", len(prompt), 0, 4,
        peer_prefill_limit=lambda: 0,
        peer_prefill_yield=solo_yields.append,
    )
    clear_calls = 0
    solo_boundaries: list[Any] = []
    with round_context_scope(solo_ctx):
        solo_logits, solo_taps = solo_adapter.prefill(
            prompt,
            tail=12,
            reserve_tokens=8,
            gdn_boundary_sink=solo_boundaries,
            gdn_boundary_edges=(4, 12),
        )
    assert [len(c) for c in solo_tm.forward_chunks] == [8, 8, 8, 8, 8]
    assert solo_adapter.prefill_peer_paced_chunks == 0
    assert lookahead_calls == [5]  # Lookahead armed untouched when solo!
    assert clear_calls == 1  # 40 tokens / (4 * 8 = 32) -> 1 clear!
    assert len(solo_yields) == 5

    # 2. Active V3 peer BEFORE chunk 0 (peer_prefill_limit=4, then drops back to 0!).
    peer_adapter, peer_tm = _make_prefill_adapter(has_ssd_ple=True)
    peer_yields: list[float] = []
    # First 4 chunks at width 4 (covering [0..16]), then peer finishes -> widens back to 8!
    peer_limit_state = {"calls": 0}

    def _dynamic_peer_limit() -> int:
        peer_limit_state["calls"] += 1
        return 4 if len(peer_tm.forward_chunks) < 4 else 0

    peer_ctx = RoundContext(
        0, 0, "contended", "prefill", len(prompt), 0, 4,
        peer_prefill_limit=_dynamic_peer_limit,
        peer_prefill_yield=peer_yields.append,
    )
    lookahead_calls.clear()
    clear_calls = 0
    peer_boundaries: list[Any] = []
    with round_context_scope(peer_ctx):
        peer_logits, peer_taps = peer_adapter.prefill(
            prompt,
            tail=12,
            reserve_tokens=8,
            gdn_boundary_sink=peer_boundaries,
            gdn_boundary_edges=(4, 12),
        )
    # Chunk 0 was split immediately to 4 (lookahead skipped for active peer!),
    # then widened back to 8 once peer finished!
    assert [len(c) for c in peer_tm.forward_chunks] == [4, 4, 4, 4, 8, 8, 8]
    assert lookahead_calls == []  # Skipped arming 4K lookahead while peer already active!
    assert peer_adapter.prefill_peer_paced_chunks == 2  # Cuts at 4 and 12 (not natural 8/16)!
    assert len(peer_yields) == 7  # Yielded on EVERY split chunk!
    assert all(dt >= 0.0 for dt in peer_yields)
    # Token-distance clear cadence: still 1 clear across 40 tokens (NO thrash!).
    assert clear_calls == 1
    # GDN boundary edges at 4 and 12 were preserved even though peer cut landed right on them!
    peer_boundary_positions = {int(b[0]) for b in peer_boundaries}
    assert {4, 8, 12, 16, 24, 32}.issubset(peer_boundary_positions)
    # Bit-identical logits, taps, and recurrent state vs uncontended solo!
    np.testing.assert_allclose(np.asarray(peer_logits), np.asarray(solo_logits), atol=1e-6)
    np.testing.assert_allclose(np.asarray(peer_taps), np.asarray(solo_taps), atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(peer_adapter.cache[1].state[1]),
        np.asarray(solo_adapter.cache[1].state[1]),
        atol=1e-6,
    )

    # 3. With prefill_callback provided, callback gets every split chunk and
    #    peer_prefill_yield is NOT double-invoked.
    cb_adapter, cb_tm = _make_prefill_adapter(has_ssd_ple=False)
    cb_events: list[dict[str, Any]] = []
    no_double_yields: list[float] = []
    cb_ctx = RoundContext(
        0, 0, "cb", "prefill", 16, 0, 4,
        peer_prefill_limit=lambda: 4,
        peer_prefill_yield=no_double_yields.append,
    )
    with round_context_scope(cb_ctx):
        cb_adapter.prefill(
            prompt[:16],
            tail=4,
            reserve_tokens=4,
            prefill_callback=cb_events.append,
        )
    assert [len(c) for c in cb_tm.forward_chunks] == [4, 4, 4, 4]
    assert [e["chunk_size"] for e in cb_events] == [4, 4, 4, 4]
    assert no_double_yields == []  # No double-yield when callback handles it!


def test_reverse_prefill_stutter_image_spans_and_idempotent_cursor(monkeypatch: pytest.MonkeyPatch):
    """Coordinates with bounded image compute rules:
    - A small contiguous image pad span (<= width) stays whole (never bisected).
    - An oversized image pad span (> width) may split compute to stay within the
      peer width budget while keeping all GDN checkpoints strictly outside images.
    - ``vision_splice.cursor`` assignment is idempotent on resumed prefill."""
    monkeypatch.setattr(serve_loop, "_resolve_prefill_chunk_size", lambda total: 16)
    monkeypatch.setattr(
        serve_loop,
        "_make_prefill_cache",
        lambda rt, tm, total: [_SyntheticKVLayer(dim=8), _SyntheticRecurrentLayer(dim=8)],
    )
    monkeypatch.setattr(
        "mtplx.vision.splice.spliced_chunk_embeddings",
        lambda emb_fn, chunk_ids, splice: None,
    )

    # 1. Small image span [3..6) (3 pads <= peer limit 4): stays whole!
    small_img_prompt = [1, 2, 3, 999, 999, 999, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    adapter_small, tm_small = _make_prefill_adapter(has_ssd_ple=False, vision_pad_id=999)
    ctx_small = RoundContext(
        0, 0, "vision-small", "prefill", len(small_img_prompt), 0, 4,
        peer_prefill_limit=lambda: 4,
    )
    with round_context_scope(ctx_small):
        adapter_small.prefill(small_img_prompt, tail=4, reserve_tokens=4)
    cursor = 0
    for chunk in tm_small.forward_chunks:
        end = cursor + len(chunk)
        assert not (3 < end < 6), f"chunk boundary {end} bisected small image span [3, 6)"
        cursor = end
    assert cursor == len(small_img_prompt)

    # 2. Oversized image span [3..9) (6 pads > peer limit 4): compute completes cleanly
    #    and every recorded GDN checkpoint stays strictly outside the image span [3, 9)!
    prompt = [1, 2, 3, 999, 999, 999, 999, 999, 999, 10, 11, 12, 13, 14, 15, 16]
    adapter, tm = _make_prefill_adapter(has_ssd_ple=False, vision_pad_id=999)
    ctx = RoundContext(
        0, 0, "vision-oversized", "prefill", len(prompt), 0, 4,
        peer_prefill_limit=lambda: 4,
    )

    class _ImageAwareSink(list):
        def __init__(self, spans):
            super().__init__()
            self.plan = SimpleNamespace(image_spans=tuple(spans))

    img_sink = _ImageAwareSink([(3, 9)])
    with round_context_scope(ctx):
        adapter.prefill(
            prompt,
            tail=4,
            reserve_tokens=4,
            gdn_boundary_sink=img_sink,
            gdn_boundary_edges=(4, 8, 12),
        )
    assert sum(len(c) for c in tm.forward_chunks) == len(prompt)
    for boundary in img_sink:
        pos = int(boundary[0])
        assert not (3 < pos < 9), f"checkpoint boundary {pos} landed inside image span [3, 9)"

    # 3. Verify idempotent vision_splice.cursor when resuming with an already-advanced splice!
    restored_cache = [_SyntheticKVLayer(dim=8), _SyntheticRecurrentLayer(dim=8)]
    restored_cache[0].append_tokens(prompt[:10])
    restored_cache[1].step_tokens(prompt[:10])
    adapter2, _ = _make_prefill_adapter(has_ssd_ple=False, vision_pad_id=999)
    adapter2.vision_splice.cursor = 6  # Simulate Pass 1 already having advanced cursor to 6!
    adapter2.prefill(
        prompt,
        tail=4,
        reserve_tokens=4,
        restored_cache=restored_cache,
        restored_length=10,
    )
    assert adapter2.vision_splice.cursor == 6  # NOT 12!


@pytest.mark.parametrize("lane", ["prefill", "block"])
@pytest.mark.parametrize(
    "scenario",
    [
        "two_donor_alt_1000",
        "rejected_with_interior_768",
        "same_len_distinct_id_near",
        "same_len_distinct_id_exact",
    ],
)
def test_real_cold_tier_rejected_id_seam_no_repeat_decode_and_preserves_distinct_ids(
    monkeypatch: pytest.MonkeyPatch,
    lane: str,
    scenario: str,
):
    """Real SessionBank + SessionBankColdTier seam verification across both
    ordinary prefill and block drafting:

    - ``two_donor_alt_1000``: Astra R3 two-donor repro (bad 1,024-tok entry with
      1,025 installed rows and no interior checkpoint + valid 1,000-tok entry
      with 999 matching tokens and 768 checkpoint) restores 768 from ``alt``
      with ONLY 1 full decode of ``e``, ZERO near decodes of ``e``, and ZERO
      false hits.
    - ``rejected_with_interior_768``: rejected 1,024-tok entry carrying a valid
      interior checkpoint at 768 competes strictly at 768 via prefix decode
      (1 full decode on exact lookup, 0 duplicate full decodes on near lookup).
    - ``same_len_distinct_id_near`` & ``same_len_distinct_id_exact``: distinct
      entry IDs sharing length 1,024 with the rejected entry remain eligible.
    """
    import hashlib
    import io
    import json
    import sqlite3
    import threading
    import zipfile
    import zlib
    from mlx_lm.models.cache import ArraysCache
    from mtplx.cache_bank import codec, cold_tier as ct
    from mtplx.cache_state import snapshot_cache, snapshot_untrimmable_cache
    from mtplx.models.qwen4_exp import QSACache
    from mtplx.session_bank import token_prefix_hash

    class _Done(BaseException):
        pass

    def _make(n: int = 0):
        kv = QSACache(4)
        if n:
            x = mx.zeros((1, 1, n, 1))
            kv.state = (x, x, x[:, 0], x[:, 0, : n // 4])
        a, b = ArraysCache(2), ArraysCache(2)
        a.state = [mx.ones((1, 2)), mx.ones((1, 2))]
        b.state = list(a.state)
        return [kv, a, b]

    rt = _SyntheticHybridRuntime()
    rt.model.args.model_type = "qwen4_moe"
    rt.one_copy_store = True
    rt.make_cache = _make  # type: ignore[method-assign]

    ids = tuple(1 + i % 107 for i in range(1152))
    prompt = list(ids)
    identity = {"hidden_variant": "post_norm", "mtp_history_policy": "cycle"}
    logits, hidden = mx.ones((1, 16)), mx.ones((1, 1, 2))

    bank = SessionBank(max_entries=8, max_bytes=2**26)
    c256 = _make(256)
    bank.put(
        runtime=rt,
        token_ids=ids[:256],
        cache=c256,
        logits=logits,
        hidden=hidden,
        session_id="s",
        keep_live_ref=True,
        gdn_boundaries=[(256, snapshot_untrimmable_cache(c256), None)],
        **identity,
    )

    row_base = {
        "session_id": "s",
        "model_path": str(rt.model_path),
        "mtp_enabled": 1,
        "template_hash": None,
        "draft_head_identity": None,
        "policy_fingerprint": None,
        "mtp_snapshot_epoch": None,
        "capabilities_json": '["ar_insert"]',
        "block_hashes_json": "[]",
        "format_version": ct.COLD_TIER_FORMAT_VERSION,
        **identity,
    }
    bad_bounds = (
        [(768, snapshot_untrimmable_cache(_make(768)), None)]
        if scenario == "rejected_with_interior_768"
        else []
    )
    bad_enc = codec.encode_payload(
        cache_snapshot=snapshot_cache(_make(1025)),
        logits=logits,
        hidden=hidden,
        mtp_history_snapshot=None,
        gdn_boundaries=bad_bounds,
        has_recurrent=True,
    )
    rows: list[tuple[str, tuple[int, ...], Any]] = [("e", ids[:1024], bad_enc)]
    if scenario == "two_donor_alt_1000":
        alt_enc = codec.encode_payload(
            cache_snapshot=snapshot_cache(_make(1000)),
            logits=logits,
            hidden=hidden,
            mtp_history_snapshot=None,
            gdn_boundaries=[(768, snapshot_untrimmable_cache(_make(768)), None)],
            has_recurrent=True,
        )
        rows.append(("alt", ids[:999] + (5000,), alt_enc))
    elif scenario == "same_len_distinct_id_near":
        alt_enc = codec.encode_payload(
            cache_snapshot=snapshot_cache(_make(1024)),
            logits=logits,
            hidden=hidden,
            mtp_history_snapshot=None,
            gdn_boundaries=[(768, snapshot_untrimmable_cache(_make(768)), None)],
            has_recurrent=True,
        )
        rows.append(("e2", ids[:1023] + (5000,), alt_enc))
    elif scenario == "same_len_distinct_id_exact":
        alt_enc = codec.encode_payload(
            cache_snapshot=snapshot_cache(_make(1024)),
            logits=logits,
            hidden=hidden,
            mtp_history_snapshot=None,
            gdn_boundaries=[],
            has_recurrent=True,
        )
        rows.append(("e2", ids[:1024], alt_enc))

    cold = object.__new__(ct.SessionBankColdTier)
    cold.mode = "on"
    cold.owner_beat = None
    cold._stats_lock = threading.Lock()
    cold._stats = {}
    cold._row_tokens_memo_lock = threading.Lock()
    cold._row_tokens_memo = {}
    cold._row_tokens_memo_tokens = 0
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    cold._connect = lambda: db
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for idx, (name, prefix, enc) in enumerate(rows):
            meta = dict(
                row_base,
                entry_id=name,
                entry_dir=name,
                prefix_len=len(prefix),
                snapshot_epoch=len(prefix),
                token_hash=token_prefix_hash(prefix),
                token_ids_json=json.dumps(prefix),
                nbytes=enc.nbytes,
                hits=0,
                # Ensure "e" ranks before same-length "e2" so "e" is always tried first.
                last_access_s=100 - idx,
            )
            db.execute("CREATE TABLE IF NOT EXISTS entries (" + ",".join(meta) + ")")
            db.execute(
                "INSERT INTO entries VALUES (" + ",".join("?" for _ in meta) + ")",
                tuple(meta.values()),
            )
            blobs = {}
            for key, data in enc.tensors.items():
                compressed = zlib.compress(data)
                digest = hashlib.sha256(compressed).hexdigest()
                blobs[key] = {"sha256": digest, "encoding": "zlib"}
                path = f"blobs/{digest[:2]}/{digest}.bin"
                if path not in zf.namelist():
                    zf.writestr(path, compressed)
            zf.writestr(
                f"{name}/payload.json",
                json.dumps({"metadata": meta, "payload_spec": enc.spec, "tensor_blobs": blobs}),
            )
    cold.base_dir = zipfile.Path(zipfile.ZipFile(buf))
    bank.cold_tier = cold

    restore_row_calls: list[tuple[str, str]] = []
    full_decodes: list[str] = []
    prefix_decodes: list[str] = []
    current_row_id: list[str] = [""]

    orig_restore_row = ct.SessionBankColdTier._restore_row
    orig_decode_full = ct.decode_payload
    orig_decode_prefix = ct.decode_payload_prefix

    def _wrapped_restore_row(self, row, *a, **kw):
        eid = str(row["entry_id"])
        kind = "exact" if kw.get("require_exact_prefix", True) else "near"
        restore_row_calls.append((kind, eid))
        current_row_id[0] = eid
        try:
            return orig_restore_row(self, row, *a, **kw)
        finally:
            current_row_id[0] = ""

    def _wrapped_decode_full(*a, **kw):
        full_decodes.append(current_row_id[0])
        return orig_decode_full(*a, **kw)

    def _wrapped_decode_prefix(*a, **kw):
        prefix_decodes.append(current_row_id[0])
        return orig_decode_prefix(*a, **kw)

    monkeypatch.setattr(ct.SessionBankColdTier, "_restore_row", _wrapped_restore_row)
    monkeypatch.setattr(ct, "decode_payload", _wrapped_decode_full)
    monkeypatch.setattr(ct, "decode_payload_prefix", _wrapped_decode_prefix)

    captured: dict[str, Any] = {}

    def _stop(cache, cached_len):
        captured["cached"] = int(cached_len)
        captured["cursor"] = int(cache[0].offset)
        captured["empty"] = gen._recurrent_entries_uninitialized(cache)
        raise _Done

    try:
        try:
            if lane == "prefill":
                cached_seen = [0]

                def _sink(p):
                    if p.get("cached_tokens"):
                        cached_seen[0] = int(p["cached_tokens"])

                rt.forward_ar = lambda *a, cache, **kw: _stop(cache, cached_seen[0])
                gen.restore_or_prefill_prompt_state(
                    rt,
                    prompt,
                    session_bank=bank,
                    session_id="s",
                    restore_mode="reference",
                    require_mtp_history=False,
                    store_prefix_snapshot=False,
                    prefill_callback=_sink,
                )
            else:
                monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda *a, **k: "/fake/drafter")
                monkeypatch.setattr(
                    bd_pkg,
                    "load_or_cached_block_drafter",
                    lambda *a, **k: SimpleNamespace(spec=SimpleNamespace(context_window=512)),
                )
                monkeypatch.setattr(
                    bd_pkg,
                    "generate_block_draft",
                    lambda *a, **kw: _stop(kw["restored_cache"], kw["restored_length"]),
                )
                monkeypatch.setattr(serve_loop, "is_block_drafter_disabled_by_env", lambda: False)
                gen._maybe_generate_block_draft(
                    rt,
                    prompt,
                    mode="mtp",
                    max_tokens=1,
                    sampler=SamplerConfig(temperature=0.0),
                    seed=0,
                    stop_token_ids={99},
                    token_callback=None,
                    prefill_callback=None,
                    vision_splice=None,
                    smode_session=None,
                    constraint=None,
                    first_token_logprobs_top_k=None,
                    session_bank=bank,
                    session_id="s",
                    session_restore_mode="reference",
                    speculation_mode="block-drafter",
                    store_prefix_snapshot=False,
                )
        except _Done:
            pass
        else:
            raise AssertionError(f"Expected intercept for {lane}/{scenario}")

        hits = dict(db.execute("SELECT entry_id, hits FROM entries").fetchall())
        assert sum(hits.values()) == bank.ssd_hits == cold._stats.get("restore_hits", 0) == 1
        assert not cold._stats.get("restore_failures")
        assert captured["empty"] is False
        # Bad entry "e" is ALWAYS full-decoded at most once (on exact lookup only).
        assert full_decodes.count("e") == 1, (restore_row_calls, full_decodes, prefix_decodes)
        if scenario == "two_donor_alt_1000":
            assert captured["cached"] == 768 and captured["cursor"] == 768
            assert prefix_decodes == ["alt"]
            assert full_decodes == ["e"]
            assert ("near", "e") not in restore_row_calls
            assert hits == {"e": 0, "alt": 1}
        elif scenario == "rejected_with_interior_768":
            assert captured["cached"] == 768 and captured["cursor"] == 768
            assert full_decodes == ["e"]
            assert prefix_decodes == ["e"]
            assert hits == {"e": 1}
        elif scenario == "same_len_distinct_id_near":
            assert captured["cached"] == 768 and captured["cursor"] == 768
            assert full_decodes == ["e"]
            assert prefix_decodes == ["e2"]
            assert ("near", "e") not in restore_row_calls
            assert hits == {"e": 0, "e2": 1}
        elif scenario == "same_len_distinct_id_exact":
            assert captured["cached"] == 1024 and captured["cursor"] == 1024
            assert full_decodes == ["e", "e2"]
            assert prefix_decodes == []
            assert hits == {"e": 0, "e2": 1}
    finally:
        db.close()
