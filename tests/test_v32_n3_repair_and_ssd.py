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
    assert fs1.pre_stop_state.content_token_ids == (1, 2, 3, 4)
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
    """Pre-stop rewind trims committed_mtp_cache in lockstep with trunk_cache,
    marks Pass 1 final_state unsafe to re-commit under Pass 1's tokens, and
    leaves a banked Pass 1 prompt prefix recoverable if Pass 2 aborts."""
    trunk = [_SyntheticKVLayer(dim=8), _SyntheticRecurrentLayer(dim=8)]
    trunk[0].append_tokens([1, 2, 3, 4])
    trunk[1].step_tokens([1, 2, 3, 4])
    pre_rec = snapshot_untrimmable_cache(trunk)
    trunk[0].append_tokens([99])
    trunk[1].step_tokens([99])

    mtp_cache = [_SyntheticKVLayer(dim=8)]
    mtp_cache[0].append_tokens([1, 2, 3, 4, 99])

    # Bank Pass 1's original prompt [1, 2] in a real SessionBank before repair.
    bank = SessionBank(max_entries=8, max_bytes=16 * 1024 * 1024)
    rt = _SyntheticHybridRuntime(decode_start_offset=2, stop_token_id=99)
    prompt_cache = rt.make_cache()
    prompt_cache[0].append_tokens([1, 2])
    prompt_cache[1].step_tokens([1, 2])
    prompt_mtp_cache = rt.make_mtp_cache()
    prompt_mtp_cache[0].append_tokens([1, 2])
    bank_entry = bank.put(
        runtime=rt,
        token_ids=(1, 2),
        cache=prompt_cache,
        logits=mx.zeros((1, 128), dtype=mx.float32),
        hidden=mx.zeros((1, 1, 8), dtype=mx.float32),
        hidden_variant="post_norm",
        session_id="sess-repair",
        template_hash="tmpl",
        mtp_history_policy="committed",
        mtp_history_snapshot=snapshot_cache(prompt_mtp_cache),
        draft_head_identity="draft",
        policy_fingerprint="fp",
    )
    assert bank_entry is not None

    fs = gen.GenerationFinalState(
        final_trunk_cache=trunk,
        final_logits=mx.zeros((1, 128), dtype=mx.float32),
        final_hidden=None,
        final_committed_mtp_cache=mtp_cache,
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
            committed_mtp_offset=4,
        ),
    )

    repair_prompt = [1, 2, 3, 4, 70, 71]
    handover, reason = gen.prepare_live_state_handover(
        fs, repair_prompt, require_committed_mtp_cache=True
    )
    assert handover is not None and reason == "ok_pre_stop_rewind"
    assert handover.trunk_cache[0].offset == 4
    assert handover.committed_mtp_cache is not None
    assert handover.committed_mtp_cache[0].offset == 4
    # Pass 1 final_state cannot be banked under Pass 1's tokens after handover!
    assert fs.safe_to_commit is False
    # Re-calling prepare_live_state_handover on consumed state fails closed!
    ho2, reason2 = gen.prepare_live_state_handover(fs, repair_prompt)
    assert ho2 is None and reason2 == "final_state_unsafe"

    # Simulate Pass 2 aborting mid-suffix after mutating handover buffers.
    handover.trunk_cache[0].append_tokens([70])
    handover.trunk_cache[1].step_tokens([70])

    # Prior banked Pass 1 prompt entry [1, 2] stays intact and recoverable!
    restored = bank.restore(
        rt,
        (1, 2, 3, 4, 70, 71),
        hidden_variant="post_norm",
        session_id="sess-repair",
        template_hash="tmpl",
        mtp_history_policy="committed",
        draft_head_identity="draft",
        policy_fingerprint="fp",
    )
    assert restored is not None
    assert int(restored.entry.prefix_len) == 2
    assert restored.cache[0].offset == 2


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


def test_reverse_prefill_stutter_never_bisects_image_spans(monkeypatch: pytest.MonkeyPatch):
    """Under active peer pacing, owner_prefill_spans preserves contiguous image
    pad spans without bisecting them, and vision_splice.cursor assignment is
    idempotent on resumed prefill."""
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
    # Image pad run occupies indices [3..9) (id 999); peer limit=4 would cut at 4 and 8
    # if image protection were missing.
    prompt = [1, 2, 3, 999, 999, 999, 999, 999, 999, 10, 11, 12, 13, 14, 15, 16]
    adapter, tm = _make_prefill_adapter(has_ssd_ple=False, vision_pad_id=999)
    ctx = RoundContext(
        0, 0, "vision", "prefill", len(prompt), 0, 4,
        peer_prefill_limit=lambda: 4,
    )
    with round_context_scope(ctx):
        adapter.prefill(prompt, tail=4, reserve_tokens=4)
    # Verify NO chunk starts or ends strictly inside the [3..9) pad run!
    cursor = 0
    for chunk in tm.forward_chunks:
        end = cursor + len(chunk)
        assert not (3 < end < 9), f"chunk boundary {end} bisected image span [3, 9)"
        cursor = end
    assert cursor == len(prompt)

    # Verify idempotent vision_splice.cursor when resuming with an already-advanced splice!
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
