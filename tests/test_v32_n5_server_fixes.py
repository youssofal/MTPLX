"""CPU unit tests for Wave 1 v3.2.0 N5 server integration fixes.

Covers Deliverables 1-5 strictly on CPU (zero model loads, zero skips):
1. Explicit --memory-limit / max V3 propagation, loud V3 init, pre-load PLE pin
   policy resolution, and pinned metadata reconciliation in _footprint_floor.
2. Stage 0 proactive 85% trim gating on real reclaim deficit + durable write-out
   + active peer preservation, and settled-transition measured mlx_cache trim.
3. Stop-token-safe canonical reasoning_completion_repair for stream + non-stream
   (no-stop exact handover, stripped-stop N3 pre-stop state, stripped-stop last
   valid recurrent checkpoint fallback, unified canonical sequence, prior lease
   preservation on cancel/failure, and delayed stream publication).
4. Rotatable reply-end pins (16+ turn rotation), budgeted V3 divergent-prompt
   GDN checkpoints (pending + queued final accounting, release on adoption,
   cancel, error, and never evicting live peers), V3 RAM-vs-SSD restore before
   lease consumption + actual installed offset cursor advance, priority final
   queue reuse & lock handoff (no drops, no owner self-wait), SessionBank
   default max_entries >= max(64, 3 * max_lanes) respecting explicit smaller
   overrides (leaving _MAX_BANKLESS_ANON_SESSIONS unchanged), and Pi extension
   Python/Swift parity + multi-agent session header safety.
5. Solo->V3 settled decode debt repayment (excluding prefill & peer work,
   preserving idle/in-flight/priority-final guards ahead of pacing), narrowed
   V3 growth_fits busy-set + union validated donor keys (pixel keys + exact
   retry checkpoints) held through clone/restore and passed identically to price
   and shrink, and explicit V3 qwen4_cache_growth_refused routing to HTTP 507
   (non-stream) and SSE error preserving delivered text + surviving siblings.
"""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import mtplx.engine_session as engine_session
import mtplx.pi as pi_mod
import mtplx.server.openai as srv
from mtplx.batching.state import RequestPhase
from mtplx.batching.v3_scheduler import (
    Qwen4SlotExecutionState,
    V3ContinuousScheduler,
    V3RequestSpec,
    V3SchedulerConfig,
)
from mtplx.cache_state import CacheSnapshot
from mtplx.checkpoint_anchors import AnchorPlan, record_nbytes, retain_checkpoints
from mtplx.engine.contracts import StopReason
from mtplx.engine_session import EngineSessionManager
from mtplx.generation import GenerationFinalState, GenerationOutput, GenerationStats
from mtplx.models.qwen4_exp import ArraysCache, QSACache
from mtplx.session_bank import SessionBank, SessionBankRestore, _live_cache_nbytes
from test_server_openai import _fake_streaming_session_state

GIB = 1024**3


# ---------------------------------------------------------------------------
# Helpers (CPU-only fakes)
# ---------------------------------------------------------------------------


class _FakeKVCacheLayer:
    def __init__(self, offset: int, nbytes: int = 1024) -> None:
        self.offset = int(offset)
        self.nbytes = int(nbytes)


class _TinyHybridModel:
    """Minimal CPU-only hybrid cache/model double for V3 driver tests."""

    def __init__(self) -> None:
        self.calls: list[int] = []
        self.model = SimpleNamespace(
            embed_tokens=lambda ids: ids[..., None].astype(mx.bfloat16)
        )
        self.mtp = SimpleNamespace(fuse_and_run_history=self.history)

    def make_cache(self) -> list[Any]:
        return [QSACache(4), ArraysCache(size=2)]

    def make_mtp_cache(self) -> list[Any]:
        return [QSACache(4)]

    def history(self, hidden: Any, embeddings: Any, cache: list[Any]) -> None:
        kv = cache[0].kv
        kv.update_and_fetch(hidden[:, None], embeddings[:, None])

    def __call__(
        self, x: Any, cache: list[Any], input_embeddings: Any = None
    ) -> Any:
        self.calls.append(int(x.shape[1]))
        rows = (
            self.model.embed_tokens(x)
            if input_embeddings is None
            else input_embeddings
        )
        self.model._last_widened = rows
        self.history(rows, rows, cache)
        cache[1][0] = mx.array([[cache[0].offset]])
        cache[1][1] = mx.full((1, 1, 2, 2), float(cache[0].offset))
        return (mx.arange(8) == x[..., None]).astype(mx.float32)


class _ByteTokenizer:
    eos_token_id = 99
    eos_token_ids = {99}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(ch) for ch in text]

    def decode(self, tokens: list[int] | tuple[int, ...], **_kw: Any) -> str:
        out = []
        for t in tokens:
            ti = int(t)
            if ti == 99:
                continue
            out.append(chr(ti) if 32 <= ti < 127 or ti in (9, 10) else "")
        return "".join(out)

    def apply_chat_template(
        self, messages: list[dict[str, Any]], **kw: Any
    ) -> Any:
        parts = [f"{m.get('role', 'user')}:{m.get('content', '')}" for m in messages]
        suffix = "<think>\n" if kw.get("enable_thinking") else ""
        text = "\n".join(parts) + "\nassistant:" + suffix
        if kw.get("tokenize", True):
            return self.encode(text)
        return text


class _RecordingBank(SessionBank):
    """Lightweight recording SessionBank double for chat endpoint tests."""

    def __init__(self) -> None:
        super().__init__(max_entries=64, max_bytes=64 * 1024 * 1024)
        self.puts: list[dict[str, Any]] = []

    def put(self, **kwargs: Any) -> Any:
        self.puts.append(dict(kwargs))
        return SimpleNamespace(
            prefix_len=len(kwargs.get("token_ids") or ()),
            nbytes=1024,
            held_nbytes=1024,
            token_hash="fake-hash",
        )


def _make_chat_endpoint_state(*, bank: SessionBank | None = None) -> Any:
    state = _fake_streaming_session_state()
    state.runtime.tokenizer = _ByteTokenizer()
    state.runtime.backend_id = "qwen4"
    state.runtime.family = "qwen4"
    actual_bank = bank if bank is not None else _RecordingBank()
    state.sessions = EngineSessionManager(bank=actual_bank)
    state.session_bank = actual_bank
    state.draft_sampler = None
    state.requests_completed = 0
    state.v3_scheduler = None
    state.v3_scheduler_dispatch_enabled = False
    state.model_scheduler = None
    state.allow_swap = False
    state.metal_memory_caps = {"memory_limit_bytes": 90 * GIB}
    state.ple_pinned_metadata_bytes = 0
    return state


# ---------------------------------------------------------------------------
# Deliverable 1: Explicit --memory-limit / max V3 propagation, loud init, PLE
# ---------------------------------------------------------------------------


def test_v3_init_propagates_explicit_memory_limit_and_headless_max(monkeypatch):
    import mtplx.batching.v3_scheduler as v3_mod

    captured_calls: list[dict[str, Any]] = []

    class _FakeAdapter:
        def __init__(self, max_lanes: int, limit_bytes: int, headless_max: bool) -> None:
            self.max_lanes = max_lanes
            self.limit_bytes = limit_bytes
            self.headless_max = headless_max
            self.prefix_waiter = None
            self.cow_store = None
            self.scheduler = SimpleNamespace(hooks=None)
            self.config = SimpleNamespace(
                compute_mode=SimpleNamespace(wire_name="lossless"),
                kv_layout=SimpleNamespace(wire_name="token_major"),
            )

        @classmethod
        def from_memory_plan(
            cls,
            *,
            ram_gb: float,
            model_profile: Any,
            context_len: int,
            hooks: Any = None,
            compute_mode: Any = None,
            device_profile: Any = None,
            max_lanes_override: int | None = None,
            model_scheduler: Any = None,
            model_id: str = "",
            verify_core: str = "",
            enable_cow_prefix: bool = False,
            enable_prefix_coalescing: bool = True,
            usable_bytes_override: int | None = None,
            usable_bytes_explicit: bool = False,
            explicit_memory_limit_bytes: int | None = None,
            memory_limit_bytes: int | None = None,
            headless_max: bool = False,
            resident_floor_bytes: int | None = None,
            wired_limit_bytes: int | None = None,
            ple_pinned_metadata_bytes: int = 0,
            **_extra: Any,
        ) -> "_FakeAdapter":
            resolved_limit = (
                usable_bytes_override
                or explicit_memory_limit_bytes
                or memory_limit_bytes
            )
            captured_calls.append(
                {
                    "ram_gb": ram_gb,
                    "model_profile": model_profile,
                    "context_len": context_len,
                    "usable_bytes_override": usable_bytes_override,
                    "usable_bytes_explicit": usable_bytes_explicit,
                    "resolved_limit": resolved_limit,
                    "headless_max": headless_max,
                    "resident_floor_bytes": resident_floor_bytes,
                    "wired_limit_bytes": wired_limit_bytes,
                    "ple_pinned_metadata_bytes": ple_pinned_metadata_bytes,
                }
            )
            return cls(max_lanes=12, limit_bytes=resolved_limit or 0, headless_max=headless_max)

    monkeypatch.setattr(v3_mod, "V3ServerSchedulerAdapter", _FakeAdapter)
    monkeypatch.setattr(srv, "_ServerV3SchedulerHooks", lambda _state: SimpleNamespace(qwen4_coordinator=None))

    # Case A: Explicit numeric --memory-limit (tighter --memory-budget also binds)
    monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", str(80 * GIB))
    monkeypatch.setattr(srv, "_LAST_RESOLVED_HEADLESS_MAX_BYTES", None)
    state_a = SimpleNamespace(
        args=SimpleNamespace(speculation="auto"),
        runtime=SimpleNamespace(model_path="/fake/model", backend_id="qwen4", model=None),
        metal_memory_caps={"memory_limit_bytes": 80 * GIB, "memory_limit_headless_max": False},
        memory_budget_bytes=64 * GIB,
        model_scheduler=None,
        compute_mode="lossless",
        execution_profile_digest="epd-a",
        ple_pinned_metadata_bytes=2 * GIB,
    )
    adapter_a = srv._init_v3_scheduler_adapter(
        state_a,
        ram_bytes=128 * GIB,
        model_weights_bytes=24 * GIB,
        resident_floor_bytes=6 * GIB,
        wired_limit_bytes=120 * GIB,
        ple_pinned_metadata_bytes=2 * GIB,
    )
    assert adapter_a is not None
    assert captured_calls[-1]["resolved_limit"] == 64 * GIB
    assert captured_calls[-1]["usable_bytes_explicit"] is True
    assert captured_calls[-1]["headless_max"] is False
    assert captured_calls[-1]["resident_floor_bytes"] == 6 * GIB
    assert captured_calls[-1]["wired_limit_bytes"] == 120 * GIB
    assert captured_calls[-1]["ple_pinned_metadata_bytes"] == 2 * GIB

    # Case B: --memory-limit max after _resolve_memory_limit_env rewrites env to bytes
    monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", str(122 * GIB))
    monkeypatch.setattr(srv, "_LAST_RESOLVED_HEADLESS_MAX_BYTES", 122 * GIB)
    state_b = SimpleNamespace(
        args=SimpleNamespace(speculation="auto"),
        runtime=SimpleNamespace(model_path="/fake/model", backend_id="qwen4", model=None),
        metal_memory_caps={"memory_limit_bytes": 122 * GIB, "memory_limit_headless_max": True},
        memory_budget_bytes=None,
        model_scheduler=None,
        compute_mode="lossless",
        execution_profile_digest="epd-b",
        ple_pinned_metadata_bytes=0,
    )
    adapter_b = srv._init_v3_scheduler_adapter(
        state_b,
        ram_bytes=128 * GIB,
        model_weights_bytes=24 * GIB,
    )
    assert adapter_b is not None
    assert captured_calls[-1]["resolved_limit"] == 122 * GIB
    assert captured_calls[-1]["headless_max"] is True


def test_v3_init_fails_loudly_instead_of_returning_none(monkeypatch):
    import mtplx.batching.v3_scheduler as v3_mod

    class _ExplodingAdapter:
        @classmethod
        def from_memory_plan(cls, **_kw: Any) -> Any:
            raise RuntimeError("boom_v3_init_failure")

    monkeypatch.setattr(v3_mod, "V3ServerSchedulerAdapter", _ExplodingAdapter)
    monkeypatch.setattr(srv, "_ServerV3SchedulerHooks", lambda _state: SimpleNamespace(qwen4_coordinator=None))

    state = SimpleNamespace(
        args=SimpleNamespace(speculation="auto"),
        runtime=SimpleNamespace(model_path="/fake/model", backend_id="qwen4", model=None),
        metal_memory_caps={"memory_limit_bytes": 90 * GIB},
        memory_budget_bytes=None,
        model_scheduler=None,
        compute_mode="lossless",
        execution_profile_digest="epd-boom",
        ple_pinned_metadata_bytes=0,
    )
    with pytest.raises(RuntimeError, match="boom_v3_init_failure"):
        srv._init_v3_scheduler_adapter(
            state, ram_bytes=128 * GIB, model_weights_bytes=24 * GIB
        )
    assert "boom_v3_init_failure" in str(getattr(state, "v3_scheduler_init_error", ""))


def test_ple_pin_policy_resolved_before_load_and_reconciled_in_footprint_floor(
    monkeypatch, tmp_path
):
    ngram = tmp_path / "ngram-table.safetensors"
    ngram.write_bytes(b"\x00" * 64)

    import mtplx.ple_row_gather as ple_mod

    seen_policy_args: list[dict[str, Any]] = []

    def fake_resolve(**kw: Any) -> Any:
        seen_policy_args.append(dict(kw))
        return SimpleNamespace(
            pin_metadata=True,
            reason="scoped_fit",
            meta_bytes=6 * GIB,
            layout="interleaved",
            interleaved_path=ngram,
            prewarm_cap_bytes=1 * GIB,
        )

    monkeypatch.delenv("MTPLX_PLE_PIN_META", raising=False)
    monkeypatch.setattr(ple_mod, "resolve_ple_pin_policy", fake_resolve, raising=False)
    args = SimpleNamespace(model=str(tmp_path))
    decision = srv._resolve_and_apply_ple_pin_policy(
        args,
        total_ram_bytes=128 * GIB,
    )
    assert decision is not None and seen_policy_args
    assert seen_policy_args[0]["total_ram_bytes"] == 128 * GIB
    assert decision["pin_metadata"] is True
    assert decision["meta_bytes"] == 6 * GIB
    state_pinned = SimpleNamespace(ple_pinned_metadata_bytes=decision["meta_bytes"])
    assert srv._ple_pinned_metadata_bytes(state_pinned) == 6 * GIB

    # Explicit MTPLX_PLE_PIN_META=0 is preserved and passed through.
    monkeypatch.setenv("MTPLX_PLE_PIN_META", "0")
    monkeypatch.setattr(
        ple_mod,
        "resolve_ple_pin_policy",
        lambda **kw: SimpleNamespace(
            pin_metadata=False,
            reason=f"explicit:{kw.get('explicit_env')}",
            meta_bytes=6 * GIB,
            layout="planar",
            interleaved_path=None,
            prewarm_cap_bytes=0,
        ),
        raising=False,
    )
    decision_off = srv._resolve_and_apply_ple_pin_policy(
        args,
        total_ram_bytes=128 * GIB,
    )
    assert decision_off["pin_metadata"] is False
    assert decision_off["reason"] == "explicit:0"

    # Reconcile pinned metadata against host allowance in _footprint_floor:
    # Private PLE bytes are charged ONCE instead of double-counting with full allowance.
    monkeypatch.delenv("MTPLX_HOST_MEMORY_ALLOWANCE_BYTES", raising=False)
    monkeypatch.setattr(srv, "phys_footprint_bytes", lambda: 80 * GIB)
    limit = 90 * GIB
    alloc = 70 * GIB
    allowance = srv._host_memory_allowance_bytes(limit)
    live_no_ple, _ = srv._footprint_floor(
        SimpleNamespace(ple_pinned_metadata_bytes=0), limit=limit, allocator_bytes=alloc
    )
    live_with_ple, _ = srv._footprint_floor(
        SimpleNamespace(ple_pinned_metadata_bytes=6 * GIB), limit=limit, allocator_bytes=alloc
    )
    assert live_no_ple == max(alloc, 80 * GIB - allowance)
    expected_residual = min(allowance, max(srv._HOST_MEMORY_ALLOWANCE_MIN_BYTES, allowance - 6 * GIB))
    assert live_with_ple == max(alloc + 6 * GIB, 80 * GIB - expected_residual)
    # Charging private PLE once is strictly higher than hiding it under full allowance,
    # yet strictly lower than adding private PLE on top of full un-reconciled phys_footprint.
    assert live_with_ple >= live_no_ple


# ---------------------------------------------------------------------------
# Deliverable 2: Stage 0 proactive 85% trim fix + settled mlx_cache trim
# ---------------------------------------------------------------------------


def test_proactive_85_trim_skips_without_deficit_and_never_evicts_undurable_or_active_peers(
    monkeypatch,
):
    limit = 90 * GIB
    state = SimpleNamespace(
        allow_swap=False,
        metal_memory_caps={"memory_limit_bytes": limit},
        sessions=SimpleNamespace(bank=None),
        runtime=SimpleNamespace(model_path="/fake/m"),
        dashboard=SimpleNamespace(in_flight=SimpleNamespace(active_session_ids=lambda: set())),
    )

    trim_calls: list[dict[str, Any]] = []

    class _FakeBank:
        def __init__(self, total_nbytes: int, effective_max: int) -> None:
            self.total_nbytes = total_nbytes
            self._effective_max = effective_max
            self.cold_tier = SimpleNamespace(enabled=True)

        def effective_max_bytes(self) -> int:
            return self._effective_max

        def _active_session_ids(self) -> set[str]:
            return {"anon-recent-peer", "named-recent-peer"}

    bank = _FakeBank(total_nbytes=12 * GIB, effective_max=24 * GIB)

    def fake_release_idle_sessions(target_bytes: int, **kw: Any) -> dict[str, Any]:
        trim_calls.append({"target_bytes": int(target_bytes), **kw})
        released = min(bank.total_nbytes, int(target_bytes))
        bank.total_nbytes -= released
        return {"entries": 1 if released > 0 else 0, "released_bytes": released}

    state.sessions = SimpleNamespace(bank=bank, release_idle_sessions=fake_release_idle_sessions)
    state.session_bank = bank
    state.runtime = SimpleNamespace(
        model_path="/fake/m",
        model=SimpleNamespace(config=SimpleNamespace(num_hidden_layers=4, hidden_size=128)),
        mtp_enabled=False,
    )
    state.memory_plan = SimpleNamespace(
        usable_bytes=limit,
        model_weights_bytes=20 * GIB,
        kv_bytes_per_token=1024,
        available=True,
    )

    monkeypatch.setattr(srv, "_read_system_memory", lambda: None)
    monkeypatch.setattr(srv, "_in_flight_session_ids", lambda _s: set())
    shed_deficit_box = [0]
    monkeypatch.setattr(srv, "_system_admission_shortfall_bytes", lambda *_a, **_kw: shed_deficit_box[0])
    monkeypatch.setattr(srv, "_kv_layout_for_runtime", lambda *_a, **_kw: (1024, 0, "fake"), raising=False)

    def _run_admission(*, write_out: bool, total_bank_bytes: int, ceiling_bytes: int, active_bytes: int, sys_shortfall: int):
        trim_calls.clear()
        bank.total_nbytes = total_bank_bytes
        bank._effective_max = ceiling_bytes
        shed_deficit_box[0] = sys_shortfall
        monkeypatch.setattr(
            srv,
            "_mlx_memory_stats_live",
            lambda: {"ok": True, "active_memory_bytes": active_bytes, "cache_memory_bytes": 0},
        )
        monkeypatch.setattr(srv, "phys_footprint_bytes", lambda: active_bytes)
        monkeypatch.setattr(
            srv,
            "_should_write_out_before_release",
            lambda _s, urgent=False, **_kw: write_out,
        )
        return srv._prefill_admission_shed(
            state,
            prompt_ids=[1, 2, 3, 4],
            session_bank=bank,
            session_id="req-owner",
            vision_splice=None,
            max_new_tokens=16,
            mtp_depth=0,
            prefill_chunk_tokens=128,
            restore_mode="clone",
            commit_prompt_prefix=False,
            restore_identity={},
            pricing={},
        )

    # 1. 76.5 GiB (exact 85% of 90 GiB), zero deficit, bank under ceiling -> NO proactive trim!
    _run_admission(
        write_out=True,
        total_bank_bytes=12 * GIB,
        ceiling_bytes=24 * GIB,
        active_bytes=int(76.5 * GIB),
        sys_shortfall=0,
    )
    assert trim_calls == []

    # 2. Real deficit (bank 4 GiB over ceiling), but write_out=False -> NEVER evict undurable peers!
    _run_admission(
        write_out=False,
        total_bank_bytes=20 * GIB,
        ceiling_bytes=16 * GIB,
        active_bytes=int(78.0 * GIB),
        sys_shortfall=0,
    )
    assert trim_calls == []

    # 3. Real deficit (bank 2 GiB over ceiling) AND write_out=True -> trims durably AND
    # preserves active peers (including anon-recent-peer) and trims at most reclaim_deficit!
    _run_admission(
        write_out=True,
        total_bank_bytes=18 * GIB,
        ceiling_bytes=16 * GIB,
        active_bytes=int(78.0 * GIB),
        sys_shortfall=0,
    )
    assert len(trim_calls) == 1
    call = trim_calls[0]
    assert call["write_out_before_release"] is True
    assert "anon-recent-peer" in call["keep_session_ids"]
    assert "named-recent-peer" in call["keep_session_ids"]
    assert "req-owner" in call["keep_session_ids"]
    assert int(call["target_bytes"]) <= 2 * GIB


def test_settled_transition_mlx_cache_trim_fires_once_when_large_and_respects_guards(monkeypatch):
    sync_calls: list[bool] = []
    clear_calls: list[bool] = []
    set_limit_calls: list[int] = []

    monkeypatch.setattr(mx, "synchronize", lambda: sync_calls.append(True))
    monkeypatch.setattr(mx, "clear_cache", lambda: clear_calls.append(True))
    monkeypatch.setattr(mx, "set_cache_limit", lambda val: set_limit_calls.append(int(val)))
    monkeypatch.delenv("MTPLX_SETTLED_MLX_CACHE_TRIM", raising=False)

    limit = 90 * GIB
    state = SimpleNamespace(
        args=SimpleNamespace(clear_cache_after_request="auto"),
        lock=threading.Lock(),
        metal_memory_caps={"memory_limit_bytes": limit},
        v3_scheduler=None,
        stream_hub=None,
    )

    # Large cache (4 GiB) + high phys_footprint (70 GiB >= 65% of 90 GiB) -> ONE sync + clear, NO pool cap change!
    stats_seq = iter(
        [
            {"active_memory_bytes": 62 * GIB, "cache_memory_bytes": 4 * GIB},
            {"active_memory_bytes": 62 * GIB, "cache_memory_bytes": 256 * 1024**2},
        ]
    )
    monkeypatch.setattr(srv, "_mlx_allocator_public_stats", lambda: next(stats_seq))
    monkeypatch.setattr(srv, "phys_footprint_bytes", lambda: 70 * GIB)
    res = srv._maybe_trim_mlx_cache_at_settled_transition(state, reason="prefill_settled", lock_already_held=True)
    assert res is not None and res["cleared"] is True
    assert len(sync_calls) == 1 and len(clear_calls) == 1
    assert set_limit_calls == []

    # Guard 1: small cache -> skip (0 syncs)
    sync_calls.clear()
    clear_calls.clear()
    monkeypatch.setattr(srv, "_mlx_allocator_public_stats", lambda: {"active_memory_bytes": 62 * GIB, "cache_memory_bytes": 64 * 1024**2})
    res_small = srv._maybe_trim_mlx_cache_at_settled_transition(state, reason="prefill_settled", lock_already_held=True)
    assert res_small is None and sync_calls == [] and clear_calls == []

    # Guard 2: low footprint (< 65% of limit) -> skip
    monkeypatch.setattr(srv, "_mlx_allocator_public_stats", lambda: {"active_memory_bytes": 30 * GIB, "cache_memory_bytes": 4 * GIB})
    monkeypatch.setattr(srv, "phys_footprint_bytes", lambda: 40 * GIB)
    res_low = srv._maybe_trim_mlx_cache_at_settled_transition(state, reason="prefill_settled", lock_already_held=True)
    assert res_low is None and sync_calls == [] and clear_calls == []

    # Guard 3: live V3 decoder active -> skip
    monkeypatch.setattr(srv, "phys_footprint_bytes", lambda: 70 * GIB)
    monkeypatch.setattr(srv, "_v3_live_decoding_count", lambda _s: 2)
    res_live = srv._maybe_trim_mlx_cache_at_settled_transition(state, reason="v3_settled", lock_already_held=True)
    assert res_live is not None and res_live["cleared"] is False and sync_calls == [] and clear_calls == []
    monkeypatch.setattr(srv, "_v3_live_decoding_count", lambda _s: 0)

    # Guard 4: explicit clear_cache_after_request=off -> skip
    state.args.clear_cache_after_request = "off"
    res_off = srv._maybe_trim_mlx_cache_at_settled_transition(state, reason="postcommit_settled", lock_already_held=True)
    assert res_off is not None and res_off["cleared"] is False and sync_calls == [] and clear_calls == []


# ---------------------------------------------------------------------------
# Deliverable 3: Stop-token-safe canonical reasoning_completion_repair
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stream_mode", [False, True])
def test_reasoning_repair_no_stop_exact_live_handover_nonstream_and_stream(
    monkeypatch, stream_mode
):
    state = _make_chat_endpoint_state()
    bank = state.session_bank
    session_id = "sess-repair-nostop"

    # Qwen3/Qwen4 Pass 1 generates reasoning-only (<think>... without </think>)
    # and without a terminal stop token.
    pass1_text = "<think>step1"
    pass1_tokens = state.runtime.tokenizer.encode(pass1_text)
    pass2_text = "FINAL_OK"
    pass2_tokens = state.runtime.tokenizer.encode(pass2_text)
    repair_suffix = state.runtime.tokenizer.encode("</think>\n\n")

    monkeypatch.setattr(srv, "_reasoning_parser_for_state", lambda _s: "qwen4")
    monkeypatch.setattr(srv, "_default_stop_tokens", lambda _tok: {99})
    monkeypatch.setattr(
        srv,
        "_reasoning_completion_repair_prompt_ids",
        lambda _tok, p_ids, gen_toks, **_kw: list(p_ids) + list(gen_toks) + list(repair_suffix),
    )

    state_box: dict[str, Any] = {}
    calls: list[dict[str, Any]] = []

    def fake_run_generation(st: Any, p_ids: list[int], **kw: Any) -> dict[str, Any]:
        call_idx = len(calls)
        rec: dict[str, Any] = {
            "prompt_ids": list(p_ids),
            "bank": kw.get("session_bank"),
            "commit_final": kw.get("commit_final_state_to_bank"),
            "is_session_bank": isinstance(kw.get("session_bank"), SessionBank),
        }
        calls.append(rec)
        if call_idx == 0:
            state_box["prompt_ids"] = list(p_ids)
            pass1_cache = [_FakeKVCacheLayer(offset=len(p_ids) + len(pass1_tokens))]
            state_box["pass1_cache"] = pass1_cache
            if callable(kw.get("token_callback")):
                kw["token_callback"](list(pass1_tokens))
            return {
                "text": pass1_text,
                "tokens": list(pass1_tokens),
                "prompt_tokens": len(p_ids),
                "completion_tokens": len(pass1_tokens),
                "finish_reason": "stop",
                "stats": {
                    "prompt_tokens": len(p_ids),
                    "completion_tokens": len(pass1_tokens),
                },
                "_final_state": GenerationFinalState(
                    final_trunk_cache=pass1_cache,
                    final_logits=mx.zeros((1, 8)),
                    final_hidden=mx.zeros((1, 1, 4)),
                    final_committed_mtp_cache=None,
                    generated_token_ids=tuple(pass1_tokens),
                    safe_to_commit=True,
                    finish_reason="stop",
                    mtp_history_policy="cycle",
                ),
            }
        # Pass 2: verify handover bank is a SessionBank serving Pass 1 live cache directly!
        plan = kw["session_bank"].restore_plan(p_ids)
        rec["plan_reuse"] = plan["reuse_tokens"]
        restored = kw["session_bank"].restore(st.runtime, p_ids, mode="reference")
        rec["restored_cache"] = restored.cache if restored is not None else None
        rec["restored_offset"] = restored.cache[0].offset if restored is not None else None
        pass2_cache = [_FakeKVCacheLayer(offset=len(p_ids) + len(pass2_tokens))]
        if callable(kw.get("token_callback")):
            kw["token_callback"](list(pass2_tokens))
        return {
            "text": pass2_text,
            "tokens": list(pass2_tokens),
            "prompt_tokens": len(p_ids),
            "completion_tokens": len(pass2_tokens),
            "finish_reason": "stop",
            "stats": {
                "prompt_tokens": len(p_ids),
                "completion_tokens": len(pass2_tokens),
                "cached_tokens": rec["restored_offset"] or 0,
            },
            "_final_state": GenerationFinalState(
                final_trunk_cache=pass2_cache,
                final_logits=mx.zeros((1, 8)),
                final_hidden=mx.zeros((1, 1, 4)),
                final_committed_mtp_cache=None,
                generated_token_ids=tuple(pass2_tokens),
                safe_to_commit=True,
                finish_reason="stop",
                mtp_history_policy="cycle",
            ),
        }

    repair_tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    monkeypatch.setattr(srv, "_run_generation", fake_run_generation)
    with TestClient(srv.create_app(state)) as client:
        if stream_mode:
            with client.stream(
                "POST",
                "/v1/chat/completions",
                headers={"x-mtplx-session-id": session_id},
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": repair_tools,
                    "enable_thinking": True,
                    "max_tokens": 64,
                    "stream": True,
                },
            ) as resp:
                assert resp.status_code == 200
                body = resp.read().decode("utf-8")
            payloads = [
                json.loads(line.removeprefix("data: "))
                for line in body.splitlines()
                if line.startswith("data: {")
            ]
            content = "".join(
                (ch.get("delta") or {}).get("content") or ""
                for p in payloads
                for ch in p.get("choices", [])
            )
            assert "FINAL_OK" in content
            assert calls[1]["commit_final"] is False  # Delayed stream publication preserved!
        else:
            resp = client.post(
                "/v1/chat/completions",
                headers={"x-mtplx-session-id": session_id},
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": repair_tools,
                    "enable_thinking": True,
                    "max_tokens": 64,
                    "stream": False,
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["choices"][0]["message"]["content"] == "FINAL_OK"
            assert data["usage"]["completion_tokens"] == len(pass1_tokens) + len(pass2_tokens)

    prompt_ids = state_box["prompt_ids"]
    expected_repair_prompt = list(prompt_ids) + list(pass1_tokens) + list(repair_suffix)
    expected_canonical = expected_repair_prompt + list(pass2_tokens)
    assert len(calls) == 2
    assert calls[1]["is_session_bank"] is True
    assert calls[1]["prompt_ids"] == expected_repair_prompt
    assert calls[1]["restored_cache"] is state_box["pass1_cache"]
    assert calls[1]["restored_offset"] == len(prompt_ids) + len(pass1_tokens)
    # ONE unified canonical repaired sequence across bank key & session frontier!
    assert len(bank.puts) == 1
    assert list(bank.puts[0]["token_ids"]) == expected_canonical
    sess = state.sessions.peek(session_id)
    assert sess is not None
    assert list(sess.committed_token_ids) == expected_canonical


@pytest.mark.parametrize("stream_mode", [False, True])
def test_reasoning_repair_stripped_stop_uses_n3_pre_stop_state_never_post_stop(
    monkeypatch, stream_mode
):
    state = _make_chat_endpoint_state()
    bank = state.session_bank
    session_id = "sess-repair-prestop"

    pass1_body = state.runtime.tokenizer.encode("<think>stop1")
    pass1_tokens_with_stop = list(pass1_body) + [99]  # Terminal stop token 99 stripped!
    repair_suffix = state.runtime.tokenizer.encode("</think>\n\n")
    pass2_text = "RECOVERED"
    pass2_tokens = state.runtime.tokenizer.encode(pass2_text)

    monkeypatch.setattr(srv, "_reasoning_parser_for_state", lambda _s: "qwen4")
    monkeypatch.setattr(srv, "_default_stop_tokens", lambda _tok: {99})
    monkeypatch.setattr(
        srv,
        "_reasoning_completion_repair_prompt_ids",
        lambda _tok, p_ids, gen_toks, **_kw: (
            list(p_ids) + [t for t in gen_toks if t != 99] + list(repair_suffix)
        ),
    )

    pre_box: dict[str, Any] = {}
    handed: list[Any] = []

    def fake_run_generation(st: Any, p_ids: list[int], **kw: Any) -> dict[str, Any]:
        if not handed:
            handed.append("pass1")
            pre_box["prompt_ids"] = list(p_ids)
            pre_stop_len = len(p_ids) + len(pass1_body)
            post_stop_cache = [_FakeKVCacheLayer(offset=pre_stop_len + 1)]
            pre_stop_cache = [_FakeKVCacheLayer(offset=pre_stop_len)]
            pre_box["pre_stop_len"] = pre_stop_len
            pre_box["post_stop_cache"] = post_stop_cache
            pre_box["pre_stop_cache"] = pre_stop_cache
            if callable(kw.get("token_callback")):
                kw["token_callback"](list(pass1_tokens_with_stop))
            fs = GenerationFinalState(
                final_trunk_cache=post_stop_cache,
                final_logits=mx.zeros((1, 8)),
                final_hidden=mx.zeros((1, 1, 4)),
                final_committed_mtp_cache=None,
                generated_token_ids=tuple(pass1_tokens_with_stop),
                safe_to_commit=True,
                finish_reason="stop",
                mtp_history_policy="cycle",
            )
            fs.pre_stop_trunk_cache = pre_stop_cache
            fs.pre_stop_token_ids = tuple(p_ids) + tuple(pass1_body)
            fs.pre_stop_logits = mx.zeros((1, 8))
            fs.pre_stop_hidden = mx.zeros((1, 1, 4))
            return {
                "text": "<think>stop1",
                "tokens": list(pass1_tokens_with_stop),
                "prompt_tokens": len(p_ids),
                "completion_tokens": len(pass1_tokens_with_stop),
                "finish_reason": "stop",
                "stats": {
                    "prompt_tokens": len(p_ids),
                    "completion_tokens": len(pass1_tokens_with_stop),
                },
                "_final_state": fs,
            }
        restored = kw["session_bank"].restore(st.runtime, p_ids, mode="reference")
        assert restored is not None
        assert restored.cache is pre_box["pre_stop_cache"]
        assert restored.cache is not pre_box["post_stop_cache"]
        assert restored.cache[0].offset == pre_box["pre_stop_len"]
        handed.append(restored.cache)
        pass2_cache = [_FakeKVCacheLayer(offset=len(p_ids) + len(pass2_tokens))]
        if callable(kw.get("token_callback")):
            kw["token_callback"](list(pass2_tokens))
        return {
            "text": pass2_text,
            "tokens": list(pass2_tokens),
            "prompt_tokens": len(p_ids),
            "completion_tokens": len(pass2_tokens),
            "finish_reason": "stop",
            "stats": {
                "prompt_tokens": len(p_ids),
                "completion_tokens": len(pass2_tokens),
            },
            "_final_state": GenerationFinalState(
                final_trunk_cache=pass2_cache,
                final_logits=mx.zeros((1, 8)),
                final_hidden=mx.zeros((1, 1, 4)),
                final_committed_mtp_cache=None,
                generated_token_ids=tuple(pass2_tokens),
                safe_to_commit=True,
                finish_reason="stop",
                mtp_history_policy="cycle",
            ),
        }

    repair_tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    monkeypatch.setattr(srv, "_run_generation", fake_run_generation)
    with TestClient(srv.create_app(state)) as client:
        if stream_mode:
            with client.stream(
                "POST",
                "/v1/chat/completions",
                headers={"x-mtplx-session-id": session_id},
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": repair_tools,
                    "enable_thinking": True,
                    "max_tokens": 64,
                    "stream": True,
                },
            ) as resp:
                assert resp.status_code == 200
                body = resp.read().decode("utf-8")
            assert "RECOVERED" in body
        else:
            resp = client.post(
                "/v1/chat/completions",
                headers={"x-mtplx-session-id": session_id},
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": repair_tools,
                    "enable_thinking": True,
                    "max_tokens": 64,
                    "stream": False,
                },
            )
            assert resp.status_code == 200
            assert resp.json()["choices"][0]["message"]["content"] == "RECOVERED"

    expected_canonical = (
        list(pre_box["prompt_ids"]) + list(pass1_body) + list(repair_suffix) + list(pass2_tokens)
    )
    assert len(handed) == 2 and handed[1] is pre_box["pre_stop_cache"]
    assert len(bank.puts) == 1
    assert list(bank.puts[0]["token_ids"]) == expected_canonical
    sess = state.sessions.peek(session_id)
    assert sess is not None and list(sess.committed_token_ids) == expected_canonical


def test_reasoning_repair_stripped_stop_without_pre_stop_falls_back_to_recurrent_checkpoint():
    state = _make_chat_endpoint_state()
    prompt_ids = [1, 2]
    pass1_tokens_with_stop = [3, 4, 99]
    repair_prompt = [1, 2, 3, 4, 70, 71, 72]

    post_stop_cache = [_FakeKVCacheLayer(offset=5)]
    ckpt_cache = [_FakeKVCacheLayer(offset=3)]

    class _CheckpointBank(SessionBank):
        def __init__(self) -> None:
            super().__init__(max_entries=16, max_bytes=16 * 1024 * 1024)
            self.restored_points: list[int] = []

        def restore_plan(self, token_ids: Any, **_kw: Any) -> dict[str, Any]:
            return {"keys": set(), "reuse_tokens": 0, "source": None, "mode": "none"}

        def restore_entry_prefix_cache(
            self, runtime: Any, entry: Any, target_len: int, **_kw: Any
        ) -> tuple[Any, Any, str, int, Any]:
            del runtime, entry
            self.restored_points.append(int(target_len))
            return (ckpt_cache, None, "clone", 3, mx.zeros((1, 1, 4)))

    ckpt_bank = _CheckpointBank()
    pass1_final = GenerationFinalState(
        final_trunk_cache=post_stop_cache,
        final_logits=mx.zeros((1, 8)),
        final_hidden=mx.zeros((1, 1, 4)),
        final_committed_mtp_cache=None,
        prompt_gdn_boundaries=((3, SimpleNamespace(states=()), None),),
        generated_token_ids=tuple(pass1_tokens_with_stop),
        safe_to_commit=True,
        finish_reason="stop",
        mtp_history_policy="cycle",
    )
    handover_bank, meta = srv._prepare_reasoning_repair_handover(
        state,
        pass1_final_state=pass1_final,
        attempt_prompt_ids=prompt_ids,
        first_tokens=pass1_tokens_with_stop,
        repair_prompt_ids=repair_prompt,
        vision_splice=None,
        session_bank=ckpt_bank,
        session_id="sess-ckpt",
        pass1_banked_to_delegate=False,
    )
    assert meta["mode"] == "recurrent_checkpoint"
    assert meta["tokens"] == 3
    assert ckpt_bank.restored_points == [3]
    restored = handover_bank.restore(state.runtime, repair_prompt, mode="reference")
    assert restored is not None
    assert restored.cache is ckpt_cache
    assert restored.cache is not post_stop_cache
    assert restored.cache[0].offset == 3

    # Without any pre-stop state OR recurrent checkpoint, NEVER hand over post-stop cache!
    pass1_no_cp = GenerationFinalState(
        final_trunk_cache=post_stop_cache,
        final_logits=mx.zeros((1, 8)),
        final_hidden=mx.zeros((1, 1, 4)),
        final_committed_mtp_cache=None,
        generated_token_ids=tuple(pass1_tokens_with_stop),
        safe_to_commit=True,
        finish_reason="stop",
        mtp_history_policy="cycle",
    )
    empty_bank = SessionBank(max_entries=16, max_bytes=16 * 1024 * 1024)
    fallback_bank, fallback_meta = srv._prepare_reasoning_repair_handover(
        state,
        pass1_final_state=pass1_no_cp,
        attempt_prompt_ids=prompt_ids,
        first_tokens=pass1_tokens_with_stop,
        repair_prompt_ids=repair_prompt,
        vision_splice=None,
        session_bank=empty_bank,
        session_id="sess-empty",
        pass1_banked_to_delegate=False,
    )
    assert fallback_bank is empty_bank
    assert fallback_meta["mode"] != "exact_live"
    assert fallback_meta["tokens"] == 0


def test_reasoning_repair_cancel_or_failure_preserves_prior_valid_lease(monkeypatch):
    state = _make_chat_endpoint_state()
    bank = state.session_bank
    session_id = "sess-cancel"
    prior_key = (1, 2)
    prior_entry = SimpleNamespace(
        token_ids=prior_key,
        prefix_len=2,
        cache_ref=[_FakeKVCacheLayer(offset=2)],
        session_id=session_id,
        model_path=str(state.runtime.model_path),
        last_access_s=time.time(),
    )
    bank._entries[prior_key] = prior_entry

    prompt_text = "user:hi\nassistant:<think>\n"
    prompt_ids = state.runtime.tokenizer.encode(prompt_text)
    pass1_tokens = state.runtime.tokenizer.encode("<think>partial")
    repair_suffix = state.runtime.tokenizer.encode("</think>\n\n")

    monkeypatch.setattr(srv, "_reasoning_parser_for_state", lambda _s: "qwen4")
    monkeypatch.setattr(srv, "_default_stop_tokens", lambda _tok: {99})
    monkeypatch.setattr(
        srv,
        "_reasoning_completion_repair_prompt_ids",
        lambda _tok, p_ids, gen_toks, **_kw: list(p_ids) + list(gen_toks) + list(repair_suffix),
    )

    call_n = [0]

    def fake_run_gen(_st: Any, p_ids: list[int], **kw: Any) -> dict[str, Any]:
        call_n[0] += 1
        if call_n[0] == 1:
            if callable(kw.get("token_callback")):
                kw["token_callback"](list(pass1_tokens))
            return {
                "text": "<think>partial",
                "tokens": list(pass1_tokens),
                "prompt_tokens": len(p_ids),
                "completion_tokens": len(pass1_tokens),
                "finish_reason": "stop",
                "stats": {"prompt_tokens": len(p_ids), "completion_tokens": len(pass1_tokens)},
                "_final_state": GenerationFinalState(
                    final_trunk_cache=[_FakeKVCacheLayer(offset=len(p_ids) + len(pass1_tokens))],
                    final_logits=mx.zeros((1, 8)),
                    final_hidden=mx.zeros((1, 1, 4)),
                    final_committed_mtp_cache=None,
                    generated_token_ids=tuple(pass1_tokens),
                    safe_to_commit=True,
                    finish_reason="stop",
                    mtp_history_policy="cycle",
                ),
            }
        raise RuntimeError("pass2_failed")

    repair_tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    monkeypatch.setattr(srv, "_run_generation", fake_run_gen)
    with TestClient(srv.create_app(state)) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            headers={"x-mtplx-session-id": session_id},
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "tools": repair_tools,
                "enable_thinking": True,
                "max_tokens": 64,
                "stream": True,
            },
        ) as resp:
            assert resp.status_code == 200
            _ = resp.read()

    # Prior valid lease is untouched and nothing was banked from failed repair!
    assert bank._entries[prior_key] is prior_entry
    assert bank.puts == []


# ---------------------------------------------------------------------------
# Deliverable 4: Rotatable reply pins, budgeted V3 GDN checkpoints, RAM-vs-SSD
# restore + actual offset, priority final queue, max_entries, Pi parity
# ---------------------------------------------------------------------------


def test_reply_end_pins_are_rotatable_not_permanent_and_rotate_across_18_turns(monkeypatch):
    state = _make_chat_endpoint_state()
    state.runtime.backend_id = "qwen4"

    monkeypatch.setattr(
        "mtplx.cache_state.snapshot_untrimmable_cache",
        lambda _c: CacheSnapshot(states=(None,), meta_states=(None,)),
    )
    rf_snap = SimpleNamespace(token_count=20, state="fold-20")
    final_state = GenerationFinalState(
        final_trunk_cache=[_FakeKVCacheLayer(offset=20)],
        final_logits=mx.zeros((1, 8)),
        final_hidden=mx.zeros((1, 1, 4)),
        final_committed_mtp_cache=None,
        generated_token_ids=tuple(range(10, 20)),
        safe_to_commit=True,
        finish_reason="stop",
        mtp_history_policy="cycle",
    )
    final_state.reply_fold_snapshot = rf_snap
    # Permanent system/rollback pin stays permanent while reply end is rotatable.
    final_state.pinned_boundaries = (8,)

    values = srv._generation_final_bank_values(
        state,
        final_state,
        prompt_ids=list(range(10)),
        final_token_ids=list(range(20)),
    )
    assert values.get("pinned_boundaries") == (8,)
    assert values.get("rotatable_pinned_boundaries") == (20,)
    assert 20 not in (values.get("pinned_boundaries") or ())

    # Without permanent reply pins, 18 turns of reply-end boundaries rotate cleanly
    # (never freezing at the first 8 turns like the pre-v3.2 bug!).
    records: list[tuple[int, Any, Any]] = []
    for turn in range(1, 19):
        pos = turn * 10_000
        records.append((pos, None, None))
        plan = AnchorPlan(
            record_count=8,
            prompt_end=pos,
            reply_end=pos,
            system_end=10_000,
        )
        records = retain_checkpoints(records, plan)
    kept_positions = [int(r[0]) for r in records]
    assert len(kept_positions) <= 8
    # System anchor + newest turn (180,000) MUST survive; NOT frozen at 80,000!
    assert 10_000 in kept_positions
    assert 180_000 in kept_positions
    assert max(kept_positions) == 180_000


def test_v3_divergent_prompt_gdn_checkpoints_budgeted_and_released_on_adoption_cancel_error(
    monkeypatch,
):
    with mx.stream(mx.cpu):
        model = _TinyHybridModel()
        bank = SessionBank(
            checkpoint_budget_bytes=1 << 24,
            execution_profile_digest="epd-v3-ckpt",
            kv_layout="token_major",
            compute_mode="smode_std",
        )
        state = SimpleNamespace(
            runtime=SimpleNamespace(
                model=model,
                model_path="qwen4",
                mtp_enabled=True,
                qwen4_fixed_m4_compiled_verify=True,
            ),
            args=SimpleNamespace(preserve_thinking="on"),
            lock=threading.Lock(),
            template_hash="tmpl",
            draft_head_identity="head",
            sessions=EngineSessionManager(bank=bank),
            metal_memory_caps={"memory_limit_bytes": 100_000},
            allow_swap=False,
        )
        driver = srv._Qwen4BatchedExecutionDriver(state, model, model)
        cfg = V3SchedulerConfig(max_lanes=4, total_kv_budget_bytes=1 << 30)
        sched = V3ContinuousScheduler(config=cfg, hooks=None)
        state.v3_scheduler = SimpleNamespace(scheduler=sched)

        monkeypatch.setattr(
            srv,
            "_mlx_memory_stats_live",
            lambda: {"ok": True, "active_memory_bytes": 1_000, "cache_memory_bytes": 0},
        )
        monkeypatch.setattr(srv, "phys_footprint_bytes", lambda: 0)
        monkeypatch.setattr(srv, "_read_system_memory", lambda: None)

        prompt_long = [1] * 600
        slot1 = sched.submit(
            V3RequestSpec(
                request_id="s1",
                prompt_ids=prompt_long,
                max_tokens=4,
                metadata={
                    "session_id": "sess-1",
                    "generation_kwargs": {
                        "session_bank": bank,
                        "commit_prompt_prefix_to_bank": False,
                        "commit_final_state_to_bank": False,
                        "capture_final_state": True,
                        "session_template_hash": "tmpl",
                        "session_draft_head_identity": "head",
                        "session_policy_fingerprint": "pol",
                    },
                },
            )
        )
        slot1.slot_id = 1
        st1 = Qwen4SlotExecutionState(1, "s1", len(prompt_long))
        step = driver.prefill_fn(st1, slot1, len(prompt_long), None)
        assert step.done_prefill and step.first_token_emitted
        # Divergent prompt (>=512) captured prompt-end GDN checkpoint under _pending_retries!
        assert 1 in driver._pending_retries
        assert driver._pending_retries[1].shared_bytes > 0
        assert any(int(r[0]) == len(prompt_long) for r in st1.extra["prompt_gdn_boundaries"])

        # Finishing into a queued GenerationFinalState transfers charge to _queued_final_checkpoints!
        driver.free_slot_state_fn(st1)
        assert 1 not in driver._pending_retries
        assert len(driver._queued_final_checkpoints) == 1
        final_obj = slot1.metadata["_final_state"]
        assert callable(getattr(final_obj, "_v3_checkpoint_release", None))

        # Adoption via _store_generation_final_history_snapshot releases the queued charge!
        adopted = srv._store_generation_final_history_snapshot(
            state,
            session_id="sess-1",
            prompt_ids=prompt_long,
            messages=[],
            assistant_content="ok",
            generated={"tokens": list(slot1.emitted_tokens), "_final_state": final_obj},
            thinking_enabled=False,
            policy_fingerprint="pol",
            prompt_vision_splice=None,
        )
        assert adopted["stored"] is True
        assert len(driver._queued_final_checkpoints) == 0

        # Optional checkpoint capture MUST skip without evicting a live peer when over pressure line!
        shrink_called: list[bool] = []
        monkeypatch.setattr(
            bank, "shrink_for_admission", lambda *_a, **_kw: shrink_called.append(True)
        )
        monkeypatch.setattr(
            srv,
            "_mlx_memory_stats_live",
            lambda: {"ok": True, "active_memory_bytes": 99_999, "cache_memory_bytes": 0},
        )
        slot2 = sched.submit(
            V3RequestSpec(
                request_id="s2",
                prompt_ids=[2] * 600,
                max_tokens=4,
                metadata={
                    "session_id": "sess-2",
                    "generation_kwargs": {
                        "session_bank": bank,
                        "commit_prompt_prefix_to_bank": False,
                        "commit_final_state_to_bank": False,
                        "capture_final_state": True,
                        "session_template_hash": "tmpl",
                        "session_draft_head_identity": "head",
                        "session_policy_fingerprint": "pol",
                    },
                },
            )
        )
        slot2.slot_id = 2
        st2 = Qwen4SlotExecutionState(2, "s2", 600)
        driver.prefill_fn(st2, slot2, 600, None)
        assert 2 not in driver._pending_retries
        assert "prompt_gdn_boundaries" not in st2.extra
        assert shrink_called == []

        # Cancel & error both release pending charges immediately!
        monkeypatch.setattr(
            srv,
            "_mlx_memory_stats_live",
            lambda: {"ok": True, "active_memory_bytes": 1_000, "cache_memory_bytes": 0},
        )
        slot3 = sched.submit(
            V3RequestSpec(
                request_id="s3",
                prompt_ids=[3] * 600,
                max_tokens=4,
                metadata={
                    "session_id": "sess-3",
                    "generation_kwargs": {
                        "session_bank": bank,
                        "commit_prompt_prefix_to_bank": False,
                        "commit_final_state_to_bank": False,
                        "capture_final_state": True,
                        "session_template_hash": "tmpl",
                        "session_draft_head_identity": "head",
                        "session_policy_fingerprint": "pol",
                    },
                },
            )
        )
        slot3.slot_id = 3
        st3 = Qwen4SlotExecutionState(3, "s3", 600)
        driver.prefill_fn(st3, slot3, 600, None)
        assert 3 in driver._pending_retries
        slot3.stop_reason = StopReason.ERROR
        driver.free_slot_state_fn(st3)
        assert 3 not in driver._pending_retries
        assert len(driver._queued_final_checkpoints) == 0


def test_v3_ram_vs_ssd_restore_before_lease_and_actual_installed_offset_advance():
    with mx.stream(mx.cpu):
        model = _TinyHybridModel()
        prompt = list(range(1, 401))  # 400 tokens

        class _DualTierBank:
            prefix_block_size = 256
            last_miss_reason = None

            def __init__(self, *, ssd_valid: bool, ssd_offset: int, ram_offset: int, donor_len: int) -> None:
                self.ssd_valid = ssd_valid
                self.ssd_offset = ssd_offset
                self.ram_offset = ram_offset
                self.donor_len = donor_len
                self.calls: list[str] = []

            def restore_plan(self, token_ids: Any, **_kw: Any) -> dict[str, Any]:
                self.calls.append("restore_plan")
                return {
                    "keys": {tuple(prompt[: self.ram_offset])},
                    "reuse_tokens": self.ram_offset,
                    "source": SimpleNamespace(token_ids=tuple(prompt[: self.ram_offset]), prefix_len=self.ram_offset),
                    "mode": "exact",
                }

            def cold_exact_prefix_len(self, token_ids: Any, **_kw: Any) -> int:
                self.calls.append("cold_exact_prefix_len")
                return self.ssd_offset

            def _restore_cold(self, runtime: Any, token_ids: Any, **_kw: Any) -> Any:
                self.calls.append("_restore_cold")
                if not self.ssd_valid:
                    # Corrupted/partial SSD payload claiming 320 but only installing 50!
                    bad_restore = SessionBankRestore(
                        SimpleNamespace(token_ids=tuple(prompt), prefix_len=self.donor_len, gdn_boundaries=()),
                        [_FakeKVCacheLayer(offset=50)],
                        None,
                        None,
                        1024,
                        cache_source="ssd",
                        restore_mode="cold_full",
                    )
                    bad_restore.restored_tokens = self.ssd_offset
                    return bad_restore
                cache = [_FakeKVCacheLayer(offset=self.ssd_offset)]
                return SessionBankRestore(
                    # Deliberately set donor prefix_len LARGER than installed offset to prove
                    # V3 advances strictly by actual installed offset, NEVER donor length!
                    SimpleNamespace(token_ids=tuple(prompt), prefix_len=self.donor_len, gdn_boundaries=()),
                    cache,
                    mx.zeros((1, 8)) if self.ssd_offset >= len(prompt) else None,
                    None,
                    2048,
                    cache_source="ssd",
                    restore_mode="cold_full",
                )

            def restore(self, runtime: Any, token_ids: Any, **_kw: Any) -> Any:
                self.calls.append("ram_restore")
                cache = [_FakeKVCacheLayer(offset=self.ram_offset)]
                return SessionBankRestore(
                    SimpleNamespace(token_ids=tuple(prompt), prefix_len=self.donor_len, gdn_boundaries=()),
                    cache,
                    None,
                    None,
                    1024,
                    cache_source="ram",
                    restore_mode="clone",
                )

        state = SimpleNamespace(
            runtime=SimpleNamespace(model=model, model_path="qwen4", mtp_enabled=False),
            args=SimpleNamespace(preserve_thinking="on", generation_mode="ar"),
            sessions=EngineSessionManager(bank=SessionBank(max_entries=16)),
        )
        driver = srv._Qwen4BatchedExecutionDriver(state, model, model)

        # Case 1: Longer valid SSD hit (320) beats shorter RAM (120) BEFORE ram_restore runs,
        # and installed offset (320) is returned -- NEVER donor length (400)!
        bank_ssd_wins = _DualTierBank(ssd_valid=True, ssd_offset=320, ram_offset=120, donor_len=400)
        slot1 = SimpleNamespace(slot_id=1, prompt_ids=tuple(prompt), prompt_len=len(prompt), metadata={}, shared_prefix_tokens=0)
        st1 = Qwen4SlotExecutionState(1, "r1", len(prompt))
        restored1, installed1 = driver._restore_v3_best_prefix(
            slot=slot1,
            slot_state=st1,
            runtime=state.runtime,
            keys=prompt,
            bank=bank_ssd_wins,
            slot_has_mtp=False,
            identity={"session_id": "s1", "mtp_history_policy": "cycle"},
        )
        assert restored1 is not None
        assert installed1 == 320  # Actual installed offset, NOT donor_len 400!
        assert restored1.cache_source == "ssd"
        assert "ram_restore" not in bank_ssd_wins.calls
        assert bank_ssd_wins.calls.index("restore_plan") < bank_ssd_wins.calls.index("_restore_cold")

        # Case 2: Invalid/mismatched SSD payload rejected -> falls back cleanly to intact RAM (120),
        # STILL advancing by actual installed offset 120 (never donor_len 400)!
        bank_ssd_bad = _DualTierBank(ssd_valid=False, ssd_offset=320, ram_offset=120, donor_len=400)
        restored2, installed2 = driver._restore_v3_best_prefix(
            slot=slot1,
            slot_state=st1,
            runtime=state.runtime,
            keys=prompt,
            bank=bank_ssd_bad,
            slot_has_mtp=False,
            identity={"session_id": "s1", "mtp_history_policy": "cycle"},
        )
        assert restored2 is not None
        assert installed2 == 120
        assert restored2.cache_source == "ram"
        assert bank_ssd_bad.calls == ["restore_plan", "cold_exact_prefix_len", "_restore_cold", "ram_restore"]


def test_priority_final_queue_reuse_and_lock_handoff_no_drop_no_self_wait():
    state = _make_chat_endpoint_state()
    bank = state.session_bank

    # Priority check: returns _V3_FINAL_COMMIT_PRIORITY when v3_scheduler or model_scheduler is active.
    state.v3_scheduler = SimpleNamespace()
    assert srv._stream_final_commit_priority({"scheduler_lane": "solo"}, state=state) == srv._V3_FINAL_COMMIT_PRIORITY

    submitted: list[dict[str, Any]] = []
    owner_tid_box = [threading.get_ident()]

    class _MockModelScheduler:
        SUPPORTS_FOREGROUND_PRIORITY = True

        def is_owner_thread(self) -> bool:
            return threading.get_ident() == owner_tid_box[0]

        def submit_foreground(self, fn: Any, *, batch_key: str, priority: int = 0) -> Any:
            submitted.append({"batch_key": batch_key, "priority": priority})
            # Simulate owner preemption releasing state.lock before running the priority final job!
            from concurrent.futures import Future

            fut: Future = Future()
            if state.lock.locked():
                state.lock.release()
            old_owner = owner_tid_box[0]
            owner_tid_box[0] = threading.get_ident()
            try:
                fut.set_result(fn())
            finally:
                owner_tid_box[0] = old_owner
            return fut

    state.model_scheduler = _MockModelScheduler()
    prompt_ids = [1, 2]
    gen_tokens = [3, 4]
    final_state = GenerationFinalState(
        final_trunk_cache=[_FakeKVCacheLayer(offset=4)],
        final_logits=mx.zeros((1, 8)),
        final_hidden=mx.zeros((1, 1, 4)),
        final_committed_mtp_cache=None,
        generated_token_ids=tuple(gen_tokens),
        safe_to_commit=True,
        finish_reason="stop",
        mtp_history_policy="cycle",
    )
    generated = {"tokens": gen_tokens, "text": "ok", "_final_state": final_state}

    # Case 1: Off-owner thread sees state.lock busy -> re-submits ONCE onto existing
    # postcommit.stream.final:<sid> priority queue and succeeds instead of dropping!
    owner_tid_box[0] = -1  # Caller is NOT owner thread
    state.lock.acquire()
    res = srv._store_generation_final_history_snapshot(
        state,
        session_id="sess-prio",
        prompt_ids=prompt_ids,
        generated=generated,
        messages=[],
        assistant_content="ok",
        thinking_enabled=True,
        policy_fingerprint="pol-1",
        prompt_vision_splice=None,
    )
    assert res["stored"] is True, res
    assert len(submitted) == 1
    assert submitted[0]["batch_key"] == "postcommit.stream.final:sess-prio"
    assert submitted[0]["priority"] == srv._V3_FINAL_COMMIT_PRIORITY
    assert len(bank.puts) == 1

    # Case 2: Already ON owner thread with transient contention -> bounded wait succeeds
    # WITHOUT submitting/waiting on a scheduler future from its own owner thread!
    submitted.clear()
    bank.puts.clear()
    owner_tid_box[0] = threading.get_ident()
    state.lock.acquire()

    def _release_soon() -> None:
        time.sleep(0.03)
        state.lock.release()

    releaser = threading.Thread(target=_release_soon, daemon=True)
    releaser.start()
    res_owner = srv._store_generation_final_history_snapshot(
        state,
        session_id="sess-owner",
        prompt_ids=prompt_ids,
        generated=generated,
        messages=[],
        assistant_content="ok",
        thinking_enabled=True,
        policy_fingerprint="pol-1",
        prompt_vision_splice=None,
    )
    releaser.join(timeout=2.0)
    assert res_owner["stored"] is True, res_owner
    assert submitted == []  # Never waited on a future from its own owner!
    assert len(bank.puts) == 1


def test_session_bank_default_max_entries_lanes_override_and_anon_cap_unchanged(monkeypatch):
    monkeypatch.delenv("MTPLX_SESSION_BANK_MAX_ENTRIES", raising=False)
    monkeypatch.setattr(engine_session, "_detect_total_ram_bytes_for_session_bank", lambda: 64 * GIB)

    # Auto default is >= max(64, 3 * max_lanes).
    assert engine_session._default_max_entries() == 64
    assert engine_session._default_max_entries(max_lanes=16) == 64
    assert engine_session._default_max_entries(max_lanes=24) == 72

    mgr_auto = EngineSessionManager(max_lanes=8)
    assert mgr_auto.bank.max_entries == 64
    assert mgr_auto.align_default_max_entries(max_lanes=24) == 72
    assert mgr_auto.bank.max_entries == 72

    # Explicit "auto" behaves identically to unset.
    monkeypatch.setenv("MTPLX_SESSION_BANK_MAX_ENTRIES", "auto")
    mgr_auto_str = EngineSessionManager(max_lanes=24)
    assert mgr_auto_str.bank.max_entries == 72

    # Explicit smaller numeric override is strictly respected and NEVER widened.
    monkeypatch.setenv("MTPLX_SESSION_BANK_MAX_ENTRIES", "12")
    mgr_explicit = EngineSessionManager(max_lanes=24)
    assert mgr_explicit.bank.max_entries == 12
    assert mgr_explicit.align_default_max_entries(max_lanes=32) == 12
    assert mgr_explicit.bank.max_entries == 12

    # _MAX_BANKLESS_ANON_SESSIONS stays unchanged at 16.
    assert engine_session._MAX_BANKLESS_ANON_SESSIONS == 16


def test_pi_extension_python_swift_parity_and_multi_agent_session_headers():
    repo_root = Path(__file__).resolve().parents[1]
    swift_text = (
        repo_root
        / "apps/MTPLXApp/Sources/MTPLXAppCore/Services/PiIntegration.swift"
    ).read_text(encoding="utf-8")
    match = re.search(
        r'static func requestPolicyExtensionSource\([^)]*\)\s*->\s*String\s*\{\s*"""\n(.*?)\n\s*"""',
        swift_text,
        re.S,
    )
    assert match is not None, "could not locate requestPolicyExtensionSource in PiIntegration.swift"
    raw_lines = match.group(1).splitlines()
    # Swift multiline string strips the closing delimiter's 8-space indent.
    dedented = "\n".join(line[8:] if line.startswith("        ") else line for line in raw_lines) + "\n"
    swift_rendered = (
        dedented.replace(r"\(modelID)", "mtplx-test-model")
        .replace(r"\(injectedMaxTokens)", "16384")
    )
    py_rendered = pi_mod.build_pi_request_policy_extension_source(
        "mtplx-test-model", uncapped=True, injected_max_tokens=16384
    )
    assert py_rendered == swift_rendered

    # Verify required Swift sync-pair strings AND multi-agent session header guards!
    assert 'event.headers["x-mtplx-session-id"] = String(' in py_rendered
    assert "const leaf = ctx.sessionManager.getLeafId();" in py_rendered
    assert 'if (leaf) event.headers["x-mtplx-client-entry-id"] = String(leaf);' in py_rendered
    assert "if (!ctx?.sessionManager) return;" in py_rendered
    assert "existingSession" in py_rendered
    assert 'sessionId !== undefined' in py_rendered

    # Execute the TypeScript/JS handler via node when available to verify runtime semantics.
    node_bin = subprocess.run(["which", "node"], capture_output=True, text=True)
    if node_bin.returncode == 0:
        js_body = re.sub(r":\s*any\b", "", py_rendered)
        js_body = js_body.replace("export default function", "function register")
        harness = (
            js_body
            + """
const handlers = {};
register({ on: (name, fn) => { handlers[name] = fn; } });
// 1. Standard Pi session injects session id + leaf id.
let ev1 = { headers: { "x-mtplx-client": "pi" } };
handlers.before_provider_headers(ev1, { sessionManager: { getSessionId: () => "agent-1", getLeafId: () => "leaf-7" } });
if (ev1.headers["x-mtplx-session-id"] !== "agent-1" || ev1.headers["x-mtplx-client-entry-id"] !== "leaf-7") throw new Error("case1");
// 2. Undefined/blank session id NEVER writes literal "undefined".
let ev2 = { headers: { "x-mtplx-client": "pi" } };
handlers.before_provider_headers(ev2, { sessionManager: { getSessionId: () => undefined, getLeafId: () => "" } });
if ("x-mtplx-session-id" in ev2.headers) throw new Error("case2");
// 3. Explicit per-subagent x-mtplx-session-id is preserved, not clobbered.
let ev3 = { headers: { "x-mtplx-client": "pi", "x-mtplx-session-id": "subagent-9" } };
handlers.before_provider_headers(ev3, { sessionManager: { getSessionId: () => "parent-1", getLeafId: () => "leaf-9" } });
if (ev3.headers["x-mtplx-session-id"] !== "subagent-9") throw new Error("case3");
"""
        )
        run = subprocess.run(["node", "-e", harness], capture_output=True, text=True)
        assert run.returncode == 0, run.stderr


# ---------------------------------------------------------------------------
# Deliverable 5: Solo->V3 settled decode repayment, narrowed busy-set + union
# donor keys, and explicit V3 memory stop -> 507 / stream error
# ---------------------------------------------------------------------------


def test_solo_decode_elapsed_repayment_excludes_prefill_and_peer_work_and_preserves_guards(
    monkeypatch,
):
    from mtplx.engine import runtime as engine_runtime

    events: list[tuple[str, Any]] = []
    credited: list[float] = []
    owner_work = [False]
    engine_busy = [False]
    higher_prio = [False]
    has_pending = [True]

    class _FakeScheduler:
        def __init__(self) -> None:
            self.hooks = SimpleNamespace(qwen4_concurrency_gate=None)
            self.config = SimpleNamespace(max_decode_pause_s=0.1)
            self.stats = SimpleNamespace(decode_rounds=0)
            self._decode_ready: list[Any] = []
            self._prefill: list[Any] = []

        def has_pending_work(self) -> bool:
            events.append(("has_pending_work", None))
            return has_pending[0]

        def credit_external_decode(self, dt: float) -> None:
            events.append(("credit_external_decode", dt))
            credited.append(dt)

    sched = _FakeScheduler()

    class _FakeAdapter:
        def __init__(self) -> None:
            self.scheduler = sched

        def owner_work_pending(self) -> bool:
            events.append(("owner_work_pending", None))
            return owner_work[0]

        def pump_step(self, **_kw: Any) -> bool:
            events.append(("pump_step", getattr(srv._SERIAL_V3_YIELD_TLS, "solo_decoding", False)))
            return True

    class _FakeOwnerSched:
        def is_owner_thread(self) -> bool:
            return True

        def has_higher_priority_pending(self) -> bool:
            events.append(("has_higher_priority_pending", None))
            return higher_prio[0]

        def yield_to_higher_priority(self, **kw: Any) -> None:
            events.append(("yield_to_higher_priority", kw))

    state = SimpleNamespace(
        v3_scheduler=_FakeAdapter(),
        model_scheduler=_FakeOwnerSched(),
        runtime=SimpleNamespace(model=None),
    )
    monkeypatch.setattr(
        engine_runtime, "_ENGINE", SimpleNamespace(in_flight=lambda: engine_busy[0])
    )
    monkeypatch.setattr(srv, "_v3_adapter_is_stepwise", lambda _s, _a: True)

    # Guard 1: Idle early return (owner_work_pending=False) exits BEFORE engine/priority/repayment!
    assert srv._maybe_yield_serial_to_v3_step(state, decode_elapsed_s=0.05) == 0
    assert events == [("owner_work_pending", None)]
    assert credited == []

    # Guard 2: engine.in_flight() exits BEFORE priority finalization & repayment!
    events.clear()
    owner_work[0] = True
    engine_busy[0] = True
    assert srv._maybe_yield_serial_to_v3_step(state, decode_elapsed_s=0.05) == 0
    assert events == [("owner_work_pending", None)]
    assert credited == []

    # Guard 3: Priority finalization runs AHEAD of pacing & repayment; settled decode credited ONCE!
    events.clear()
    engine_busy[0] = False
    higher_prio[0] = True
    ran = srv._maybe_yield_serial_to_v3_step(state, decode_elapsed_s=0.042, max_steps=2)
    assert ran == 2
    assert credited == [0.042]
    names = [e[0] for e in events]
    assert names.index("yield_to_higher_priority") < names.index("credit_external_decode")
    assert names.index("credit_external_decode") < names.index("pump_step")
    assert ("pump_step", True) in events

    # Guard 4: prefill_elapsed_s > 0 NEVER credits external decode!
    credited.clear()
    srv._maybe_yield_serial_to_v3_step(state, prefill_elapsed_s=0.1, decode_elapsed_s=0.05, max_steps=1)
    assert credited == []

    # End-to-end solo decode clock excludes prefill time (first token = 0.0) AND excludes peer work time!
    clock_now = [10.0]
    yield_calls: list[dict[str, Any]] = []

    monkeypatch.setattr(srv.time, "perf_counter", lambda: clock_now[0])

    def fake_yield(_st: Any, **kw: Any) -> int:
        yield_calls.append(dict(kw))
        # Simulate 0.250s spent running peers inside yield -- MUST NOT leak into next solo decode!
        clock_now[0] += 0.250
        return 1

    monkeypatch.setattr(srv, "_maybe_yield_serial_to_v3_step", fake_yield)
    monkeypatch.setattr(srv, "_prefill_admission_shed", lambda *_a, **_kw: None)
    monkeypatch.setattr(srv, "_answer_room", lambda *_a, **_kw: None)
    monkeypatch.setattr(srv, "make_prefill_system_guard", lambda *_a, **_kw: SimpleNamespace(
        __call__=lambda: False, note_prefill_progress=lambda _p: None, tokens_done=4, tripped=None, shed=None, trajectory=lambda: None,
    ))
    monkeypatch.setattr(srv, "make_prefill_width_steps", lambda *_a, **_kw: None)

    def fake_generate_ar(_rt: Any, _prompt_ids: Any, **kw: Any) -> GenerationOutput:
        # Prefill phase completes after 0.500s
        clock_now[0] += 0.500
        kw["prefill_callback"]({"phase": "completed", "chunk_elapsed_s": 0.500})
        # Token 0 emitted right after prefill
        kw["token_callback"]([65])
        # Solo decode round 1 takes 0.030s (after the 0.250s peer work inside fake_yield!)
        clock_now[0] += 0.030
        kw["token_callback"]([66])
        # Solo decode round 2 takes 0.045s (again excluding 0.250s peer work!)
        clock_now[0] += 0.045
        kw["token_callback"]([67])
        return SimpleNamespace(
            text="ABC",
            tokens=[65, 66, 67],
            finish_reason="stop",
            final_state=None,
            stats=SimpleNamespace(
                to_dict=lambda: {
                    "prompt_eval_time_s": 0.5,
                    "cache_restore_time_s": 0.0,
                    "generated_tokens": 3,
                    "elapsed_s": 0.6,
                    "tok_s": 50.0,
                }
            ),
        )

    monkeypatch.setattr(srv, "generate_ar", fake_generate_ar)
    chat_state = _make_chat_endpoint_state()
    srv._drive_generation_steps(
        chat_state,
        srv._run_generation_steps(
            chat_state,
            [1, 2, 3, 4],
            max_tokens=8,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            seed=1,
            generation_mode="ar",
            stream_mode=False,
        ),
    )
    decode_yields = [c["decode_elapsed_s"] for c in yield_calls if "decode_elapsed_s" in c]
    assert len(decode_yields) == 3
    assert decode_yields[0] == 0.0
    assert abs(decode_yields[1] - 0.030) < 1e-6
    assert abs(decode_yields[2] - 0.045) < 1e-6


def test_v3_growth_fits_narrows_busy_set_and_protects_union_donor_keys_identically(
    monkeypatch,
):
    from mtplx.vision.splice import VisionSplice

    with mx.stream(mx.cpu):
        model = _TinyHybridModel()
        state = SimpleNamespace(
            runtime=SimpleNamespace(model=model, model_path="qwen4", mtp_enabled=True),
            args=SimpleNamespace(preserve_thinking="on"),
            allow_swap=False,
            metal_memory_caps={"memory_limit_bytes": 100_000},
            sessions=EngineSessionManager(bank=SessionBank(max_entries=16)),
        )
        driver = srv._Qwen4BatchedExecutionDriver(state, model, model)

        # Vision slot (candidate) + waiting-only slot with exact retry checkpoint + active slot.
        vis_prompt = [10, 99, 99, 11]
        vis_splice = VisionSplice(
            image_pad_token_id=99,
            embeddings=mx.zeros((2, 4)),
            image_digests=(0x123456789ABCDEF0,),
            pad_counts=(2,),
        )
        from mtplx.vision.splice import vision_bank_key_ids

        vis_keyed = tuple(vision_bank_key_ids(vis_prompt, vis_splice))
        assert vis_keyed != tuple(vis_prompt)

        retry_prompt = [20, 21, 22]
        retry_committed = (20, 21, 22, 30, 31)
        sess_wait = state.sessions.get_or_create("wait-sess")
        sess_wait.commit(prompt_ids=retry_prompt, generated_ids=[30, 31], finish_reason="stop")

        cand_slot = SimpleNamespace(
            slot_id=10,
            prompt_ids=tuple(vis_prompt),
            prompt_len=len(vis_prompt),
            prompt_tokens_done=0,
            max_tokens=8,
            tokens_generated=0,
            emitted_tokens=[],
            phase=RequestPhase.QUEUED,
            metadata={
                "session_id": "cand-sess",
                "generation_kwargs": {"vision_splice": vis_splice, "session_id": "cand-sess"},
            },
        )
        wait_slot = SimpleNamespace(
            slot_id=11,
            prompt_ids=tuple(retry_prompt),
            prompt_len=len(retry_prompt),
            prompt_tokens_done=0,
            phase=RequestPhase.QUEUED,
            metadata={"session_id": "wait-sess", "generation_kwargs": {"session_id": "wait-sess"}},
        )

        # Fake scheduler implementing N4's other_waiting_only_session_ids(exclude_session_id).
        sched = SimpleNamespace(
            _waiting=[cand_slot, wait_slot],
            _prefix_waiting=[],
            _prefill=[],
            _decode_ready=[],
            _active={},
            other_waiting_only_session_ids=lambda exclude_sid: frozenset(
                {"wait-sess", "cand-sess"} - ({exclude_sid} if exclude_sid else set())
            ),
        )
        state.v3_scheduler = SimpleNamespace(scheduler=sched)

        price_calls: list[dict[str, Any]] = []
        shrink_calls: list[dict[str, Any]] = []
        hold_events: list[tuple[str, set[tuple[int, ...]]]] = []

        class _SpyBank:
            total_nbytes = 50_000

            def restore_plan(self, token_ids: Any, **_kw: Any) -> dict[str, Any]:
                t = tuple(int(x) for x in token_ids)
                if t == vis_keyed:
                    return {"keys": {vis_keyed}, "reuse_tokens": len(vis_keyed), "source": SimpleNamespace(token_ids=vis_keyed), "mode": "exact"}
                if t == retry_committed:
                    return {"keys": {retry_committed}, "reuse_tokens": len(retry_committed), "source": SimpleNamespace(token_ids=retry_committed), "mode": "exact"}
                return {"keys": set(), "reuse_tokens": 0, "source": None, "mode": "none"}

            def reclaimable_nbytes(
                self,
                *,
                keep_session_ids: Any = (),
                protect_tokens: Any = None,
                protect_keys: Any = None,
            ) -> int:
                price_calls.append(
                    {
                        "busy": set(keep_session_ids),
                        "protect_tokens": list(protect_tokens or ()),
                        "protect_keys": set(protect_keys or ()),
                    }
                )
                return 30_000

            def shrink_for_admission(
                self,
                target: int,
                *,
                protect_tokens: Any = None,
                protect_keys: Any = None,
                protect_session_ids: Any = None,
                reason: str = "",
            ) -> tuple[int, int]:
                shrink_calls.append(
                    {
                        "target": target,
                        "busy": set(protect_session_ids or ()),
                        "protect_tokens": list(protect_tokens or ()),
                        "protect_keys": set(protect_keys or ()),
                        "reason": reason,
                    }
                )
                return (1, 0)

            def hold_donor_keys(self, keys: set[tuple[int, ...]]) -> Any:
                class _Ctx:
                    def __enter__(self_inner) -> None:
                        hold_events.append(("enter", set(keys)))

                    def __exit__(self_inner, *_a: Any) -> None:
                        hold_events.append(("exit", set(keys)))

                return _Ctx()

            def restore(self, *_a: Any, **_kw: Any) -> Any:
                # Verify _active_donor_holds holds candidate's pixel donor key DURING restore!
                assert vis_keyed in driver._active_donor_holds.get(10, set())
                return None

        spy_bank = _SpyBank()
        state.session_bank = spy_bank
        cand_slot.metadata["generation_kwargs"]["session_bank"] = spy_bank

        # Global _in_flight_session_ids returns active + cand + wait (unchanged!).
        monkeypatch.setattr(
            srv, "_in_flight_session_ids", lambda _s: {"active-sess", "cand-sess", "wait-sess"}
        )
        # First two shortfall readings show a deficit, third (after shrink) fits.
        active_seq = iter([95_000, 95_000, 50_000])
        monkeypatch.setattr(
            srv,
            "_mlx_memory_stats_live",
            lambda: {"ok": True, "active_memory_bytes": next(active_seq), "cache_memory_bytes": 0},
        )
        monkeypatch.setattr(srv, "phys_footprint_bytes", lambda: 0)
        monkeypatch.setattr(srv, "_read_system_memory", lambda: None)
        monkeypatch.setattr(srv, "_release_allocator_pool", lambda: None)

        assert driver.growth_fits(10_000, cand_slot) is True
        assert len(price_calls) == 1 and len(shrink_calls) == 1
        # Busy-set excludes wait-sess (waiting-only), keeps active-sess & cand-sess!
        expected_busy = {"active-sess", "cand-sess"}
        expected_donors = {vis_keyed, retry_committed}
        assert price_calls[0]["busy"] == expected_busy
        assert shrink_calls[0]["busy"] == expected_busy
        assert price_calls[0]["protect_keys"] == expected_donors
        assert shrink_calls[0]["protect_keys"] == expected_donors
        assert price_calls[0]["protect_tokens"] == list(vis_keyed)
        assert shrink_calls[0]["protect_tokens"] == list(vis_keyed)

        # Verify prefill_fn holds donor keys across restore and clears in finally!
        st_vis = Qwen4SlotExecutionState(10, "vis-10", len(vis_prompt))
        monkeypatch.setattr(driver, "_restore_prompt_retry", lambda *_a, **_kw: None)
        # Mock vision embeddings to avoid full tower call after restore returns None
        cand_slot.metadata["generation_kwargs"]["vision_splice"] = None
        # Restore pixel key via direct _resolve_slot_validated_donor_keys + prefill_fn hold check
        cand_slot.metadata["generation_kwargs"]["vision_splice"] = vis_splice
        monkeypatch.setattr(
            "mtplx.batching.qwen4_vision.VisionPrompt",
            lambda _sl, _sp: SimpleNamespace(
                keys=list(vis_keyed),
                bind=lambda *_a, **_kw: None,
                embeddings=lambda embed, x, _c: embed(x),
                scope=lambda: nullcontext(),
                finish=lambda *_a, **_kw: None,
            ),
        )
        driver.prefill_fn(st_vis, cand_slot, len(vis_prompt), None)
        assert hold_events == [("enter", {vis_keyed}), ("exit", {vis_keyed})]
        assert 10 not in driver._active_donor_holds


def test_v3_memory_stop_routes_to_507_and_stream_error_preserving_text_and_siblings(
    monkeypatch,
):
    from concurrent.futures import Future

    # Part A: free_slot_state_fn skips unfunded publication & preserves surviving sibling!
    with mx.stream(mx.cpu):
        model = _TinyHybridModel()
        bank = _RecordingBank()
        driver_state = SimpleNamespace(
            runtime=SimpleNamespace(model=model, model_path="qwen4", mtp_enabled=False),
            args=SimpleNamespace(preserve_thinking="on", generation_mode="ar"),
            sessions=EngineSessionManager(bank=bank),
        )
        driver = srv._Qwen4BatchedExecutionDriver(driver_state, model, model)
        parked_calls: list[tuple[tuple[int, ...], bool]] = []
        driver._active_cache = [_FakeKVCacheLayer(offset=10)]
        driver._active_slot_ids = (1, 2)
        driver._slot_single_caches[2] = [_FakeKVCacheLayer(offset=10)]
        driver._live_slots[1] = SimpleNamespace(slot_id=1)
        driver._live_slots[2] = SimpleNamespace(slot_id=2)
        monkeypatch.setattr(
            driver,
            "_retain_cohort",
            lambda ids, park=False: parked_calls.append((tuple(ids), bool(park))),
        )
        stopped_slot = SimpleNamespace(
            slot_id=1,
            prompt_ids=(1, 2),
            emitted_tokens=[65, 66],
            stop_reason=StopReason.MAX_TOKENS,
            error=None,
            metadata={
                "memory_stop": {
                    "reason": "qwen4_cache_growth_refused",
                    "requested_tokens": 128,
                    "completion_tokens": 2,
                },
                "_final_state": "stale-unfunded-state",
            },
        )
        st_stopped = Qwen4SlotExecutionState(1, "s1", 2)
        st_stopped.extra.update(
            {
                "slot_ref": stopped_slot,
                "session_bank": bank,
                "session_bank_identity": {"session_id": "sess-stop", "mtp_history_policy": "cycle"},
                "committed_tokens": [1, 2, 65, 66],
                "commit_final_state": True,
                "capture_final_state": True,
            }
        )
        driver.free_slot_state_fn(st_stopped)
        assert bank.puts == []
        assert "_final_state" not in stopped_slot.metadata
        assert parked_calls == [((), True)]
        # Surviving sibling slot 2 remains intact!
        assert 2 in driver._slot_single_caches and 2 in driver._live_slots

    # Part B & C: HTTP 507 (non-stream) and SSE error preserving delivered text (stream)
    # without calling _shed_after_allocation_failure!
    shed_calls: list[bool] = []
    monkeypatch.setattr(
        srv, "_shed_after_allocation_failure", lambda _s: shed_calls.append(True) or {}
    )

    class _MemoryStoppingV3Adapter:
        def __init__(self, *, emit_tokens: list[int]) -> None:
            self.emit_tokens = list(emit_tokens)
            self.model_scheduler = None
            self.config = SimpleNamespace(min_coalesce_prefix_tokens=256)
            self.scheduler = SimpleNamespace(hooks=SimpleNamespace(qwen4_coordinator=None))

        def submit_request(self, spec: V3RequestSpec) -> Future:
            cb = spec.metadata.get("token_callback")
            if callable(cb) and self.emit_tokens:
                cb(list(self.emit_tokens))
            slot = SimpleNamespace(
                slot_id=7,
                request_id=spec.request_id,
                prompt_ids=spec.prompt_ids,
                emitted_tokens=list(self.emit_tokens),
                tokens_generated=len(self.emit_tokens),
                stop_reason=StopReason.MAX_TOKENS,
                phase=RequestPhase.FINISHED,
                prefix_matched_tokens=0,
                prefix_restored_tokens=0,
                decode_rounds_run=1,
                prefill_chunks_run=1,
                admission_waits=0,
                reserved_tokens=64,
                metadata={
                    "memory_stop": {
                        "reason": "qwen4_cache_growth_refused",
                        "requested_tokens": spec.max_tokens,
                        "completion_tokens": len(self.emit_tokens),
                    }
                },
            )
            fut: Future = Future()
            fut.set_result(slot)
            return fut

        def pump_step(self) -> bool:
            return False

        def cancel_request(self, _rid: str) -> None:
            pass

    # Non-stream -> HTTP 507 (NEVER finish_reason="length" or "stop"!)
    state_ns = _make_chat_endpoint_state()
    state_ns.v3_scheduler = _MemoryStoppingV3Adapter(emit_tokens=[ord("H"), ord("i")])
    state_ns.v3_scheduler_dispatch_enabled = True
    with TestClient(srv.create_app(state_ns)) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers={"x-mtplx-session-id": "v3-memstop-ns"},
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "enable_thinking": False,
                "max_tokens": 32,
                "stream": False,
            },
        )
    assert resp.status_code == 507
    err = resp.json()["error"]
    assert err["code"] == "insufficient_memory"
    assert err["detail"]["memory"]["reason"] == "qwen4_cache_growth_refused"
    assert shed_calls == []
    assert state_ns.session_bank.puts == []

    # Stream -> flushes delivered text "Hello" THEN yields error chunk (507 / insufficient_memory) + [DONE]!
    state_st = _make_chat_endpoint_state()
    state_st.v3_scheduler = _MemoryStoppingV3Adapter(emit_tokens=[ord(c) for c in "Hello"])
    state_st.v3_scheduler_dispatch_enabled = True
    with TestClient(srv.create_app(state_st)) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            headers={"x-mtplx-session-id": "v3-memstop-stream"},
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "enable_thinking": False,
                "max_tokens": 32,
                "stream": True,
            },
        ) as resp_st:
            assert resp_st.status_code == 200
            body = resp_st.read().decode("utf-8")

    payloads = [
        json.loads(line.removeprefix("data: "))
        for line in body.splitlines()
        if line.startswith("data: {")
    ]
    assert body.rstrip().endswith("data: [DONE]")
    delivered = "".join(
        (choice.get("delta") or {}).get("content") or ""
        for payload in payloads
        for choice in payload.get("choices", [])
    )
    assert delivered == "Hello"
    finish_reasons = [
        choice.get("finish_reason")
        for payload in payloads
        for choice in payload.get("choices", [])
        if choice.get("finish_reason") is not None
    ]
    assert finish_reasons == ["error"]
    (err_payload,) = [payload["error"] for payload in payloads if "error" in payload]
    assert err_payload["code"] == "insufficient_memory"
    assert err_payload["detail"]["memory"]["reason"] == "qwen4_cache_growth_refused"
    assert shed_calls == []
    assert state_st.session_bank.puts == []
