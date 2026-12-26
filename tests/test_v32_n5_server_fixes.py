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

import contextlib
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
from tests.prompt_doubles import read_in_one_go
from mtplx.batching.layer_slices import LayerCosts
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


def _open_cold_store(base_dir: Path) -> Any:
    """A real SSD store in a temp folder, without its writer thread."""
    from mtplx.cache_bank.cold_tier import SessionBankColdTier

    cold = SessionBankColdTier(mode="off", base_dir=base_dir, min_prefix_tokens=64, block_size=128)
    cold._ensure_store()
    cold.mode = "on"
    return cold


def _save_payload(cold: Any, metadata: dict[str, Any], spec: Any) -> None:
    cold._insert_manifest(metadata)
    payload = cold.base_dir / metadata["entry_dir"] / "payload.json"
    payload.parent.mkdir(parents=True)
    payload.write_text(json.dumps(dict(metadata=metadata, payload_spec=spec)))


def _saved_hits(cold: Any, entry_id: str) -> int:
    with contextlib.closing(cold._connect()) as db:
        return int(db.execute("SELECT hits FROM entries WHERE entry_id = ?", (entry_id,)).fetchone()[0])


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

    def read_steps(self, x: Any, cache: list[Any], *, input_embeddings: Any = None, emit_logits: bool = True) -> Any:
        return read_in_one_go(self, x, cache, input_embeddings)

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
    import mtplx.memory_plan as mp_mod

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
            explicit_limit_bytes: int | None = None,
            memory_budget_bytes: int | None = None,
            headless_max: bool = False,
            resident_floor_bytes: int | None = None,
            wired_limit_bytes: int | None = None,
            ple_pinned_metadata_bytes: int = 0,
            **_extra: Any,
        ) -> "_FakeAdapter":
            captured_calls.append(
                {
                    "ram_gb": ram_gb,
                    "model_profile": model_profile,
                    "context_len": context_len,
                    "explicit_limit_bytes": explicit_limit_bytes,
                    "memory_budget_bytes": memory_budget_bytes,
                    "headless_max": headless_max,
                    "resident_floor_bytes": resident_floor_bytes,
                    "wired_limit_bytes": wired_limit_bytes,
                    "ple_pinned_metadata_bytes": ple_pinned_metadata_bytes,
                }
            )
            return cls(
                max_lanes=7,
                limit_bytes=explicit_limit_bytes or 0,
                headless_max=headless_max,
            )

    monkeypatch.setattr(v3_mod, "V3ServerSchedulerAdapter", _FakeAdapter)
    monkeypatch.setattr(
        srv, "_ServerV3SchedulerHooks", lambda _state: SimpleNamespace(qwen4_coordinator=None)
    )

    # Case A: 128 GiB host + tighter 48 GiB budget + 112 GiB explicit limit + 76.8 GiB host wire.
    # Physical RAM and budget MUST stay distinct, host wire MUST be suppressed (None),
    # and canonical explicit_limit_bytes MUST NOT be pre-clipped to the budget!
    monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", str(112 * GIB))
    monkeypatch.setattr(srv, "_LAST_RESOLVED_HEADLESS_MAX_BYTES", None)
    state_a = SimpleNamespace(
        args=SimpleNamespace(speculation="auto"),
        runtime=SimpleNamespace(model_path="/fake/model", backend_id="qwen4", model=None),
        metal_memory_caps={
            "total_ram_bytes": 128 * GIB,
            "memory_limit_bytes": 112 * GIB,
            "memory_limit_source": "env",
            "memory_limit_headless_max": False,
            "system_wired_limit_bytes": int(76.8 * GIB),
        },
        memory_budget_bytes=48 * GIB,
        model_scheduler=None,
        compute_mode="lossless",
        execution_profile_digest="epd-a",
        ple_pinned_metadata_bytes=int(2.384 * GIB),
    )
    resolved_a = srv._resolve_server_memory_plan_inputs(state_a, ram_bytes=128 * GIB)
    assert resolved_a["total_ram_bytes"] == 128 * GIB
    assert resolved_a["memory_budget_bytes"] == 48 * GIB
    assert resolved_a["budget_tighter"] is True
    assert resolved_a["explicit_limit_bytes"] == 112 * GIB
    assert resolved_a["wired_limit_bytes"] is None
    assert resolved_a["headless_max"] is False

    adapter_a = srv._init_v3_scheduler_adapter(
        state_a,
        ram_bytes=128 * GIB,
        model_weights_bytes=22 * GIB,
        resident_floor_bytes=6 * GIB,
        wired_limit_bytes=int(76.8 * GIB),
        ple_pinned_metadata_bytes=int(2.384 * GIB),
    )
    assert adapter_a is not None
    assert captured_calls[-1]["ram_gb"] == 128.0
    assert captured_calls[-1]["memory_budget_bytes"] == 48 * GIB
    assert captured_calls[-1]["explicit_limit_bytes"] == 112 * GIB
    assert captured_calls[-1]["wired_limit_bytes"] is None
    assert captured_calls[-1]["headless_max"] is False
    assert captured_calls[-1]["resident_floor_bytes"] == 6 * GIB
    assert captured_calls[-1]["ple_pinned_metadata_bytes"] == int(2.384 * GIB)

    # Case B: --memory-limit max after _resolve_memory_limit_env rewrites env to bytes
    # on an unbudgeted 128 GiB host preserves host wire, explicit_limit_bytes, and headless_max=True!
    monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", str(122 * GIB))
    monkeypatch.setattr(srv, "_LAST_RESOLVED_HEADLESS_MAX_BYTES", str(122 * GIB))
    state_b = SimpleNamespace(
        args=SimpleNamespace(speculation="auto"),
        runtime=SimpleNamespace(model_path="/fake/model", backend_id="qwen4", model=None),
        metal_memory_caps={
            "total_ram_bytes": 128 * GIB,
            "memory_limit_bytes": 122 * GIB,
            "memory_limit_source": "env",
            "memory_limit_headless_max": True,
            "system_wired_limit_bytes": 120 * GIB,
        },
        memory_budget_bytes=None,
        model_scheduler=None,
        compute_mode="lossless",
        execution_profile_digest="epd-b",
        ple_pinned_metadata_bytes=0,
    )
    resolved_b = srv._resolve_server_memory_plan_inputs(state_b, ram_bytes=128 * GIB)
    assert resolved_b["total_ram_bytes"] == 128 * GIB
    assert resolved_b["memory_budget_bytes"] is None
    assert resolved_b["wired_limit_bytes"] == 120 * GIB
    assert resolved_b["explicit_limit_bytes"] == 122 * GIB
    assert resolved_b["headless_max"] is True

    adapter_b = srv._init_v3_scheduler_adapter(
        state_b,
        ram_bytes=128 * GIB,
        model_weights_bytes=24 * GIB,
    )
    assert adapter_b is not None
    assert captured_calls[-1]["ram_gb"] == 128.0
    assert captured_calls[-1]["explicit_limit_bytes"] == 122 * GIB
    assert captured_calls[-1]["wired_limit_bytes"] == 120 * GIB
    assert captured_calls[-1]["headless_max"] is True

    # Case C: Verify real N1 memory_plan arithmetic when N1's memory_budget_bytes &
    # explicit_limit_bytes are present (48 GiB budget on 128 GiB host = 36 GiB / 7 lanes!).
    if srv._callable_accepts_keyword(mp_mod.plan_unified_admission, "explicit_limit_bytes"):
        q35_cfg = {
            "model_type": "qwen4_moe",
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "hidden_size": 2048,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "vocab_size": 248320,
        }
        profile = mp_mod.ModelMemoryProfile(
            config=q35_cfg,
            model_weights_bytes=22 * GIB,
            compute_mode="lossless",
            kv_layout="token_major",
            has_mtp=True,
            block_drafter_bytes=473 * 1024**2,
            ple_pinned_metadata_bytes=int(2.384 * GIB),
        )
        for explicit_lim in (None, 112 * GIB):
            adm = mp_mod.plan_unified_admission(
                total_ram_bytes=resolved_a["total_ram_bytes"],
                model_profile=profile,
                context_len=32_768,
                lanes=1,
                wired_limit_bytes=resolved_a["wired_limit_bytes"],
                headless_max=False,
                explicit_limit_bytes=explicit_lim,
                memory_budget_bytes=resolved_a["memory_budget_bytes"],
            )
            lanes = mp_mod.recommended_max_lanes(
                ram_gb=resolved_a["total_ram_bytes"] / GIB,
                model_profile=profile,
                context_len=32_768,
                wired_limit_bytes=resolved_a["wired_limit_bytes"],
                headless_max=False,
                explicit_limit_bytes=explicit_lim,
                memory_budget_bytes=resolved_a["memory_budget_bytes"],
            )
            assert adm.usable_engine_bytes == 36 * GIB
            assert lanes == 7


@pytest.mark.parametrize("with_device_info", [True, False])
def test_192g_raised_wired_180g_preserves_full_176g_budget_and_8_slot_growth(
    monkeypatch, with_device_info: bool
):
    """192 GiB M2 Ultra with raised 180 GiB wired limit keeps full 176 GiB across
    allocator, startup planning, V3 scheduler, and direct admission (never
    substituting the 160 GiB MLX residency cap for the 180 GiB system limit).
    """
    import mtplx.batching.v3_scheduler as v3_mod
    import mtplx.memory_plan as mp_mod

    monkeypatch.delenv("MTPLX_MEMORY_LIMIT_BYTES", raising=False)
    monkeypatch.delenv("MTPLX_WIRED_LIMIT_BYTES", raising=False)
    monkeypatch.delenv("MTPLX_ALLOW_RAISED_WIRED_UPLIFT", raising=False)
    monkeypatch.setattr(srv, "_LAST_RESOLVED_HEADLESS_MAX_BYTES", None)
    monkeypatch.setattr(mp_mod, "detect_total_ram_bytes", lambda: 192 * GIB)
    monkeypatch.setattr(mp_mod, "detect_iogpu_wired_limit_bytes", lambda: 180 * GIB)

    mlx_calls: list[tuple[str, int]] = []
    fake_mx = SimpleNamespace(
        metal=SimpleNamespace(is_available=lambda: True),
        set_memory_limit=lambda v: mlx_calls.append(("memory", int(v))),
        set_wired_limit=lambda v: mlx_calls.append(("wired", int(v))),
    )
    if with_device_info:
        fake_mx.device_info = lambda: {"max_recommended_working_set_size": 180 * GIB}

    # Exact Qwen3.8-Flash-Next Bare-Speed BF16 Lossless byte counts + 5.960 GiB pinned.
    fn_weights = 74_313_157_276
    ple_pinned = int(5.960 * GIB)
    resident_floor = fn_weights + srv._resident_floor_margin_bytes(192 * GIB)
    fn_cfg = {
        "model_type": "qwen4_exp",
        "num_hidden_layers": 48,
        "hidden_size": 2560,
        "vocab_size": 248320,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "indexer_n_heads": 4,
        "indexer_head_dim": 128,
        "indexer_compress_ratio": 4,
        "layer_types": [
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
            for i in range(48)
        ],
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "mtp_num_hidden_layers": 1,
    }

    # 1. Allocator: 176 GiB memory limit, 160 GiB MLX residency cap, 180 GiB system wired preserved.
    caps = srv._apply_metal_memory_caps(
        mx_module=fake_mx,
        total_ram_bytes=192 * GIB,
        minimum_resident_bytes=resident_floor,
    )
    assert caps["applied"] is True
    assert caps["memory_limit_bytes"] == 176 * GIB
    assert caps["mlx_residency_cap_bytes"] == 160 * GIB
    assert caps["wired_limit_bytes"] == 160 * GIB
    assert caps["system_wired_limit_bytes"] == 180 * GIB
    assert "wired_limit_requested_bytes" not in caps
    assert mlx_calls == [("memory", 176 * GIB), ("wired", 160 * GIB)]

    # 2. Canonical server memory-plan inputs preserve true 180 GiB system wired limit.
    state = SimpleNamespace(
        args=SimpleNamespace(speculation="auto", verify_core="native_v3"),
        runtime=SimpleNamespace(
            model_path="/fake/flash-next-bare-speed",
            backend_id="qwen4_exp",
            model=None,
            config=fn_cfg,
            mtp_enabled=True,
        ),
        metal_memory_caps=caps,
        memory_budget_bytes=None,
        model_scheduler=None,
        compute_mode="lossless",
        execution_profile_digest="epd-192g-m2-ultra",
        ple_pinned_metadata_bytes=ple_pinned,
        context_window=262_144,
        model_id="flash-next-bare-speed",
    )
    resolved = srv._resolve_server_memory_plan_inputs(state, ram_bytes=192 * GIB)
    assert resolved["total_ram_bytes"] == 192 * GIB
    assert resolved["wired_limit_bytes"] == 180 * GIB
    assert resolved["resident_floor_bytes"] == resident_floor

    # 3. Startup plan_memory gets 176 GiB usable with 16 GiB OS reserve.
    startup_plan = mp_mod.plan_memory(
        total_ram_bytes=resolved["total_ram_bytes"],
        model_weights_bytes=fn_weights,
        kv_bytes_per_token=mp_mod.dense_kv_bytes_per_token_from_config(fn_cfg),
        aux_bytes_per_token=mp_mod.qsa_aux_bytes_per_token_from_config(fn_cfg, has_mtp=True),
        model_max_context=262_144,
        usable_bytes_override=caps["memory_limit_bytes"],
        usable_bytes_explicit=False,
        resident_floor_bytes=resolved["resident_floor_bytes"],
        wired_limit_bytes=resolved["wired_limit_bytes"],
        ple_pinned_metadata_bytes=ple_pinned,
    )
    assert startup_plan.usable_bytes == 176 * GIB
    assert startup_plan.os_headroom_bytes == 16 * GIB
    state.memory_plan = startup_plan

    # 4. Direct unified admission agrees on 176 GiB usable and 16 GiB OS reserve.
    profile = mp_mod.ModelMemoryProfile(
        config=fn_cfg,
        model_weights_bytes=fn_weights,
        compute_mode="lossless",
        kv_layout="token_major",
        has_mtp=True,
        ple_pinned_metadata_bytes=ple_pinned,
    )
    direct_adm = mp_mod.plan_unified_admission(
        total_ram_bytes=192 * GIB,
        model_profile=profile,
        context_len=32_768,
        lanes=8,
        chunk_size=2048,
        resident_floor_bytes=resident_floor,
    )
    assert direct_adm.admitted is True
    assert direct_adm.usable_engine_bytes == 176 * GIB
    assert direct_adm.os_headroom_bytes == 16 * GIB

    # 5. Real V3 scheduler adapter on M2 Ultra with stubbed growth guard gets 176 GiB
    #    and accepts 8 slots x 172,032 reserved rows (46.8 GiB <= ~97.36 GiB budget).
    from mtplx.batching.admission import HeldPools

    monkeypatch.setattr(srv, "_qwen4_model_and_lm_for_state", lambda _s: (object(), object()))
    m2_ultra = v3_mod.device_work_profile_for_chip("m2_ultra")
    stub_hooks = SimpleNamespace(
        qwen4_driver=SimpleNamespace(growth_fits=lambda _peak, _slot: True, draft_base=lambda _slot: 0, held_pools=HeldPools),
        qwen4_coordinator=None,
    )
    adapter = srv._init_v3_scheduler_adapter(
        state,
        ram_bytes=192 * GIB,
        model_config=fn_cfg,
        model_weights_bytes=fn_weights,
        context_len=262_144,
        hooks=stub_hooks,
        device_profile=m2_ultra,
        resident_floor_bytes=resolved["resident_floor_bytes"],
        ple_pinned_metadata_bytes=ple_pinned,
    )
    assert adapter is not None
    assert adapter.config.admission_budget is not None
    assert adapter.config.admission_budget.usable_engine_bytes == 176 * GIB
    assert adapter.config.admission_budget.os_headroom_bytes == 16 * GIB
    assert adapter.max_lanes >= 8
    cap = adapter.scheduler.qwen4_capacity
    assert cap is not None

    slots = []
    for i in range(8):
        slot = adapter.scheduler.submit(
            V3RequestSpec(
                request_id=f"req-{i}",
                prompt_ids=[1] * 1024,
                max_tokens=172_032,
                verify_width=4,
            )
        )
        slot.reserved_tokens = 172_032
        slots.append(slot)
    peak = adapter.scheduler._qwen4_peak_locked(slots)
    # 8 x 172,032 rows costs ~46.8 GiB in one page pool; with the full 176 GiB envelope the V3
    # growth budget is ~95.86 GiB at 64 lanes (vs ~79.86 GiB when mis-budgeted at 160 GiB).
    expected_budget = (
        176 * GIB
        - fn_weights
        - ple_pinned
        - adapter.config.admission_budget.transient_peak_bytes
    )
    assert cap.budget_bytes == expected_budget
    assert cap.budget_bytes == pytest.approx(95.86 * GIB, abs=0.25 * GIB)
    assert peak == pytest.approx(46.79 * GIB, abs=0.25 * GIB)
    assert peak <= cap.budget_bytes
    assert adapter.scheduler._qwen4_growth_fits(slots, peak, slots[0]) is True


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
    import os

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
            # Unbounded prewarm cap MUST stay None (never collapsed to 0!).
            prewarm_cap_bytes=None,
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
    assert decision["prewarm_cap_bytes"] is None
    assert "MTPLX_PLE_PIN_META" not in os.environ

    # Explicit pin_metadata=False with tightened prewarm_cap_bytes=0 preserves 0
    # and NEVER mutates process env vars!
    monkeypatch.setattr(
        ple_mod,
        "resolve_ple_pin_policy",
        lambda **kw: SimpleNamespace(
            pin_metadata=False,
            reason="scoped_auto_unpin",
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
    assert decision_off["prewarm_cap_bytes"] == 0
    assert "MTPLX_PLE_PIN_META" not in os.environ

    # Post-attachment actual pinned byte accounting:
    # 1. Shared native SSD table attached to 3 layers -> counted ONCE!
    shared_native = SimpleNamespace(
        closed=False,
        pinned_meta_bytes=2 * GIB,
        stats=lambda: {"pinned_meta_bytes": 2 * GIB},
    )
    shared_sidecar = SimpleNamespace(_native_ssd=shared_native, _segmented_table=None)
    layers_shared = [
        SimpleNamespace(
            ple=SimpleNamespace(
                ple_embedding=SimpleNamespace(
                    ngram_embedding=SimpleNamespace(_sidecar=shared_sidecar)
                )
            )
        )
        for _ in range(3)
    ]
    rt_native = SimpleNamespace(model=SimpleNamespace(layers=layers_shared))
    assert srv._attached_ple_pinned_metadata_bytes(rt_native) == 2 * GIB

    # 2. GPU-resident PLE table (no _sidecar) -> 0 private pinned bytes!
    layers_gpu = [
        SimpleNamespace(
            ple=SimpleNamespace(
                ple_embedding=SimpleNamespace(
                    _gpu_ple_table=SimpleNamespace(table_bytes=32 * GIB),
                    ngram_embedding=SimpleNamespace(_sidecar=None),
                )
            )
        )
    ]
    rt_gpu = SimpleNamespace(model=SimpleNamespace(layers=layers_gpu))
    assert srv._attached_ple_pinned_metadata_bytes(rt_gpu) == 0

    # 3. Multi-shard segmented PLE table (_native_ssd is None) -> 0 private pinned bytes!
    seg_sidecar = SimpleNamespace(_native_ssd=None, _segmented_table=SimpleNamespace(shards=4))
    layers_seg = [
        SimpleNamespace(
            ple=SimpleNamespace(
                ple_embedding=SimpleNamespace(
                    ngram_embedding=SimpleNamespace(_sidecar=seg_sidecar)
                )
            )
        )
    ]
    rt_seg = SimpleNamespace(model=SimpleNamespace(layers=layers_seg))
    assert srv._attached_ple_pinned_metadata_bytes(rt_seg) == 0

    # Confirmed 0 is AUTHORITATIVE: NEVER replaced with pre-load ple_pin_decision.meta_bytes!
    state_confirmed_zero = SimpleNamespace(
        ple_pinned_metadata_bytes=0,
        ple_pin_decision=SimpleNamespace(pin_metadata=True, meta_bytes=6 * GIB),
        runtime=rt_gpu,
    )
    assert srv._ple_pinned_metadata_bytes(state_confirmed_zero) == 0

    state_runtime_zero = SimpleNamespace(
        ple_pin_decision=SimpleNamespace(pin_metadata=True, meta_bytes=6 * GIB),
        runtime=rt_seg,
    )
    assert srv._ple_pinned_metadata_bytes(state_runtime_zero) == 0

    # Reconcile pinned metadata against host allowance in _footprint_floor:
    # Confirmed 0 charges ZERO phantom private bytes even when ple_pin_decision estimated 6 GiB.
    monkeypatch.delenv("MTPLX_HOST_MEMORY_ALLOWANCE_BYTES", raising=False)
    monkeypatch.setattr(srv, "phys_footprint_bytes", lambda: 80 * GIB)
    limit = 90 * GIB
    alloc = 70 * GIB
    allowance = srv._host_memory_allowance_bytes(limit)
    live_no_ple, fields_no_ple = srv._footprint_floor(
        state_confirmed_zero, limit=limit, allocator_bytes=alloc
    )
    live_with_ple, _ = srv._footprint_floor(
        SimpleNamespace(ple_pinned_metadata_bytes=6 * GIB), limit=limit, allocator_bytes=alloc
    )
    assert "ple_pinned_metadata_bytes" not in fields_no_ple
    assert live_no_ple == max(alloc, 80 * GIB - allowance)
    expected_residual = min(allowance, max(srv._HOST_MEMORY_ALLOWANCE_MIN_BYTES, allowance - 6 * GIB))
    assert live_with_ple == max(alloc + 6 * GIB, 80 * GIB - expected_residual)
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

    def fake_release_idle_sessions(
        target_bytes: int, *, durable_only: bool = False, **kw: Any
    ) -> dict[str, Any]:
        trim_calls.append({"target_bytes": int(target_bytes), "durable_only": durable_only, **kw})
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
            lambda **_kw: write_out,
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
    assert call["durable_only"] is True
    assert "anon-recent-peer" in call["keep_session_ids"]
    assert "named-recent-peer" in call["keep_session_ids"]
    assert "req-owner" in call["keep_session_ids"]
    assert int(call["target_bytes"]) <= 2 * GIB

    # 4. Real SessionBank + EngineSessionManager with an idle unpublished entry
    # without a queued write at 78/90 GiB and 0 admission shortfall: durable_only=True
    # MUST NOT drop the unpublished entry with 0 writes!
    with mx.stream(mx.cpu):
        real_cold = SimpleNamespace(
            enabled=True,
            remaining_hourly_write_budget_bytes=lambda: 16 * GIB,
            has_published=lambda *_a, **_kw: False,
            contains_prefix=lambda *_a, **_kw: False,
            enqueue=lambda *_a, **_kw: False,
        )
        real_bank = SessionBank(max_entries=16, max_bytes=64 * 1024 * 1024, cold_tier=real_cold)
        real_model = _TinyHybridModel()
        rt_real = SimpleNamespace(
            model=real_model,
            model_path="/fake/m",
            mtp_enabled=False,
            make_cache=real_model.make_cache,
        )
        unpub_cache = real_model.make_cache()
        real_model(mx.array([[1] * 64], dtype=mx.int32), cache=unpub_cache)
        entry = real_bank.put(
            runtime=rt_real,
            token_ids=tuple(range(1, 65)),
            cache=unpub_cache,
            logits=mx.zeros((1, 8)),
            hidden=mx.zeros((1, 1, 4)),
            session_id="idle-unpublished",
            keep_live_ref=True,
        )
        assert entry is not None and len(real_bank._entries) == 1
        real_bank._effective_max_override = 1  # Simulate bank over dynamic ceiling
        monkeypatch.setattr(real_bank, "effective_max_bytes", lambda: 1)
        real_mgr = EngineSessionManager(bank=real_bank)
        real_state = SimpleNamespace(
            allow_swap=False,
            metal_memory_caps={"memory_limit_bytes": limit},
            sessions=real_mgr,
            session_bank=real_bank,
            runtime=rt_real,
            memory_plan=state.memory_plan,
            dashboard=state.dashboard,
        )
        monkeypatch.setattr(
            srv,
            "_mlx_memory_stats_live",
            lambda: {"ok": True, "active_memory_bytes": int(78 * GIB), "cache_memory_bytes": 0},
        )
        monkeypatch.setattr(srv, "phys_footprint_bytes", lambda: int(78 * GIB))
        monkeypatch.setattr(
            srv, "_should_write_out_before_release", lambda **_kw: True
        )
        shed_deficit_box[0] = 0
        srv._prefill_admission_shed(
            real_state,
            prompt_ids=[9, 10, 11, 12],
            session_bank=real_bank,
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
        # Unpublished entry stays intact in RAM (NEVER dropped with 0 writes)!
        assert tuple(range(1, 65)) in real_bank._entries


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
    with monkeypatch.context() as mp:
        mp.setattr(srv, "_v3_live_decoding_count", lambda _s: 2)
        res_live = srv._maybe_trim_mlx_cache_at_settled_transition(state, reason="v3_settled", lock_already_held=True)
        assert res_live is not None and res_live["cleared"] is False and sync_calls == [] and clear_calls == []

    # Guard 4: explicit clear_cache_after_request=off -> skip
    state.args.clear_cache_after_request = "off"
    res_off = srv._maybe_trim_mlx_cache_at_settled_transition(state, reason="postcommit_settled", lock_already_held=True)
    assert res_off is not None and res_off["cleared"] is False and sync_calls == [] and clear_calls == []

    # Guard 5: Real ModelWorkScheduler priority preemption handoff while one solo owner
    # is suspended and ZERO V3 routes exist -> postcommit_settled MUST defer trim,
    # while the owner's own un-preempted prefill_settled STILL trims normally!
    from mtplx.model_scheduler import ModelWorkScheduler

    sync_calls.clear()
    clear_calls.clear()
    preempt_state = _make_chat_endpoint_state()
    preempt_state.args.clear_cache_after_request = "auto"
    preempt_state.v3_scheduler = None  # Zero V3 routes!
    preempt_state.metal_memory_caps = {"memory_limit_bytes": 90 * GIB}
    model_sched = ModelWorkScheduler(name="test-preempt-trim")
    preempt_state.model_scheduler = model_sched
    monkeypatch.setattr(
        srv,
        "_mlx_allocator_public_stats",
        lambda: {"active_memory_bytes": 62 * GIB, "cache_memory_bytes": 8 * GIB},
    )
    monkeypatch.setattr(srv, "phys_footprint_bytes", lambda: 70 * GIB)
    try:
        tok_pc = preempt_state.runtime.tokenizer
        msgs_pc = [srv.ChatMessage(role="user", content="hi")]
        prompt_ids_pc = tok_pc.apply_chat_template(
            [{"role": "user", "content": "hi"}], tokenize=True, add_generation_prompt=True
        )
        full_ids_pc = tok_pc.apply_chat_template(
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
            tokenize=True,
            add_generation_prompt=False,
        )
        gen_toks_pc = full_ids_pc[len(prompt_ids_pc) :]
        final_state_pc = GenerationFinalState(
            final_trunk_cache=[_FakeKVCacheLayer(offset=len(full_ids_pc))],
            final_logits=mx.zeros((1, 8)),
            final_hidden=mx.zeros((1, 1, 4)),
            final_committed_mtp_cache=None,
            generated_token_ids=tuple(gen_toks_pc),
            safe_to_commit=True,
            finish_reason="stop",
            mtp_history_policy="cycle",
        )
        solo_started = threading.Event()
        prio_queued = threading.Event()
        outcome_box: dict[str, Any] = {}

        def _solo_owner_job() -> None:
            with preempt_state.lock:
                with srv._owner_preemption_guard(preempt_state, solo_session_id="solo-active"):
                    solo_started.set()
                    assert prio_queued.wait(timeout=3.0)
                    # Yield to the priority final postcommit while solo owner is suspended!
                    model_sched.yield_to_higher_priority(
                        one_batch_prefix="postcommit.stream.final:",
                        minimum_priority=srv._V3_FINAL_COMMIT_PRIORITY,
                    )
                    # After preemption resumes, owner's own prefill_settled transition runs normally!
                    outcome_box["own_prefill"] = srv._maybe_trim_mlx_cache_at_settled_transition(
                        preempt_state, reason="prefill_settled", lock_already_held=True
                    )

        solo_fut = model_sched.submit_foreground(_solo_owner_job, batch_key="solo.run")
        assert solo_started.wait(timeout=3.0)
        prio_fut = model_sched.submit_foreground(
            lambda: srv._store_generation_final_history_snapshot(
                preempt_state,
                session_id="peer-final",
                prompt_ids=list(prompt_ids_pc),
                generated={"tokens": list(gen_toks_pc), "text": "ok", "_final_state": final_state_pc},
                messages=msgs_pc,
                assistant_content="ok",
                thinking_enabled=False,
                policy_fingerprint="pol",
                prompt_vision_splice=None,
                _from_priority_queue=True,
            ),
            batch_key="postcommit.stream.final:peer-final",
            priority=srv._V3_FINAL_COMMIT_PRIORITY,
        )
        prio_queued.set()
        pc_outcome = prio_fut.result(timeout=5.0)
        solo_fut.result(timeout=5.0)
        assert pc_outcome["stored"] is True
        # Postcommit inside preemption handoff deferred trim -> NO settled_mlx_cache_trim!
        assert "settled_mlx_cache_trim" not in (pc_outcome.get("timing") or {})
        # Owner's own prefill_settled ran ONCE (NOT twice)!
        assert outcome_box["own_prefill"] is not None and outcome_box["own_prefill"]["cleared"] is True
        assert len(sync_calls) == 1 and len(clear_calls) == 1
    finally:
        model_sched.shutdown(wait=True)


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
            pass1_fs = GenerationFinalState(
                final_trunk_cache=pass1_cache,
                final_logits=mx.zeros((1, 8)),
                final_hidden=mx.zeros((1, 1, 4)),
                final_committed_mtp_cache=None,
                generated_token_ids=tuple(pass1_tokens),
                safe_to_commit=True,
                finish_reason="stop",
                mtp_history_policy="cycle",
            )
            pass1_fs.captured_content_token_ids = tuple(p_ids) + tuple(pass1_tokens)
            pass1_fs.captured_physical_offset = len(p_ids) + len(pass1_tokens)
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
                "_final_state": pass1_fs,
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
        pass2_fs = GenerationFinalState(
            final_trunk_cache=pass2_cache,
            final_logits=mx.zeros((1, 8)),
            final_hidden=mx.zeros((1, 1, 4)),
            final_committed_mtp_cache=None,
            generated_token_ids=tuple(pass2_tokens),
            safe_to_commit=True,
            finish_reason="stop",
            mtp_history_policy="cycle",
        )
        pass2_fs.captured_content_token_ids = tuple(p_ids) + tuple(pass2_tokens)
        pass2_fs.captured_physical_offset = len(p_ids) + len(pass2_tokens)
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
            "_final_state": pass2_fs,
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
    # Pass 1 stays PRIVATE (commit_final_state_to_bank=False) on BOTH stream and non-stream!
    assert calls[0]["commit_final"] is False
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

    # Equal-length captured_content_token_ids mismatch MUST be rejected (never exact_live)!
    bad_fs = GenerationFinalState(
        final_trunk_cache=[_FakeKVCacheLayer(offset=5)],
        final_logits=mx.zeros((1, 8)),
        final_hidden=mx.zeros((1, 1, 4)),
        final_committed_mtp_cache=None,
        generated_token_ids=(3, 4, 5),
        safe_to_commit=True,
        finish_reason="stop",
        mtp_history_policy="cycle",
    )
    bad_fs.captured_content_token_ids = (9, 9, 3, 4, 5)
    bad_fs.captured_physical_offset = 5
    _, bad_meta = srv._prepare_reasoning_repair_handover(
        state,
        pass1_final_state=bad_fs,
        attempt_prompt_ids=[1, 2],
        first_tokens=[3, 4, 5],
        repair_prompt_ids=[1, 2, 3, 4, 5, 70, 71],
        vision_splice=None,
        session_bank=bank,
        session_id=session_id,
        pass1_banked_to_delegate=False,
    )
    assert bad_meta["mode"] == "none" and bad_meta["tokens"] == 0


@pytest.mark.parametrize("stream_mode", [False, True])
def test_reasoning_repair_stripped_stop_uses_n3_pre_stop_state_never_post_stop(
    monkeypatch, stream_mode
):
    from mtplx.cache_state import snapshot_untrimmable_cache

    with mx.stream(mx.cpu):
        model = _TinyHybridModel()
        state = _make_chat_endpoint_state()
        state.runtime.model = model
        state.runtime.make_cache = model.make_cache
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
            with mx.stream(mx.cpu):
                if not handed:
                    assert kw.get("commit_final_state_to_bank") is False
                    handed.append("pass1")
                    pre_box["prompt_ids"] = list(p_ids)
                    pre_stop_ids = tuple(p_ids) + tuple(pass1_body)
                    pre_stop_len = len(pre_stop_ids)
                    # ONE real hybrid live cache (N3's actual shape, zero fabricated second cache!):
                    # forward pre-stop prefix, snapshot recurrent state, then forward terminal stop!
                    live_cache = model.make_cache()
                    model(mx.array([list(pre_stop_ids)], dtype=mx.int32), cache=live_cache)
                    mx.eval(live_cache[0].state, live_cache[1][0])
                    pre_rec_snap = snapshot_untrimmable_cache(live_cache)
                    model(mx.array([[99]], dtype=mx.int32), cache=live_cache)
                    mx.eval(live_cache[0].state, live_cache[1][0])
                    assert live_cache[0].offset == pre_stop_len + 1
                    assert int(live_cache[1][0].item()) == pre_stop_len + 1
                    pre_box["pre_stop_len"] = pre_stop_len
                    pre_box["live_cache"] = live_cache
                    if callable(kw.get("token_callback")):
                        kw["token_callback"](list(pass1_tokens_with_stop))
                    fs = GenerationFinalState(
                        final_trunk_cache=live_cache,
                        final_logits=mx.zeros((1, 8)),
                        final_hidden=mx.zeros((1, 1, 4)),
                        final_committed_mtp_cache=None,
                        generated_token_ids=tuple(pass1_tokens_with_stop),
                        safe_to_commit=True,
                        finish_reason="stop",
                        mtp_history_policy="cycle",
                    )
                    fs.captured_content_token_ids = pre_stop_ids + (99,)
                    fs.captured_physical_offset = pre_stop_len + 1
                    fs.terminal_stop_token_id = 99
                    # N3's exact PreStopBoundaryState contract (no second cache field!):
                    fs.pre_stop_state = SimpleNamespace(
                        content_token_ids=pre_stop_ids,
                        physical_offset=pre_stop_len,
                        stop_token_id=99,
                        has_recurrent=True,
                        recurrent_snapshot=pre_rec_snap,
                        logits=mx.zeros((1, 8)),
                        hidden=mx.zeros((1, 1, 4)),
                        block_draft_ring=None,
                        ring_evicted_oldest=None,
                        committed_mtp_offset=None,
                        committed_mtp_recurrent_snapshot=None,
                        vision_pad_count=0,
                    )
                    pre_box["pass1_fs"] = fs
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
                assert restored.cache is pre_box["live_cache"]
                assert restored.cache[0].offset == pre_box["pre_stop_len"]
                mx.eval(restored.cache[1][0])
                # Recurrent state MUST be rewound to pre_stop_len, NOT post-stop!
                assert int(restored.cache[1][0].item()) == pre_box["pre_stop_len"]
                assert pre_box["pass1_fs"].safe_to_commit is False
                handed.append(restored.cache)
                pass2_cache = model.make_cache()
                model(
                    mx.array([list(p_ids) + list(pass2_tokens)], dtype=mx.int32),
                    cache=pass2_cache,
                )
                mx.eval(pass2_cache[0].state, pass2_cache[1][0])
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
        assert len(handed) == 2 and handed[1] is pre_box["live_cache"]
        assert len(bank.puts) == 1
        assert list(bank.puts[0]["token_ids"]) == expected_canonical
        sess = state.sessions.peek(session_id)
        assert sess is not None and list(sess.committed_token_ids) == expected_canonical

        # If Pass 1 WAS already banked as a live reference lease, _prepare_reasoning_repair_handover
        # MUST build a genuine private clone via restore_cache(cloned, snap) and NEVER mutate
        # or clear the banked 4-token live lease!
        real_bank = SessionBank(max_entries=16, max_bytes=64 * 1024 * 1024)
        rt_clone = SimpleNamespace(
            model=model,
            model_path="qwen4",
            mtp_enabled=False,
            tokenizer=state.runtime.tokenizer,
            make_cache=model.make_cache,
        )
        clone_state = SimpleNamespace(runtime=rt_clone, model_scheduler=None, lock=threading.Lock())
        banked_cache = model.make_cache()
        model(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=banked_cache)
        banked_entry = real_bank.put(
            runtime=rt_clone,
            token_ids=(1, 2, 3, 4),
            cache=banked_cache,
            logits=mx.zeros((1, 8)),
            hidden=mx.zeros((1, 1, 4)),
            session_id="sess-banked-clone",
            keep_live_ref=True,
        )
        assert banked_entry is not None and banked_entry.cache_ref is banked_cache
        banked_fs = GenerationFinalState(
            final_trunk_cache=banked_cache,
            final_logits=mx.zeros((1, 8)),
            final_hidden=mx.zeros((1, 1, 4)),
            final_committed_mtp_cache=None,
            generated_token_ids=(3, 4),
            safe_to_commit=True,
            finish_reason="stop",
            mtp_history_policy="cycle",
        )
        banked_fs.captured_content_token_ids = (1, 2, 3, 4)
        banked_fs.captured_physical_offset = 4
        overlay, ho_meta = srv._prepare_reasoning_repair_handover(
            clone_state,
            pass1_final_state=banked_fs,
            attempt_prompt_ids=[1, 2],
            first_tokens=[3, 4],
            repair_prompt_ids=[1, 2, 3, 4, 70, 71],
            vision_splice=None,
            session_bank=real_bank,
            session_id="sess-banked-clone",
            pass1_banked_to_delegate=True,
        )
        assert ho_meta["mode"] == "final_exact" and ho_meta["tokens"] == 4
        restored_clone = overlay.restore(rt_clone, [1, 2, 3, 4, 70, 71], mode="reference")
        assert restored_clone is not None
        assert restored_clone.cache is not banked_cache  # Genuine private clone!
        assert restored_clone.cache[0].offset == 4
        # Mutating the private clone leaves the banked 4-token live lease 100% intact!
        model(mx.array([[70, 71]], dtype=mx.int32), cache=restored_clone.cache)
        assert banked_cache[0].offset == 4
        assert banked_entry.cache_ref is banked_cache
        assert (
            real_bank.restore_plan(
                [1, 2, 3, 4, 70], model_path="qwen4", mtp_enabled=False
            )["reuse_tokens"]
            == 4
        )


def test_reasoning_repair_stripped_stop_without_pre_stop_falls_back_to_recurrent_checkpoint():
    from mtplx.cache_state import snapshot_untrimmable_cache

    with mx.stream(mx.cpu):
        model = _TinyHybridModel()
        state = _make_chat_endpoint_state()
        state.generation_executor = None
        state.runtime.model = model
        state.runtime.make_cache = model.make_cache
        prompt_ids = [1, 2]
        pass1_tokens_with_stop = [3, 4, 99]
        repair_prompt = [1, 2, 3, 4, 70, 71, 72]

        # Build a REAL hybrid cache with a valid recurrent checkpoint at offset 3
        # and post-stop state at offset 5 (zero mocked restore_entry_prefix_cache!).
        post_stop_cache = model.make_cache()
        model(mx.array([[1, 2, 3]], dtype=mx.int32), cache=post_stop_cache)
        cp3_snap = snapshot_untrimmable_cache(post_stop_cache)
        model(mx.array([[4, 99]], dtype=mx.int32), cache=post_stop_cache)
        assert post_stop_cache[0].offset == 5
        assert int(post_stop_cache[1][0].item()) == 5

        real_bank = SessionBank(max_entries=16, max_bytes=16 * 1024 * 1024)
        pass1_final = GenerationFinalState(
            final_trunk_cache=post_stop_cache,
            final_logits=mx.zeros((1, 8)),
            final_hidden=mx.zeros((1, 1, 4)),
            final_committed_mtp_cache=None,
            prompt_gdn_boundaries=((3, cp3_snap, mx.zeros((1, 1, 4))),),
            generated_token_ids=tuple(pass1_tokens_with_stop),
            safe_to_commit=True,
            finish_reason="stop",
            mtp_history_policy="cycle",
        )
        pass1_final.captured_content_token_ids = (1, 2, 3, 4, 99)
        pass1_final.captured_physical_offset = 5
        handover_bank, meta = srv._prepare_reasoning_repair_handover(
            state,
            pass1_final_state=pass1_final,
            attempt_prompt_ids=prompt_ids,
            first_tokens=pass1_tokens_with_stop,
            repair_prompt_ids=repair_prompt,
            vision_splice=None,
            session_bank=real_bank,
            session_id="sess-ckpt",
            pass1_banked_to_delegate=False,
        )
        assert meta["mode"] == "recurrent_checkpoint"
        assert meta["tokens"] == 3
        assert pass1_final.safe_to_commit is False
        restored = handover_bank.restore(state.runtime, repair_prompt, mode="reference")
        assert restored is not None
        assert restored.cache[0].offset == 3
        assert int(restored.cache[1][0].item()) == 3

        # Without any pre-stop state OR recurrent checkpoint, NEVER hand over post-stop cache!
        post_stop_only = model.make_cache()
        model(mx.array([[1, 2, 3, 4, 99]], dtype=mx.int32), cache=post_stop_only)
        pass1_no_cp = GenerationFinalState(
            final_trunk_cache=post_stop_only,
            final_logits=mx.zeros((1, 8)),
            final_hidden=mx.zeros((1, 1, 4)),
            final_committed_mtp_cache=None,
            generated_token_ids=tuple(pass1_tokens_with_stop),
            safe_to_commit=True,
            finish_reason="stop",
            mtp_history_policy="cycle",
        )
        pass1_no_cp.captured_content_token_ids = (1, 2, 3, 4, 99)
        pass1_no_cp.captured_physical_offset = 5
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
        assert fallback_meta["mode"] == "none"
        assert fallback_meta["tokens"] == 0


@pytest.mark.parametrize("stream_mode", [False, True])
@pytest.mark.parametrize("failure_kind", ["error", "cancel"])
def test_reasoning_repair_cancel_or_failure_preserves_prior_valid_lease(
    monkeypatch, stream_mode, failure_kind
):
    with mx.stream(mx.cpu):
        model = _TinyHybridModel()
        real_bank = SessionBank(max_entries=16, max_bytes=64 * 1024 * 1024)
        state = _make_chat_endpoint_state(bank=real_bank)
        state.runtime.model = model
        state.runtime.make_cache = model.make_cache
        session_id = f"sess-preserve-{stream_mode}-{failure_kind}"

        # Seed a REAL 4-token live reference lease in real_bank before this turn!
        prior_tokens = state.runtime.tokenizer.encode("user:hi\nassistant:<think>\n")
        prior_prefix = tuple(prior_tokens[:4])
        prior_cache = model.make_cache()
        model(mx.array([list(prior_prefix)], dtype=mx.int32), cache=prior_cache)
        prior_entry = real_bank.put(
            runtime=state.runtime,
            token_ids=prior_prefix,
            cache=prior_cache,
            logits=mx.zeros((1, 8)),
            hidden=mx.zeros((1, 1, 4)),
            session_id=session_id,
            keep_live_ref=True,
        )
        assert prior_entry is not None
        assert (
            real_bank.restore_plan(
                list(prior_prefix) + [99],
                model_path=str(state.runtime.model_path),
                mtp_enabled=bool(state.runtime.mtp_enabled),
            )["reuse_tokens"]
            == 4
        )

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

        def fake_run_gen(st: Any, p_ids: list[int], **kw: Any) -> dict[str, Any]:
            call_n[0] += 1
            if call_n[0] == 1:
                assert kw.get("commit_final_state_to_bank") is False
                pass1_cache = model.make_cache()
                full_p1 = list(p_ids) + list(pass1_tokens)
                model(mx.array([full_p1], dtype=mx.int32), cache=pass1_cache)
                if callable(kw.get("token_callback")):
                    kw["token_callback"](list(pass1_tokens))
                fs = GenerationFinalState(
                    final_trunk_cache=pass1_cache,
                    final_logits=mx.zeros((1, 8)),
                    final_hidden=mx.zeros((1, 1, 4)),
                    final_committed_mtp_cache=None,
                    generated_token_ids=tuple(pass1_tokens),
                    safe_to_commit=True,
                    finish_reason="stop",
                    mtp_history_policy="cycle",
                )
                fs.captured_content_token_ids = tuple(full_p1)
                fs.captured_physical_offset = len(full_p1)
                return {
                    "text": "<think>partial",
                    "tokens": list(pass1_tokens),
                    "prompt_tokens": len(p_ids),
                    "completion_tokens": len(pass1_tokens),
                    "finish_reason": "stop",
                    "stats": {"prompt_tokens": len(p_ids), "completion_tokens": len(pass1_tokens)},
                    "_final_state": fs,
                }
            # Pass 2 consumes handover, mutates it with 1 replacement row, then fails/cancels!
            restored = kw["session_bank"].restore(st.runtime, p_ids, mode="reference")
            if restored is not None:
                model(mx.array([[77]], dtype=mx.int32), cache=restored.cache)
            if failure_kind == "cancel":
                raise srv._StreamCancelled("client_cancelled_pass2")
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
                    _ = resp.read()
            else:
                try:
                    _ = client.post(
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
                except Exception:
                    pass

        # Prior 4-token live lease MUST remain intact and restorable after BOTH error & cancel!
        assert prior_prefix in real_bank._entries
        assert real_bank._entries[prior_prefix].cache_ref is prior_cache
        assert prior_cache[0].offset == 4
        plan_after = real_bank.restore_plan(
            list(prior_prefix) + [99],
            model_path=str(state.runtime.model_path),
            mtp_enabled=bool(state.runtime.mtp_enabled),
        )
        assert plan_after["reuse_tokens"] == 4
        restored_prior = real_bank.restore(
            state.runtime,
            list(prior_prefix) + [99],
            mode="clone",
            cache_factory=model.make_cache,
            require_mtp_history=False,
        )
        assert restored_prior is not None and restored_prior.cache[0].offset == 4


def test_reasoning_repair_exact_retry_preserves_cold_first_token_parity_fastapi(monkeypatch):
    """P0 regression test: two-pass 600-token repair must NEVER corrupt exact retry logits."""
    from concurrent.futures import Future, ThreadPoolExecutor

    with mx.stream(mx.cpu):
        model = _TinyHybridModel()
        real_bank = SessionBank(
            max_entries=64,
            max_bytes=64 * 1024 * 1024,
            checkpoint_budget_bytes=16 * 1024 * 1024,
            execution_profile_digest="epd-p0-parity",
            kv_layout="token_major",
            compute_mode="lossless",
        )

        class _Deterministic600Tokenizer:
            eos_token_id = 99
            eos_token_ids = {99}

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                del add_special_tokens
                if "</think>" in text:
                    return [3, 4, 5]
                return [2] * 600

            def decode(self, tokens: list[int] | tuple[int, ...], **_kw: Any) -> str:
                parts = []
                for tok in tokens:
                    ti = int(tok)
                    if ti == 2:
                        parts.append("<think>reason")
                    elif ti == 3:
                        parts.append("</think>")
                    elif ti == 4:
                        parts.append("\n\n")
                    elif ti == 5:
                        parts.append("ANSWER_FIVE")
                return "".join(parts)

            def apply_chat_template(
                self, messages: list[dict[str, Any]], **kw: Any
            ) -> Any:
                del messages
                if kw.get("tokenize", True):
                    return [2] * 600
                return "<think>\n"

        state = _make_chat_endpoint_state(bank=real_bank)
        state.runtime.model = model
        state.runtime.make_cache = model.make_cache
        state.runtime.make_mtp_cache = model.make_mtp_cache
        state.runtime.mtp_enabled = True
        state.runtime.qwen4_fixed_m4_compiled_verify = True
        state.runtime.tokenizer = _Deterministic600Tokenizer()
        state.execution_profile_digest = "epd-p0-parity"
        state.metal_memory_caps = {"memory_limit_bytes": 64 * GIB}
        driver = srv._Qwen4BatchedExecutionDriver(state, model, model)

        monkeypatch.setattr(srv, "_reasoning_parser_for_state", lambda _s: "qwen4")
        monkeypatch.setattr(srv, "_default_stop_tokens", lambda _tok: {99})
        monkeypatch.setattr(
            srv,
            "_mlx_memory_stats_live",
            lambda: {"ok": True, "active_memory_bytes": 1_000, "cache_memory_bytes": 0},
        )
        monkeypatch.setattr(srv, "phys_footprint_bytes", lambda: 0)
        monkeypatch.setattr(srv, "_read_system_memory", lambda: None)

        pass_log: list[dict[str, Any]] = []
        next_sid = [1]

        class _SyncOneTokenV3Adapter:
            """Synchronous V3 adapter exercising real prefill_fn + free_slot_state_fn."""

            def __init__(self) -> None:
                # As in the product, one thread owns the engine's arrays. The server's pool may
                # bring each request on another thread, and MLX streams belong to their thread.
                self._owner = ThreadPoolExecutor(1)
                self.model_scheduler = None
                self.config = SimpleNamespace(
                    min_coalesce_prefix_tokens=256,
                    total_kv_budget_bytes=32 * GIB,
                )
                self.scheduler = SimpleNamespace(
                    config=self.config,
                    hooks=SimpleNamespace(qwen4_coordinator=None, qwen4_driver=driver),
                    remaining_budget_bytes=lambda: 32 * GIB,
                )

            def submit_request(self, spec: V3RequestSpec) -> Future:
                return self._owner.submit(self._answer, spec).result()

            def _answer(self, spec: V3RequestSpec) -> Future:
                with mx.stream(mx.cpu):
                    sid = next_sid[0]
                    next_sid[0] += 1
                    slot = SimpleNamespace(
                        slot_id=sid,
                        request_id=spec.request_id,
                        prompt_ids=tuple(spec.prompt_ids),
                        prompt_len=len(spec.prompt_ids),
                        prompt_tokens_done=0,
                        max_tokens=spec.max_tokens,
                        emitted_tokens=[],
                        tokens_generated=0,
                        stop_reason=StopReason.NONE,
                        phase=RequestPhase.PREFILLING,
                        prefix_matched_tokens=0,
                        prefix_restored_tokens=0,
                        decode_rounds_run=0,
                        prefill_chunks_run=1,
                        admission_waits=0,
                        reserved_tokens=len(spec.prompt_ids) + 4,
                        shared_prefix_tokens=0,
                        metadata=dict(spec.metadata),
                    )
                    st = Qwen4SlotExecutionState(sid, spec.request_id, len(spec.prompt_ids))
                    step = driver.prefill_fn(st, slot, len(spec.prompt_ids), None)
                    assert step.done_prefill and step.first_token_emitted
                    slot.stop_reason = StopReason.EOS
                    slot.phase = RequestPhase.FINISHED
                    driver.free_slot_state_fn(st)
                    pass_log.append(
                        {
                            "prompt_len": len(spec.prompt_ids),
                            "restored": int(slot.prefix_restored_tokens),
                            "emitted": list(slot.emitted_tokens),
                            "model_calls_so_far": list(model.calls),
                        }
                    )
                    fut: Future = Future()
                    fut.set_result(slot)
                    return fut

            def pump_step(self) -> bool:
                return False

            def cancel_request(self, _rid: str) -> None:
                pass

        state.v3_scheduler = _SyncOneTokenV3Adapter()
        state.v3_scheduler_dispatch_enabled = True
        repair_tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        req_payload = {
            "messages": [{"role": "user", "content": "repeat me"}],
            "tools": repair_tools,
            "enable_thinking": True,
            "temperature": 0.0,
            "max_tokens": 16,
            "stream": False,
        }
        with TestClient(srv.create_app(state)) as client:
            r1 = client.post(
                "/v1/chat/completions",
                headers={"x-mtplx-session-id": "sess-p0-600"},
                json=req_payload,
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["choices"][0]["message"]["content"] == "ANSWER_FIVE"
            assert d1["choices"][0]["message"].get("reasoning_content")

            # Repeat the EXACT same 600-token request!
            r2 = client.post(
                "/v1/chat/completions",
                headers={"x-mtplx-session-id": "sess-p0-600"},
                json=req_payload,
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["choices"][0]["message"]["content"] == "ANSWER_FIVE"
            assert d2["choices"][0]["message"].get("reasoning_content")

        # Pass 1 (cold): prompt 600 -> emits token 2.
        # Pass 2 (repair): prompt 604 -> emits token 5.
        # Pass 3 (exact retry): prompt 600 -> restores 600 and emits token 2 (NEVER 5!).
        assert pass_log[0]["prompt_len"] == 600 and pass_log[0]["emitted"] == [2]
        assert pass_log[1]["prompt_len"] == 604 and pass_log[1]["emitted"] == [5]
        assert pass_log[2]["prompt_len"] == 600
        assert pass_log[2]["restored"] == 600
        assert pass_log[2]["emitted"] == [2]

        # Direct unit guard: even when pass1_final_state is None (or lacks prompt_boundary_logits),
        # _canonicalize_repaired_final_state MUST NEVER substitute the longer repair prompt's logits!
        retry_fs = GenerationFinalState(
            final_trunk_cache=[_FakeKVCacheLayer(offset=605)],
            final_logits=mx.zeros((1, 8)),
            final_hidden=mx.zeros((1, 1, 4)),
            final_committed_mtp_cache=None,
            prompt_boundary_logits=mx.array([[0, 0, 0, 0, 0, 99.0, 0, 0]], dtype=mx.float32),
            generated_token_ids=(5,),
            safe_to_commit=True,
            finish_reason="stop",
            mtp_history_policy="cycle",
        )
        canon_no_p1 = srv._canonicalize_repaired_final_state(
            pass1_final_state=None,
            retry_final_state=retry_fs,
            attempt_prompt_ids=[2] * 600,
            repair_prompt_ids=[2] * 601 + [3, 4, 5],
            retry_tokens=[5],
            canonical_generated_ids=[2, 3, 4, 5, 5],
        )
        assert canon_no_p1.prompt_boundary_logits is None


@pytest.mark.parametrize("stream_mode", [False, True])
def test_reasoning_repair_propagates_507_memory_stop_and_keeps_ordinary_fallback(
    monkeypatch, stream_mode
):
    """P1 regression test: structured 507 memory stop in Pass 2 MUST NOT be swallowed."""
    from concurrent.futures import Future

    state = _make_chat_endpoint_state()
    monkeypatch.setattr(srv, "_reasoning_parser_for_state", lambda _s: "qwen4")
    monkeypatch.setattr(srv, "_default_stop_tokens", lambda _tok: {99})

    pass1_text = "<think>step1"
    pass1_tokens = state.runtime.tokenizer.encode(pass1_text)
    partial_tokens = state.runtime.tokenizer.encode("Partial")
    call_idx = [0]

    class _Repair507V3Adapter:
        def __init__(self) -> None:
            self.model_scheduler = None
            self.config = SimpleNamespace(min_coalesce_prefix_tokens=256)
            self.scheduler = SimpleNamespace(hooks=SimpleNamespace(qwen4_coordinator=None))

        def submit_request(self, spec: V3RequestSpec) -> Future:
            idx = call_idx[0]
            call_idx[0] += 1
            cb = spec.metadata.get("token_callback")
            if idx == 0:
                if callable(cb):
                    cb(list(pass1_tokens))
                slot = SimpleNamespace(
                    slot_id=1,
                    request_id=spec.request_id,
                    prompt_ids=spec.prompt_ids,
                    emitted_tokens=list(pass1_tokens),
                    tokens_generated=len(pass1_tokens),
                    stop_reason=StopReason.EOS,
                    phase=RequestPhase.FINISHED,
                    prefix_matched_tokens=0,
                    prefix_restored_tokens=0,
                    decode_rounds_run=1,
                    prefill_chunks_run=1,
                    admission_waits=0,
                    reserved_tokens=64,
                    metadata={},
                )
            else:
                if callable(cb):
                    cb(list(partial_tokens))
                slot = SimpleNamespace(
                    slot_id=2,
                    request_id=spec.request_id,
                    prompt_ids=spec.prompt_ids,
                    emitted_tokens=list(partial_tokens),
                    tokens_generated=len(partial_tokens),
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
                            "completion_tokens": len(partial_tokens),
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

    state.v3_scheduler = _Repair507V3Adapter()
    state.v3_scheduler_dispatch_enabled = True
    repair_tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    with TestClient(srv.create_app(state)) as client:
        if stream_mode:
            with client.stream(
                "POST",
                "/v1/chat/completions",
                headers={"x-mtplx-session-id": "sess-repair-507-st"},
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
            delivered = "".join(
                (ch.get("delta") or {}).get("content") or ""
                for p in payloads
                for ch in p.get("choices", [])
            )
            assert "Partial" in delivered
            err_frames = [p["error"] for p in payloads if "error" in p]
            assert len(err_frames) == 1
            assert err_frames[0]["code"] == "insufficient_memory"
            assert body.rstrip().endswith("data: [DONE]")
        else:
            resp = client.post(
                "/v1/chat/completions",
                headers={"x-mtplx-session-id": "sess-repair-507-ns"},
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": repair_tools,
                    "enable_thinking": True,
                    "max_tokens": 64,
                    "stream": False,
                },
            )
            assert resp.status_code == 507
            assert resp.json()["error"]["code"] == "insufficient_memory"
    assert call_idx[0] == 2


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
    from mtplx.cache_state import snapshot_untrimmable_cache

    with mx.stream(mx.cpu):
        model = _TinyHybridModel()
        state = SimpleNamespace(
            runtime=SimpleNamespace(
                model=model,
                model_path="qwen4",
                mtp_enabled=False,
                make_cache=model.make_cache,
            ),
            args=SimpleNamespace(preserve_thinking="on", generation_mode="ar"),
            sessions=EngineSessionManager(bank=SessionBank(max_entries=16)),
        )
        driver = srv._Qwen4BatchedExecutionDriver(state, model, model)

        # Case 1: Divergent RAM checkpoint using N6's REAL "near_prefix" mode!
        # 1,152-token hybrid entry with valid GDN checkpoint at 1,024; divergent
        # prompt shares 1,024 tokens -> V3 restores 1,024 (NEVER 0!).
        real_bank = SessionBank(
            max_entries=16,
            max_bytes=64 * 1024 * 1024,
            checkpoint_budget_bytes=16 * 1024 * 1024,
        )
        base_1024 = [1 + (i % 7) for i in range(1024)]
        stored_1152 = base_1024 + [3] * 128
        divergent_1280 = base_1024 + [6] * 256
        c1152 = model.make_cache()
        model(mx.array([base_1024], dtype=mx.int32), cache=c1152)
        snap_1024 = snapshot_untrimmable_cache(c1152)
        model(mx.array([[3] * 128], dtype=mx.int32), cache=c1152)
        real_bank.put(
            runtime=state.runtime,
            token_ids=stored_1152,
            cache=c1152,
            logits=mx.zeros((1, 8)),
            hidden=mx.zeros((1, 1, 4)),
            session_id="sess-near",
            keep_live_ref=True,
            gdn_boundaries=[(1024, snap_1024, mx.zeros((1, 1, 4)))],
        )
        plan_div = real_bank.restore_plan(
            divergent_1280,
            model_path="qwen4",
            mtp_enabled=False,
            near_prefix=True,
            require_mtp_history=False,
        )
        assert plan_div["mode"] == "near_prefix" and plan_div["reuse_tokens"] == 1024
        slot_div = SimpleNamespace(
            slot_id=1,
            prompt_ids=tuple(divergent_1280),
            prompt_len=len(divergent_1280),
            metadata={},
            shared_prefix_tokens=0,
        )
        st_div = Qwen4SlotExecutionState(1, "r-div", len(divergent_1280))
        rest_div, inst_div = driver._restore_v3_best_prefix(
            slot=slot_div,
            slot_state=st_div,
            runtime=state.runtime,
            keys=divergent_1280,
            bank=real_bank,
            slot_has_mtp=False,
            identity={"session_id": "sess-near", "mtp_history_policy": "cycle"},
        )
        assert rest_div is not None
        assert inst_div == 1024
        assert rest_div.cache[0].offset == 1024

        # Case 2: Stamped SSD plan_restore + restore_cold_exact beats shorter RAM (256 vs 1024)
        # BEFORE touching RAM, AND malformed/multi-layer-mismatched full SSD records are REJECTED!
        prompt_1280 = list(range(1, 1281))

        class _StampedDualTierBank:
            prefix_block_size = 256
            last_miss_reason = None
            execution_profile_digest = "epd-stamped"

            def __init__(self, *, ssd_mode: str) -> None:
                self.ssd_mode = ssd_mode
                self.calls: list[str] = []

            def plan_restore(self, token_ids: Any, **kw: Any) -> dict[str, Any]:
                self.calls.append("plan_restore")
                return {
                    "source": "ssd",
                    "restore_mode": "full",
                    "reuse_tokens": 1024,
                    "ram_reuse_tokens": 256,
                    "ram_mode": "exact",
                    "ram_source": SimpleNamespace(token_ids=tuple(prompt_1280[:256]), prefix_len=256),
                    "ram_keys": {tuple(prompt_1280[:256])},
                    "ssd_full": {"restore_point": 1024, "restore_mode": "full"},
                    "should_prefer_ssd_full": True,
                }

            def restore_cold_exact(self, runtime: Any, token_ids: Any, **kw: Any) -> Any:
                self.calls.append("restore_cold_exact")
                if self.ssd_mode == "valid_full":
                    return SessionBankRestore(
                        SimpleNamespace(
                            token_ids=tuple(prompt_1280[:1024]),
                            prefix_len=1024,
                            gdn_boundaries=(),
                        ),
                        [_FakeKVCacheLayer(offset=1024), _FakeKVCacheLayer(offset=1024)],
                        None,
                        None,
                        4096,
                        cache_source="ssd",
                        restore_mode="cold_full",
                        ssd_cache_hit=True,
                        ssd_cached_tokens=1024,
                    )
                if self.ssd_mode == "short_full":
                    # Malformed full record: advertises prefix_len=1024 & ssd_cached_tokens=1024,
                    # but only installed 512 rows!
                    return SessionBankRestore(
                        SimpleNamespace(
                            token_ids=tuple(prompt_1280[:1024]),
                            prefix_len=1024,
                            gdn_boundaries=(),
                        ),
                        [_FakeKVCacheLayer(offset=512), _FakeKVCacheLayer(offset=512)],
                        None,
                        None,
                        4096,
                        cache_source="ssd",
                        restore_mode="cold_full",
                        ssd_cache_hit=True,
                        ssd_cached_tokens=1024,
                    )
                # Multi-layer mismatch: layer 0 has 1024 while layer 1 has 512!
                return SessionBankRestore(
                    SimpleNamespace(
                        token_ids=tuple(prompt_1280[:1024]),
                        prefix_len=1024,
                        gdn_boundaries=(),
                    ),
                    [_FakeKVCacheLayer(offset=1024), _FakeKVCacheLayer(offset=512)],
                    None,
                    None,
                    4096,
                    cache_source="ssd",
                    restore_mode="cold_full",
                    ssd_cache_hit=True,
                    ssd_cached_tokens=1024,
                )

            def restore(self, runtime: Any, token_ids: Any, **_kw: Any) -> Any:
                self.calls.append("ram_restore")
                return SessionBankRestore(
                    SimpleNamespace(
                        token_ids=tuple(prompt_1280[:256]),
                        prefix_len=256,
                        gdn_boundaries=(),
                    ),
                    [_FakeKVCacheLayer(offset=256), _FakeKVCacheLayer(offset=256)],
                    None,
                    None,
                    1024,
                    cache_source="ram",
                    restore_mode="clone",
                )

        slot_s = SimpleNamespace(
            slot_id=2,
            prompt_ids=tuple(prompt_1280),
            prompt_len=len(prompt_1280),
            metadata={},
            shared_prefix_tokens=0,
        )
        st_s = Qwen4SlotExecutionState(2, "r-ssd", len(prompt_1280))

        # 2a. Valid stamped full SSD (1,024) wins BEFORE ram_restore runs!
        bank_ok = _StampedDualTierBank(ssd_mode="valid_full")
        r_ok, inst_ok = driver._restore_v3_best_prefix(
            slot=slot_s,
            slot_state=st_s,
            runtime=state.runtime,
            keys=prompt_1280,
            bank=bank_ok,
            slot_has_mtp=False,
            identity={"session_id": "s1", "mtp_history_policy": "cycle", "policy_fingerprint": "raw-pol"},
        )
        assert r_ok is not None and inst_ok == 1024 and r_ok.cache_source == "ssd"
        assert bank_ok.calls == ["plan_restore", "restore_cold_exact"]

        # 2b. Full SSD advertising 1,024 with 512 installed -> REJECTED, falls back to RAM 256!
        bank_short = _StampedDualTierBank(ssd_mode="short_full")
        r_short, inst_short = driver._restore_v3_best_prefix(
            slot=slot_s,
            slot_state=st_s,
            runtime=state.runtime,
            keys=prompt_1280,
            bank=bank_short,
            slot_has_mtp=False,
            identity={"session_id": "s1", "mtp_history_policy": "cycle", "policy_fingerprint": "raw-pol"},
        )
        assert r_short is not None and inst_short == 256 and r_short.cache_source == "ram"
        assert bank_short.calls == ["plan_restore", "restore_cold_exact", "ram_restore"]

        # 2c. Multi-layer offset disagreement (layer 0 = 1024, layer 1 = 512) -> REJECTED!
        bank_mismatch = _StampedDualTierBank(ssd_mode="layer_mismatch")
        r_mm, inst_mm = driver._restore_v3_best_prefix(
            slot=slot_s,
            slot_state=st_s,
            runtime=state.runtime,
            keys=prompt_1280,
            bank=bank_mismatch,
            slot_has_mtp=False,
            identity={"session_id": "s1", "mtp_history_policy": "cycle", "policy_fingerprint": "raw-pol"},
        )
        assert r_mm is not None and inst_mm == 256 and r_mm.cache_source == "ram"
        assert bank_mismatch.calls == ["plan_restore", "restore_cold_exact", "ram_restore"]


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
            self.stats = SimpleNamespace(decode_rounds=0)

        def has_pending_work(self) -> bool:
            events.append(("has_pending_work", None))
            return has_pending[0]

        def has_waiting_read(self) -> bool:
            return False

        def record_external_decode(self, dt: float) -> None:
            events.append(("record_external_decode", dt))
            credited.append(dt)

    sched = _FakeScheduler()

    class _FakeAdapter:
        def __init__(self) -> None:
            self.scheduler = sched

        def owner_work_pending(self) -> bool:
            events.append(("owner_work_pending", None))
            return owner_work[0]

        def pump_step(self, **_kw: Any) -> bool:
            events.append(("pump_step", None))
            sched.stats.decode_rounds += 1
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
    assert names.index("yield_to_higher_priority") < names.index("record_external_decode")
    assert names.index("record_external_decode") < names.index("pump_step")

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


@pytest.mark.parametrize("group_writes", [True, False])
def test_a_solo_prompt_read_beside_a_group_shows_the_speed_of_the_reading(monkeypatch, group_writes):
    """The group has its turns inside the first agent's read, between layers and between chunks."""
    from mtplx.batching.layer_slices import LayerCosts, current_slices

    clock = [10.0]
    monkeypatch.setattr(srv.time, "perf_counter", lambda: clock[0])

    def turn(_state: Any, **_kw: Any) -> int:
        clock[0] += 0.250 if group_writes else 0.0
        return int(group_writes)

    monkeypatch.setattr(srv, "_maybe_yield_serial_to_v3_step", turn)
    monkeypatch.setattr(srv, "_v3_adapter_is_stepwise", lambda _s, _a: True)
    monkeypatch.setattr(srv, "_prefill_admission_shed", lambda *_a, **_kw: None)
    monkeypatch.setattr(srv, "_answer_room", lambda *_a, **_kw: None)
    monkeypatch.setattr(srv, "make_prefill_width_steps", lambda *_a, **_kw: None)
    monkeypatch.setattr(srv, "make_prefill_system_guard", lambda *_a, **_kw: SimpleNamespace(
        __call__=lambda: False, note_prefill_progress=lambda _p: None, tokens_done=4096, tripped=None, shed=None,
        trajectory=lambda: None,
    ))

    def read(_rt: Any, prompt_ids: Any, *, prefill_callback: Any, token_callback: Any, **_kw: Any) -> Any:
        began = clock[0]
        for done in (2048, 4096):
            started = clock[0]
            clock[0] += 0.25
            current_slices().give_turn()
            clock[0] += 0.25
            took = clock[0] - started
            prefill_callback({
                "phase": "chunk", "tokens_done": done, "tokens_total": 4096, "chunk_size": 2048,
                "chunk_elapsed_s": took, "chunk_prefill_tok_s": 2048 / took, "live_prefill_tok_s": 2048 / took,
            })
        # The block drafter's lane times the whole read, and sampling after it.
        whole = clock[0] - began + 0.010
        prefill_callback({"phase": "completed", "tokens_done": 4096, "tokens_total": 4096})
        token_callback([65])
        clock[0] += 0.1
        token_callback([66])
        stats = {"prompt_eval_time_s": whole, "cache_restore_time_s": 0.0, "generated_tokens": 2, "decode_elapsed_s": 0.1}
        return SimpleNamespace(text="AB", tokens=[65, 66], finish_reason="stop", final_state=None,
                               stats=SimpleNamespace(to_dict=lambda: stats))

    monkeypatch.setattr(srv, "generate_ar", read)
    state = _make_chat_endpoint_state()
    state.context_window = 8192
    state.v3_scheduler = SimpleNamespace(
        scheduler=SimpleNamespace(
            read_budget_s=lambda _unread: 0.05, read_costs=LayerCosts(1e-6), qwen4_capacity=None,
            record_external_prefill=lambda *_a, **_kw: None,
        )
    )
    frames: list[dict[str, Any]] = []
    row = srv._drive_generation_steps(
        state,
        srv._run_generation_steps(
            state, [1] * 4096, max_tokens=8, temperature=0.0, top_p=1.0, top_k=0, seed=1, generation_mode="ar",
            stream_mode=False, prefill_callback=lambda payload: frames.append(dict(payload)),
        ),
    )["stats"]

    chunks = [frame for frame in frames if frame["phase"] == "chunk"]
    assert [frame["chunk_elapsed_s"] for frame in chunks] == [pytest.approx(0.5)] * 2
    assert [frame["live_prefill_tok_s"] for frame in chunks] == [pytest.approx(4096.0)] * 2
    # Four turns of 0.25 s are not in it. Without a group the lane's own figure stands.
    read_s = 1.0 if group_writes else 1.010
    assert row["prompt_eval_time_s"] == pytest.approx(read_s)
    assert state.last_metrics[-1]["prefill_tok_s"] == pytest.approx(4096 / read_s)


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
                save_first: Any = None,
                patient: bool = False,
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

            def hold_donors(self, keys: set[tuple[int, ...]]) -> Any:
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

        # Verify 3 real queued unadmitted slots X, Y, Z ALL with slot_id == 0 keep ALL 3
        # donors protected identically in _collect_outstanding_donor_keys & growth_fits!
        real_bank_3 = SessionBank(max_entries=16, max_bytes=64 * 1024 * 1024)
        rt_3 = SimpleNamespace(
            model=model,
            model_path="qwen4",
            mtp_enabled=False,
            make_cache=model.make_cache,
        )
        state_3 = SimpleNamespace(
            runtime=rt_3,
            args=SimpleNamespace(preserve_thinking="on"),
            allow_swap=False,
            metal_memory_caps={"memory_limit_bytes": 100_000},
            sessions=EngineSessionManager(bank=real_bank_3),
        )
        donors_xyz = {
            "x": tuple([1] * 256),
            "y": tuple([2] * 256),
            "z": tuple([3] * 256),
        }
        for tag, d_toks in donors_xyz.items():
            dc = model.make_cache()
            model(mx.array([list(d_toks)], dtype=mx.int32), cache=dc)
            real_bank_3.put(
                runtime=rt_3,
                token_ids=d_toks,
                cache=dc,
                logits=mx.zeros((1, 8)),
                hidden=mx.zeros((1, 1, 4)),
                session_id=f"sess-{tag}",
                hidden_variant="post_norm",
                mtp_history_policy="cycle",
                keep_live_ref=True,
            )
        # All 3 unadmitted queued slots have slot_id == 0 (N4's real unassigned value)!
        slot_x, slot_y, slot_z = [
            SimpleNamespace(
                slot_id=0,
                request_id=f"req-{tag}",
                prompt_ids=donors_xyz[tag] + (7,),
                prompt_len=257,
                prompt_tokens_done=0,
                phase=RequestPhase.QUEUED,
                metadata={
                    "session_id": f"sess-{tag}",
                    "generation_kwargs": {
                        "session_id": f"sess-{tag}",
                        "session_bank": real_bank_3,
                    },
                },
            )
            for tag in ("x", "y", "z")
        ]
        sched_3 = SimpleNamespace(
            _waiting=[slot_x, slot_y, slot_z],
            _prefix_waiting=[],
            _prefill=[],
            _decode_ready=[],
            _active={},
            other_waiting_only_session_ids=lambda exclude_sid: frozenset(
                {"sess-x", "sess-y", "sess-z"} - ({exclude_sid} if exclude_sid else set())
            ),
        )
        state_3.v3_scheduler = SimpleNamespace(scheduler=sched_3)
        driver_3 = srv._Qwen4BatchedExecutionDriver(state_3, model, model)
        collected_3 = driver_3._collect_outstanding_donor_keys(real_bank_3, slot_x)
        assert set(donors_xyz.values()).issubset(collected_3)
        # Even under pressure shrink, Y and Z donors stay protected in real_bank_3!
        shrunk_evicted, _ = real_bank_3.shrink_for_admission(
            real_bank_3.total_nbytes,
            protect_tokens=list(slot_x.prompt_ids),
            protect_keys=collected_3,
            protect_session_ids={"sess-x"},
            reason="test_queued_donors",
        )
        assert shrunk_evicted == 0
        for tag, d_toks in donors_xyz.items():
            assert (
                real_bank_3.restore_plan(
                    list(d_toks) + [7], model_path="qwen4", mtp_enabled=False
                )["reuse_tokens"]
                == 256
            )


def test_reverse_prefill_feedback_and_suspended_solo_session_id(monkeypatch):
    """P1 regression test: solo prefill chunks feed record_external_prefill once & carry solo session ID."""
    from mtplx.engine import runtime as engine_runtime

    prefill_samples: list[dict[str, Any]] = []
    decode_samples: list[float] = []
    seen_inside_yield: dict[str, Any] = {}

    state = _make_chat_endpoint_state()
    hooks = srv._ServerV3SchedulerHooks(state)

    class _FeedbackScheduler:
        def __init__(self) -> None:
            self.hooks = hooks
            self.stats = SimpleNamespace(decode_rounds=0)
            self._decode_ready: list[Any] = []
            self._prefill: list[Any] = []
            self._waiting = [
                SimpleNamespace(
                    slot_id=0,
                    request_id="req-overlap",
                    is_terminal=False,
                    cancel_event=threading.Event(),
                    metadata={"session_id": "solo-owner"},
                ),
                SimpleNamespace(
                    slot_id=0,
                    request_id="req-other",
                    is_terminal=False,
                    cancel_event=threading.Event(),
                    metadata={"session_id": "other-waiter"},
                ),
            ]
            self._prefix_waiting: dict[str, Any] = {}

        def has_pending_work(self) -> bool:
            return True

        def record_external_prefill(
            self,
            elapsed_s: float,
            *,
            tokens: int = 0,
            compute_elapsed_s: float | None = None,
            non_compute_elapsed_s: float = 0.0,
            is_compile_or_io_outlier: bool = False,
        ) -> None:
            prefill_samples.append(
                {
                    "elapsed_s": elapsed_s,
                    "tokens": tokens,
                    "compute_elapsed_s": compute_elapsed_s,
                    "non_compute_elapsed_s": non_compute_elapsed_s,
                    "is_compile_or_io_outlier": is_compile_or_io_outlier,
                }
            )

        def record_external_decode(self, dt: float) -> float:
            decode_samples.append(dt)
            return 0.0

        read_costs = LayerCosts(1e-6)

        def read_budget_s(self, unread: int = 0) -> float:
            return 0.0

        def has_waiting_read(self) -> bool:
            return False

    sched = _FeedbackScheduler()

    class _FeedbackAdapter:
        def __init__(self) -> None:
            self.scheduler = sched

        def owner_work_pending(self) -> bool:
            return True

        def record_external_prefill(
            self,
            elapsed_s: float,
            *,
            tokens: int = 0,
            compute_elapsed_s: float | None = None,
            non_compute_elapsed_s: float = 0.0,
            is_compile_or_io_outlier: bool = False,
        ) -> None:
            sched.record_external_prefill(
                elapsed_s,
                tokens=tokens,
                compute_elapsed_s=compute_elapsed_s,
                non_compute_elapsed_s=non_compute_elapsed_s,
                is_compile_or_io_outlier=is_compile_or_io_outlier,
            )

        def pump_step(self, **_kw: Any) -> bool:
            seen_inside_yield["suspended_solo"] = hooks.suspended_solo
            seen_inside_yield["solo_sid"] = hooks.suspended_solo_session_id
            seen_inside_yield["solo_sids"] = set(hooks.suspended_solo_session_ids)
            return True

    state.v3_scheduler = _FeedbackAdapter()
    monkeypatch.setattr(
        engine_runtime, "_ENGINE", SimpleNamespace(in_flight=lambda: False)
    )
    monkeypatch.setattr(srv, "_v3_adapter_is_stepwise", lambda _s, _a: True)
    monkeypatch.setattr(srv, "_prefill_admission_shed", lambda *_a, **_kw: None)
    monkeypatch.setattr(srv, "_answer_room", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        srv,
        "make_prefill_system_guard",
        lambda *_a, **_kw: SimpleNamespace(
            __call__=lambda: False,
            note_prefill_progress=lambda _p: None,
            tokens_done=256,
            tripped=None,
            shed=None,
            trajectory=lambda: None,
        ),
    )
    monkeypatch.setattr(srv, "make_prefill_width_steps", lambda *_a, **_kw: None)

    def fake_generate_ar(_rt: Any, _prompt_ids: Any, **kw: Any) -> GenerationOutput:
        kw["prefill_callback"]({"phase": "started", "tokens_done": 0, "tokens_total": 256})
        kw["prefill_callback"](
            {
                "phase": "chunk",
                "chunk_size": 128,
                "chunk_elapsed_s": 0.200,
                "compute_elapsed_s": 0.190,
                "non_compute_elapsed_s": 0.010,
                "tokens_done": 128,
                "tokens_total": 256,
            }
        )
        kw["prefill_callback"](
            {
                "phase": "chunk",
                "chunk_size": 128,
                "chunk_elapsed_s": 0.200,
                "tokens_done": 256,
                "tokens_total": 256,
            }
        )
        kw["prefill_callback"]({"phase": "completed", "tokens_done": 256, "tokens_total": 256})
        return SimpleNamespace(
            text="ok",
            tokens=[65],
            finish_reason="stop",
            final_state=None,
            stats=SimpleNamespace(
                to_dict=lambda: {
                    "prompt_eval_time_s": 0.4,
                    "cache_restore_time_s": 0.0,
                    "generated_tokens": 1,
                    "elapsed_s": 0.5,
                    "tok_s": 50.0,
                }
            ),
        )

    monkeypatch.setattr(srv, "generate_ar", fake_generate_ar)
    srv._drive_generation_steps(
        state,
        srv._run_generation_steps(
            state,
            [1] * 256,
            max_tokens=8,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            seed=1,
            session_id="solo-owner",
            generation_mode="ar",
            stream_mode=False,
        ),
    )

    # Exactly 2 settled prefill chunks forwarded (never on started/completed, zero decode credit!).
    assert len(prefill_samples) == 2
    assert prefill_samples[0]["tokens"] == 128
    assert abs(prefill_samples[0]["elapsed_s"] - 0.200) < 1e-6
    assert abs((prefill_samples[0]["compute_elapsed_s"] or 0.0) - 0.190) < 1e-6
    assert abs(prefill_samples[0]["non_compute_elapsed_s"] - 0.010) < 1e-6
    assert prefill_samples[1]["tokens"] == 128
    assert abs(prefill_samples[1]["elapsed_s"] - 0.200) < 1e-6
    assert decode_samples == []
    # Suspended solo session ID was carried inside the yield AND cleared cleanly in finally!
    assert seen_inside_yield == {
        "suspended_solo": True,
        "solo_sid": "solo-owner",
        "solo_sids": {"solo-owner"},
    }
    assert hooks.suspended_solo is False
    assert hooks.suspended_solo_session_id is None
    assert hooks.suspended_solo_session_ids == frozenset()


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


# ---------------------------------------------------------------------------
# R2 Regressions: V3 winning SSD partial/full restore, repair zero-clone &
# checkpoint identity check, restore opt-out env controls, batch-hook credit
# ---------------------------------------------------------------------------


def test_v3_winning_partial_ssd_checkpoint_beats_shared_ram_prefix_and_fallback(monkeypatch, tmp_path):
    """P1 #1: 65,536 SSD partial checkpoint beats 4,096 shared RAM prefix even when
    RAM covers system_prefix_tokens=4096; corrupted partial falls back to RAM with
    0 hits; winning full SSD carries entry_id and avoids double-decode on rejection."""
    import sqlite3
    from unittest.mock import patch

    from mtplx.cache_bank.codec import encode_payload
    from mtplx.cache_bank.cold_tier import SessionBankColdTier
    from mtplx.cache_state import snapshot_cache, snapshot_untrimmable_cache

    with mx.stream(mx.cpu):
        class _StopAtForward(Exception):
            pass

        class _ProbeModel(_TinyHybridModel):
            def __init__(self) -> None:
                super().__init__()
                self.mtp = None
                self.seen: list[tuple[int, int, int, Any]] = []

            def make_cache(self) -> list[Any]:
                return [QSACache(4), QSACache(4), ArraysCache(size=2)]

            def read_steps(self, x, cache, *, input_embeddings=None, emit_logits=True):
                return read_in_one_go(self, x, cache, input_embeddings)

            def __call__(self, x: Any, cache: Any, **_kw: Any) -> Any:
                self.seen.append(
                    (
                        int(x[0, 0].item()),
                        int(cache[0].offset),
                        int(cache[1].offset),
                        int(cache[2][0].item()) if cache[2][0] is not None else None,
                    )
                )
                raise _StopAtForward()

        def _cache_at(model: Any, r1: int, r2: int) -> list[Any]:
            c = model.make_cache()
            for i, rows in enumerate((r1, r2)):
                k = mx.full((1, 1, rows, 4), 1.0, dtype=mx.float16)
                c[i].kv.update_and_fetch(k, k)
            c[2][0] = mx.array([[r1]])
            c[2][1] = mx.full((1, 1, 2, 2), float(r1))
            return c

        # Part A: Real SessionBank + in-memory SessionBankColdTier when N6 plan_restore is present.
        if callable(getattr(SessionBank, "plan_restore", None)):
            prompt = list(range(1, 65793))
            for draft in (False, True):
                for fail_partial in (False, True):
                    if fail_partial and draft:
                        continue
                    cold = _open_cold_store(tmp_path / f"partial-{draft}-{fail_partial}")
                    m = _ProbeModel()
                    if draft:
                        m.mtp = SimpleNamespace(fuse_and_run_history=m.history)
                    rt = SimpleNamespace(
                        model=m,
                        model_path="qwen4",
                        mtp_enabled=draft,
                        make_cache=m.make_cache,
                        backend_id="qwen4",
                        qwen4_fixed_m4_compiled_verify=False,
                    )
                    bank = SessionBank(
                        max_entries=32,
                        max_bytes=64 * 2**20,
                        checkpoint_budget_bytes=8 * 2**20,
                        execution_profile_digest="stamped-v32",
                        kv_layout="token_major",
                        compute_mode="lossless",
                    )
                    sched = V3ContinuousScheduler(
                        config=V3SchedulerConfig(max_lanes=4, total_kv_budget_bytes=GIB),
                        hooks=None,
                    )
                    state = SimpleNamespace(
                        runtime=rt,
                        args=SimpleNamespace(
                            generation_mode="mtp" if draft else "ar",
                            speculation="mtp" if draft else "off",
                            preserve_thinking="on",
                            depth=3,
                        ),
                        sessions=EngineSessionManager(bank=bank),
                        session_bank=bank,
                        v3_scheduler=SimpleNamespace(scheduler=sched),
                        lock=threading.Lock(),
                        template_hash="tmpl",
                        draft_head_identity=None,
                    )
                    driver = srv._Qwen4BatchedExecutionDriver(state, m, m)
                    hint = srv._v3_shared_prefix_tokens_for_request(
                        SimpleNamespace(config=sched.config),
                        prompt,
                        {"system_prefix_tokens": 4096},
                    )
                    assert hint == 4096
                    slot = sched.submit(
                        V3RequestSpec(
                            request_id="req-ssd-partial",
                            prompt_ids=tuple(prompt),
                            max_tokens=4,
                            verify_width=3 if draft else 1,
                            shared_prefix_tokens=hint,
                            metadata={
                                "session_id": "s",
                                "generation_kwargs": {
                                    "session_bank": bank,
                                    "commit_prompt_prefix_to_bank": False,
                                    "commit_final_state_to_bank": False,
                                    "capture_final_state": True,
                                    "session_template_hash": "tmpl",
                                    "session_policy_fingerprint": "thinking=1;effort=high",
                                    "generation_mode": "mtp" if draft else "ar",
                                },
                            },
                        )
                    )
                    slot.slot_id = 1
                    st = Qwen4SlotExecutionState(1, "req-ssd-partial", len(prompt))
                    identity = driver._session_bank_identity(slot)
                    kw = {k: w for k, w in identity.items() if k != "session_id"}
                    data_ids = prompt[:65536] + [3] * 128
                    c = _cache_at(m, 65664, 65664)
                    ckpt = [
                        (
                            65536,
                            snapshot_untrimmable_cache(_cache_at(m, 65536, 65536)),
                            mx.zeros((1, 1, 4)),
                        )
                    ]
                    logits = mx.ones((1, 8))
                    hidden = mx.ones((1, 1, 4))
                    big = bank.put(
                        runtime=rt,
                        token_ids=data_ids,
                        cache=c,
                        logits=logits,
                        hidden=hidden,
                        session_id="b",
                        gdn_boundaries=ckpt,
                        keep_live_ref=False,
                        **kw,
                    )
                    assert big is not None
                    enc = encode_payload(
                        cache_snapshot=snapshot_cache(c),
                        logits=logits,
                        hidden=hidden,
                        mtp_history_snapshot=None,
                        gdn_boundaries=ckpt,
                        has_recurrent=True,
                        block_size=128,
                    )
                    md = cold._metadata_for_entry(
                        big, capabilities=["exact", "gdn_boundaries"], payload_nbytes=enc.nbytes
                    )
                    md["entry_dir"] = "entries/" + md["entry_id"]
                    _save_payload(cold, md, enc.spec)
                    blobs = {md["entry_id"]: enc.tensors}
                    bank.clear()
                    small = _cache_at(m, 4096, 4096)
                    sm = bank.put(
                        runtime=rt,
                        token_ids=prompt[:4096],
                        cache=small,
                        logits=logits,
                        hidden=hidden,
                        session_id="s",
                        keep_live_ref=True,
                        **kw,
                    )
                    assert sm is not None and sm.cache_ref is small
                    bank.cold_tier = cold
                    reads: list[tuple[int, Any]] = []
                    realdecode = cold._decode_restore_row

                    def _decode(meta, tokens, payload, read_tensor, _rd=realdecode, _bl=blobs, _reads=reads, **args):
                        _reads.append((len(tokens), args.get("prefix_restore_tokens")))
                        return _rd(meta, tokens, payload, _bl[meta["entry_id"]].__getitem__, **args)

                    cold._decode_restore_row = _decode
                    if fail_partial:
                        real_restore_near = bank.restore_entry_prefix_cache

                        def _corrupt_near(*a, **k):
                            res = real_restore_near(*a, **k)
                            if res is not None:
                                res[0][1].kv.offset = 512  # multi-layer offset mismatch!
                            return res

                        bank.restore_entry_prefix_cache = _corrupt_near
                    try:
                        driver.prefill_fn(st, slot, 128, None)
                    except _StopAtForward:
                        pass
                    if not fail_partial:
                        assert reads == [(65664, 65536)]
                        assert slot.prefix_restored_tokens == 65536
                        assert m.seen == [(65537, 65536, 65536, 65536)]
                        assert bank.ssd_hits == 1
                        assert cold.stats()["restore_hits"] == 1
                        assert _saved_hits(cold, md["entry_id"]) == 1
                    else:
                        # Failed SSD partial falls back cleanly to untouched 4,096 RAM lease with 0 SSD hits!
                        assert reads == [(65664, 65536)]
                        assert slot.prefix_restored_tokens == 4096
                        assert m.seen == [(4097, 4096, 4096, 4096)]
                        assert bank.ssd_hits == 0
                        assert cold.stats()["restore_hits"] == 0
                        assert _saved_hits(cold, md["entry_id"]) == 0
                        assert sm.cache_ref is small
                    cold.close()

            # Part B: Malformed full SSD row decoded ONLY ONCE on fallback to RAM 256 (0 hits)!
            prompt_1152 = list(range(1, 1153))
            cold_m = _open_cold_store(tmp_path / "malformed")
            mm = _ProbeModel()
            rt_m = SimpleNamespace(
                model=mm,
                model_path="qwen4",
                mtp_enabled=False,
                make_cache=mm.make_cache,
                backend_id="qwen4",
                qwen4_fixed_m4_compiled_verify=False,
            )
            bank_m = SessionBank(
                max_entries=32,
                max_bytes=64 * 2**20,
                execution_profile_digest="stamped-v32",
                kv_layout="token_major",
                compute_mode="lossless",
            )
            sched_m = V3ContinuousScheduler(
                config=V3SchedulerConfig(max_lanes=4, total_kv_budget_bytes=GIB),
                hooks=None,
            )
            state_m = SimpleNamespace(
                runtime=rt_m,
                args=SimpleNamespace(generation_mode="ar", speculation="off", preserve_thinking="on", depth=3),
                sessions=EngineSessionManager(bank=bank_m),
                session_bank=bank_m,
                v3_scheduler=SimpleNamespace(scheduler=sched_m),
                lock=threading.Lock(),
                template_hash="tmpl",
                draft_head_identity=None,
            )
            drv_m = srv._Qwen4BatchedExecutionDriver(state_m, mm, mm)
            slot_m = sched_m.submit(
                V3RequestSpec(
                    request_id="req-malformed-full",
                    prompt_ids=tuple(prompt_1152),
                    max_tokens=4,
                    verify_width=1,
                    shared_prefix_tokens=256,
                    metadata={
                        "session_id": "s",
                        "generation_kwargs": {
                            "session_bank": bank_m,
                            "commit_prompt_prefix_to_bank": False,
                            "commit_final_state_to_bank": False,
                            "capture_final_state": True,
                            "session_template_hash": "tmpl",
                            "session_policy_fingerprint": "thinking=1;effort=high",
                            "generation_mode": "ar",
                        },
                    },
                )
            )
            slot_m.slot_id = 1
            st_m = Qwen4SlotExecutionState(1, "req-malformed-full", len(prompt_1152))
            id_m = drv_m._session_bank_identity(slot_m)
            kw_m = {k: w for k, w in id_m.items() if k != "session_id"}
            bad_cache = _cache_at(mm, 1024, 512)  # layer 1 short -> malformed full 1024 claim!
            valid_1024 = _cache_at(mm, 1024, 1024)
            logits_m = mx.ones((1, 8))
            hidden_m = mx.ones((1, 1, 4))
            e_1024 = bank_m.put(
                runtime=rt_m,
                token_ids=prompt_1152[:1024],
                cache=valid_1024,
                logits=logits_m,
                hidden=hidden_m,
                session_id="b",
                keep_live_ref=False,
                **kw_m,
            )
            assert e_1024 is not None
            enc_m = encode_payload(
                cache_snapshot=snapshot_cache(bad_cache),
                logits=logits_m,
                hidden=hidden_m,
                mtp_history_snapshot=None,
                gdn_boundaries=[],
                has_recurrent=True,
                block_size=128,
            )
            md_m = cold_m._metadata_for_entry(
                e_1024, capabilities=["exact"], payload_nbytes=enc_m.nbytes
            )
            md_m["entry_dir"] = "entries/" + md_m["entry_id"]
            _save_payload(cold_m, md_m, enc_m.spec)
            blobs_m = {md_m["entry_id"]: enc_m.tensors}
            bank_m.clear()
            small_m = _cache_at(mm, 256, 256)
            bank_m.put(
                runtime=rt_m,
                token_ids=prompt_1152[:256],
                cache=small_m,
                logits=logits_m,
                hidden=hidden_m,
                session_id="s",
                keep_live_ref=True,
                **kw_m,
            )
            bank_m.cold_tier = cold_m
            decode_count = [0]
            seen_entry_ids: list[str | None] = []
            real_rce = bank_m.restore_cold_exact

            def _spy_rce(*a, **k):
                seen_entry_ids.append(k.get("entry_id"))
                return real_rce(*a, **k)

            bank_m.restore_cold_exact = _spy_rce
            real_dec_m = cold_m._decode_restore_row

            def _dec_m(meta, tokens, payload, read_tensor, **args):
                decode_count[0] += 1
                return real_dec_m(meta, tokens, payload, blobs_m[meta["entry_id"]].__getitem__, **args)

            cold_m._decode_restore_row = _dec_m
            try:
                drv_m.prefill_fn(st_m, slot_m, 128, None)
            except _StopAtForward:
                pass
            assert seen_entry_ids == [md_m["entry_id"]]
            assert decode_count[0] == 1  # Never re-decoded a second time on fallback!
            assert slot_m.prefix_restored_tokens == 256
            assert mm.seen == [(257, 256, 256, 256)]
            assert bank_m.ssd_hits == 0
            assert cold_m.stats()["restore_hits"] == 0
            assert _saved_hits(cold_m, md_m["entry_id"]) == 0
            cold_m.close()

        # Part C: Synthetic bank verification of entry_id + prefer_longer_ssd=False + ssd_partial trigger.
        seen_rce_kw: list[dict[str, Any]] = []
        seen_restore_kw: list[dict[str, Any]] = []

        class _PartialAndFullBank:
            prefix_block_size = 256

            def plan_restore(self, token_ids: Any, **kw: Any) -> dict[str, Any]:
                return {
                    "source": "ssd",
                    "restore_mode": "full",
                    "reuse_tokens": 1024,
                    "ram_reuse_tokens": 256,
                    "ram_mode": "exact",
                    "ram_source": SimpleNamespace(token_ids=tuple(token_ids[:256]), prefix_len=256),
                    "ssd_full": {"entry_id": "eid-1024", "restore_point": 1024, "restore_mode": "full"},
                    "ssd_partial": None,
                }

            def restore_cold_exact(self, runtime: Any, token_ids: Any, *, entry_id: str | None = None, **kw: Any) -> Any:
                seen_rce_kw.append({"entry_id": entry_id, **kw})
                return None

            def restore(self, runtime: Any, token_ids: Any, *, prefer_longer_ssd: bool = True, **kw: Any) -> Any:
                seen_restore_kw.append({"prefer_longer_ssd": prefer_longer_ssd, **kw})
                return SessionBankRestore(
                    SimpleNamespace(token_ids=tuple(token_ids[:256]), prefix_len=256, gdn_boundaries=()),
                    [_FakeKVCacheLayer(offset=256)],
                    None,
                    None,
                    1024,
                    cache_source="ram",
                    restore_mode="clone",
                )

        m_syn = _TinyHybridModel()
        st_syn = _make_chat_endpoint_state()
        st_syn.runtime.model = m_syn
        st_syn.runtime.make_cache = m_syn.make_cache
        drv_syn = srv._Qwen4BatchedExecutionDriver(st_syn, m_syn, m_syn)
        keys_syn = list(range(1, 1201))
        slot_syn = SimpleNamespace(
            slot_id=5, prompt_ids=tuple(keys_syn), prompt_len=len(keys_syn), metadata={}, shared_prefix_tokens=256
        )
        r_syn, inst_syn = drv_syn._restore_v3_best_prefix(
            slot=slot_syn,
            slot_state=Qwen4SlotExecutionState(5, "r-syn", len(keys_syn)),
            runtime=st_syn.runtime,
            keys=keys_syn,
            bank=_PartialAndFullBank(),
            slot_has_mtp=False,
            identity={"session_id": "s", "mtp_history_policy": "cycle"},
        )
        assert r_syn is not None and inst_syn == 256
        assert seen_rce_kw and seen_rce_kw[0]["entry_id"] == "eid-1024"
        assert seen_restore_kw and seen_restore_kw[0]["prefer_longer_ssd"] is False


def test_reasoning_repair_zero_clone_prompt_anchor_and_checkpoint_identity_guard():
    """P1 #2: Recoverable one-copy prompt anchor reuses live cache with 0 clones
    (keeping the prior prompt lease recoverable); mismatched captured_content_token_ids
    fails closed in stripped-stop checkpoint fallback; conflicting live lease clones or refuses."""
    from unittest.mock import patch

    import mtplx.generation as gen_mod
    from mtplx.cache_state import snapshot_untrimmable_cache
    from mtplx.one_copy import prompt_lease_fields

    with mx.stream(mx.cpu):
        # 1. Recoverable prompt anchor -> ZERO clones on BOTH pre_stop_rewind and final_exact!
        if callable(getattr(gen_mod, "prepare_live_state_handover", None)):
            for stop_case in (True, False):
                m = _TinyHybridModel()
                bank = SessionBank(max_entries=16, max_bytes=64 * 2**20)
                s = _make_chat_endpoint_state(bank=bank)
                s.generation_executor = None
                rt = s.runtime
                rt.model = m
                rt.make_cache = m.make_cache
                rt.mtp_enabled = False
                rt.qwen4_fixed_m4_compiled_verify = True
                trunk = m.make_cache()
                p = [1, 2]
                logits = m(mx.array([p], dtype=mx.int32), cache=trunk)[:, -1, :]
                fields = prompt_lease_fields(
                    trunk,
                    committed_mtp_cache=None,
                    hidden=None,
                    prompt_len=2,
                    boundaries=[],
                    runtime=rt,
                )
                anchor_entry = bank.put(
                    runtime=rt,
                    token_ids=p,
                    cache=trunk,
                    logits=logits,
                    hidden=None,
                    session_id="s",
                    mtp_history_policy="cycle",
                    **fields,
                )
                assert anchor_entry is not None and anchor_entry.live_ref_only and anchor_entry.cache_ref is trunk
                m(mx.array([[3, 4]], dtype=mx.int32), cache=trunk)
                if stop_case:
                    pre = gen_mod._capture_pre_stop_boundary_from_cache(
                        trunk, pre_stop_len=4, stop_token_id=99
                    )
                    fin = m(mx.array([[99]], dtype=mx.int32), cache=trunk)[:, -1, :]
                    out = [3, 4, 99]
                else:
                    pre = None
                    fin = m(mx.array([[5]], dtype=mx.int32), cache=trunk)[:, -1, :]
                    out = [3, 4, 5]
                target = p + ([3, 4] if stop_case else [3, 4, 5]) + [70, 71]
                fs = GenerationFinalState(
                    final_trunk_cache=trunk,
                    final_logits=fin,
                    final_hidden=None,
                    final_committed_mtp_cache=None,
                    generated_token_ids=tuple(out),
                    safe_to_commit=True,
                    finish_reason="stop",
                )
                fs.captured_content_token_ids = tuple(p + out)
                fs.captured_physical_offset = len(p) + len(out)
                fs.pre_stop_state = pre
                fs.terminal_stop_token_id = 99 if stop_case else None
                with (
                    patch.object(srv, "_default_stop_tokens", lambda _: {99}),
                    patch.object(srv, "_clone_cache_private", wraps=srv._clone_cache_private) as clone_spy,
                ):
                    overlay, diag = srv._prepare_reasoning_repair_handover(
                        s,
                        pass1_final_state=fs,
                        attempt_prompt_ids=p,
                        first_tokens=out,
                        repair_prompt_ids=target,
                        vision_splice=None,
                        session_bank=bank,
                        session_id="s",
                        pass1_banked_to_delegate=False,
                    )
                assert clone_spy.call_count == 0
                assert diag["mode"] == ("pre_stop_rewind" if stop_case else "final_exact")
                assert diag["tokens"] == (4 if stop_case else 5)
                got = overlay.restore(rt, target, mode="reference", session_id="s")
                assert got is not None and got.cache is trunk
                # Advancing Pass 2 leaves the earlier 2-token prompt lease recoverable!
                m(mx.array([[77]], dtype=mx.int32), cache=got.cache)
                old = bank.restore(rt, p + [6], mode="clone", session_id="s", require_mtp_history=False)
                assert old is not None and old.cache[0].offset == old.cache[1][0].item() == 2

            # Conflicting non-recoverable live lease (missing rewind anchor) MUST clone or refuse!
            m_conf = _TinyHybridModel()
            bank_conf = SessionBank(max_entries=16, max_bytes=64 * 2**20)
            s_conf = _make_chat_endpoint_state(bank=bank_conf)
            s_conf.generation_executor = None
            s_conf.runtime.model = m_conf
            s_conf.runtime.make_cache = m_conf.make_cache
            s_conf.runtime.mtp_enabled = False
            trunk_conf = m_conf.make_cache()
            p_conf = [1, 2]
            fin_conf = m_conf(mx.array([p_conf + [3, 4]], dtype=mx.int32), cache=trunk_conf)[:, -1, :]
            # Bank Pass 1's full 4-token answer (not an earlier prompt anchor -> genuine conflict!)
            e_conf = bank_conf.put(
                runtime=s_conf.runtime,
                token_ids=p_conf + [3, 4],
                cache=trunk_conf,
                logits=fin_conf,
                hidden=None,
                session_id="s",
                keep_live_ref=True,
                mtp_history_policy="cycle",
            )
            assert e_conf is not None and e_conf.cache_ref is trunk_conf
            fs_conf = GenerationFinalState(
                final_trunk_cache=trunk_conf,
                final_logits=fin_conf,
                final_hidden=None,
                final_committed_mtp_cache=None,
                generated_token_ids=(3, 4),
                safe_to_commit=True,
                finish_reason="stop",
            )
            fs_conf.captured_content_token_ids = (1, 2, 3, 4)
            fs_conf.captured_physical_offset = 4
            # Refusal when private clone fails!
            with patch.object(srv, "_clone_cache_private", lambda *_a, **_k: None):
                ov_ref, diag_ref = srv._prepare_reasoning_repair_handover(
                    s_conf,
                    pass1_final_state=fs_conf,
                    attempt_prompt_ids=p_conf,
                    first_tokens=[3, 4],
                    repair_prompt_ids=[1, 2, 3, 4, 70, 71],
                    vision_splice=None,
                    session_bank=bank_conf,
                    session_id="s",
                    pass1_banked_to_delegate=False,
                )
            assert ov_ref is bank_conf and diag_ref["mode"] == "none" and diag_ref["tokens"] == 0

        # 2. Mismatched captured_content_token_ids in stripped-stop checkpoint fallback FAILS CLOSED!
        m_mm = _TinyHybridModel()
        bank_mm = SessionBank(max_entries=16, max_bytes=64 * 2**20)
        s_mm = _make_chat_endpoint_state(bank=bank_mm)
        s_mm.generation_executor = None
        s_mm.runtime.model = m_mm
        s_mm.runtime.make_cache = m_mm.make_cache
        s_mm.runtime.mtp_enabled = False
        trunk_mm = m_mm.make_cache()
        m_mm(mx.array([[6, 7, 3]], dtype=mx.int32), cache=trunk_mm)
        snap_mm = snapshot_untrimmable_cache(trunk_mm)
        fin_mm = m_mm(mx.array([[4, 99]], dtype=mx.int32), cache=trunk_mm)[:, -1, :]
        fs_mm = GenerationFinalState(
            final_trunk_cache=trunk_mm,
            final_logits=fin_mm,
            final_hidden=None,
            final_committed_mtp_cache=None,
            generated_token_ids=(3, 4, 99),
            safe_to_commit=True,
            finish_reason="stop",
            prompt_gdn_boundaries=((3, snap_mm, None),),
        )
        fs_mm.captured_content_token_ids = (6, 7, 3, 4, 99)
        fs_mm.captured_physical_offset = 5
        fs_mm.terminal_stop_token_id = 99
        with patch.object(srv, "_default_stop_tokens", lambda _: {99}):
            ov_mm, diag_mm = srv._prepare_reasoning_repair_handover(
                s_mm,
                pass1_final_state=fs_mm,
                attempt_prompt_ids=[1, 2],
                first_tokens=[3, 4, 99],
                repair_prompt_ids=[1, 2, 3, 4, 70, 71],
                vision_splice=None,
                session_bank=bank_mm,
                session_id="s",
                pass1_banked_to_delegate=False,
            )
        assert ov_mm is bank_mm
        assert diag_mm["mode"] == "none" and diag_mm["tokens"] == 0
        # Live cache was NOT rewound on mismatch!
        assert trunk_mm[0].offset == 5 and int(trunk_mm[1][0].item()) == 5


def test_v3_restore_opt_out_controls_uniform_across_plan_near_and_donors(monkeypatch):
    """P1 #3: MTPLX_SESSION_NEAR_PREFIX_RESTORE=0 and MTPLX_SESSION_BLOCK_PREFIX_RESTORE=0
    disable near/block/retry planning, secondary lookup, installation, and donor discovery
    while preserving ordinary exact RAM prefixes and complete SSD full prefixes."""
    with mx.stream(mx.cpu):
        m = _TinyHybridModel()
        bank = SessionBank(max_entries=16, max_bytes=64 * 2**20)
        s = _make_chat_endpoint_state(bank=bank)
        s.runtime.model = m
        s.runtime.make_cache = m.make_cache
        s.runtime.mtp_enabled = False
        drv = srv._Qwen4BatchedExecutionDriver(s, m, m)

        # Bank a longer 549-token prompt+reply entry with a valid checkpoint at 545,
        # matching the driver's exact identity.
        prompt_545 = list(range(1, 546))
        longer_549 = prompt_545 + [5, 1, 2, 3]
        slot = SimpleNamespace(
            slot_id=1,
            prompt_ids=tuple(prompt_545),
            prompt_len=len(prompt_545),
            shared_prefix_tokens=545,
            metadata={
                "session_id": "owner-opt",
                "generation_kwargs": {
                    "session_bank": bank,
                    "generation_mode": "ar",
                },
            },
        )
        st = Qwen4SlotExecutionState(1, "req-opt", len(prompt_545))
        ident = drv._session_bank_identity(slot)
        id_put = {k: v for k, v in ident.items() if k != "session_id"}
        c_long = m.make_cache()
        logits_545 = m(mx.array([prompt_545], dtype=mx.int32), cache=c_long)[:, -1, :]
        from mtplx.cache_state import snapshot_untrimmable_cache

        snap_545 = snapshot_untrimmable_cache(c_long)
        logits_549 = m(mx.array([[5, 1, 2, 3]], dtype=mx.int32), cache=c_long)[:, -1, :]
        e_long = bank.put(
            runtime=s.runtime,
            token_ids=longer_549,
            cache=c_long,
            logits=logits_549,
            hidden=None,
            session_id="owner-opt",
            gdn_boundaries=[(545, snap_545, None)],
            boundary_logits=(545, logits_545),
            keep_live_ref=False,
            **id_put,
        )
        assert e_long is not None

        # Positive control: enabled restores all 545 tokens and protects the retry donor!
        donors_on = drv._resolve_slot_validated_donor_keys(bank, slot, slot_state=st)
        assert tuple(longer_549) in donors_on
        r_on, inst_on = drv._restore_v3_best_prefix(
            slot=slot,
            slot_state=st,
            runtime=s.runtime,
            keys=prompt_545,
            bank=bank,
            slot_has_mtp=False,
            identity=ident,
        )
        assert r_on is not None and inst_on == 545

        for env_key in ("MTPLX_SESSION_NEAR_PREFIX_RESTORE", "MTPLX_SESSION_BLOCK_PREFIX_RESTORE"):
            monkeypatch.setenv(env_key, "0")
            # Near/block donor is excluded when disabled!
            donors_off = drv._resolve_slot_validated_donor_keys(bank, slot, slot_state=st)
            assert tuple(longer_549) not in donors_off
            # Best-prefix restore returns 0 (does NOT install the 545 near-prefix retry)!
            r_off, inst_off = drv._restore_v3_best_prefix(
                slot=slot,
                slot_state=st,
                runtime=s.runtime,
                keys=prompt_545,
                bank=bank,
                slot_has_mtp=False,
                identity=ident,
            )
            assert r_off is None and inst_off == 0
            monkeypatch.delenv(env_key, raising=False)

        # Now add an ordinary exact 256-token RAM prefix and verify it STILL restores
        # and stays protected as a donor even with both near/block env controls off!
        c_exact = m.make_cache()
        logits_256 = m(mx.array([prompt_545[:256]], dtype=mx.int32), cache=c_exact)[:, -1, :]
        e_exact = bank.put(
            runtime=s.runtime,
            token_ids=prompt_545[:256],
            cache=c_exact,
            logits=logits_256,
            hidden=None,
            session_id="owner-opt",
            keep_live_ref=False,
            **id_put,
        )
        assert e_exact is not None
        for env_key in ("MTPLX_SESSION_NEAR_PREFIX_RESTORE", "MTPLX_SESSION_BLOCK_PREFIX_RESTORE"):
            monkeypatch.setenv(env_key, "0")
            donors_ex = drv._resolve_slot_validated_donor_keys(bank, slot, slot_state=st)
            assert tuple(prompt_545[:256]) in donors_ex
            assert tuple(longer_549) not in donors_ex
            r_ex, inst_ex = drv._restore_v3_best_prefix(
                slot=slot,
                slot_state=st,
                runtime=s.runtime,
                keys=prompt_545,
                bank=bank,
                slot_has_mtp=False,
                identity=ident,
            )
            assert r_ex is not None and inst_ex == 256
            monkeypatch.delenv(env_key, raising=False)


def test_mtp_batch_session_hook_defers_hit_until_accepted(monkeypatch, tmp_path):
    """N6 R3 batch-hook accounting: provisional restore passes commit_hit=False and
    credits mark_prefix_hit ONLY after hidden & history pass fail-closed checks."""
    calls: list[dict[str, Any]] = []
    hits: list[tuple[Any, str]] = []

    class _ProvisionalBank:
        checkpoint_budget_bytes = None

        def __init__(self, *, hidden: Any, history: Any) -> None:
            self.hidden = hidden
            self.history = history
            self.entry = SimpleNamespace(
                prefix_len=1024,
                hits=0,
                last_access_s=0.0,
                cache_source="ssd",
                ssd_cache_hit=True,
                gdn_boundaries=(),
            )

        def near_prefix_candidates(self, *_a, **_kw) -> list[tuple[Any, int]]:
            return [(self.entry, 768)]

        def restore_entry_prefix_cache(
            self,
            _rt: Any,
            _entry: Any,
            matched: int,
            *,
            mode: str = "clone",
            cache_factory: Any = None,
            commit_hit: bool = True,
        ) -> tuple[Any, Any, str, int, Any]:
            calls.append({"matched": matched, "mode": mode, "commit_hit": commit_hit})
            return ([_FakeKVCacheLayer(offset=768)], self.history, "clone", 768, self.hidden)

        def mark_prefix_hit(self, entry: Any, *, source: str = "ram") -> None:
            hits.append((entry, source))

    lane = SimpleNamespace(
        prefill_request=SimpleNamespace(
            keywords={"target_cache_factory": lambda: [_FakeKVCacheLayer(offset=0)]}
        )
    )
    state = _make_chat_endpoint_state()
    state.args.mtp_history_policy = "cycle"
    prompt = list(range(1, 1025))

    # 1. Missing history -> rejected with commit_hit=False and 0 mark_prefix_hit calls!
    obs_no_hist: dict[str, Any] = {}
    bank_no_hist = _ProvisionalBank(hidden=mx.zeros((1, 1, 4)), history=None)
    restore_hook, _ = srv._build_mtp_batch_session_hooks(
        state,
        prompt_ids=prompt,
        session_bank=bank_no_hist,
        session_id="s-batch",
        template_hash="tmpl",
        policy_fingerprint="fp",
        lane=lane,
        request_observability=obs_no_hist,
    )
    assert restore_hook is not None and restore_hook() is None
    assert obs_no_hist["mtp_batch_session_restore"]["hit"] is False
    assert calls[-1]["commit_hit"] is False
    assert hits == []

    # 2. Missing hidden -> rejected with commit_hit=False and 0 mark_prefix_hit calls!
    obs_no_hid: dict[str, Any] = {}
    bank_no_hid = _ProvisionalBank(hidden=None, history=[_FakeKVCacheLayer(offset=767)])
    restore_hook2, _ = srv._build_mtp_batch_session_hooks(
        state,
        prompt_ids=prompt,
        session_bank=bank_no_hid,
        session_id="s-batch",
        template_hash="tmpl",
        policy_fingerprint="fp",
        lane=lane,
        request_observability=obs_no_hid,
    )
    assert restore_hook2 is not None and restore_hook2() is None
    assert obs_no_hid["mtp_batch_session_restore"]["hit"] is False
    assert calls[-1]["commit_hit"] is False
    assert hits == []

    # 3. Valid history + hidden -> accepted with commit_hit=False and EXACTLY 1 mark_prefix_hit!
    obs_ok: dict[str, Any] = {}
    bank_ok = _ProvisionalBank(
        hidden=mx.zeros((1, 1, 4)), history=[_FakeKVCacheLayer(offset=767)]
    )
    restore_hook3, _ = srv._build_mtp_batch_session_hooks(
        state,
        prompt_ids=prompt,
        session_bank=bank_ok,
        session_id="s-batch",
        template_hash="tmpl",
        policy_fingerprint="fp",
        lane=lane,
        request_observability=obs_ok,
    )
    res_ok = restore_hook3()
    assert res_ok is not None and res_ok.restore_point == 768
    assert obs_ok["mtp_batch_session_restore"]["hit"] is True
    assert calls[-1]["commit_hit"] is False
    assert len(hits) == 1 and hits[0][0] is bank_ok.entry

    # 4. Real SessionBank + in-memory SSD cold tier under cycle policy (N6 R3 exact repro):
    # missing history or missing boundary hidden -> 0 bank, tier, and SQLite hits; valid -> 1 each!
    if srv._callable_accepts_keyword(SessionBank.restore_entry_prefix_cache, "commit_hit"):
        import sqlite3
        from unittest.mock import patch

        from mtplx.cache_bank.codec import encode_payload
        from mtplx.cache_bank.cold_tier import SessionBankColdTier
        from mtplx.cache_state import snapshot_cache, snapshot_untrimmable_cache

        with mx.stream(mx.cpu):
            monkeypatch.setenv("MTPLX_MTP_HISTORY_POLICY", "cycle")
            for case in ("no_history", "no_hidden", "valid"):
                cold = _open_cold_store(tmp_path / case)
                m = _TinyHybridModel()

                def _make_kv_cache(_m=m):
                    return [QSACache(4), ArraysCache(size=2)]

                def _make_mtp_cache():
                    return [QSACache(4)]

                rt = SimpleNamespace(
                    model=m,
                    model_path="qwen4",
                    mtp_enabled=True,
                    make_cache=_make_kv_cache,
                    make_mtp_cache=_make_mtp_cache,
                    backend_id="qwen4",
                )
                bank = SessionBank(max_entries=16, max_bytes=64 * 2**20)
                c_full = _make_kv_cache()
                k_1024 = mx.full((1, 1, 1024, 4), 1.0, dtype=mx.float16)
                c_full[0].kv.update_and_fetch(k_1024, k_1024)
                c_full[1][0] = mx.array([[1024]])
                c_full[1][1] = mx.full((1, 1, 2, 2), 1024.0)
                c_768 = _make_kv_cache()
                k_768 = mx.full((1, 1, 768, 4), 1.0, dtype=mx.float16)
                c_768[0].kv.update_and_fetch(k_768, k_768)
                c_768[1][0] = mx.array([[768]])
                c_768[1][1] = mx.full((1, 1, 2, 2), 768.0)
                ckpt_hid = None if case == "no_hidden" else mx.ones((1, 1, 4))
                ckpt = [(768, snapshot_untrimmable_cache(c_768), ckpt_hid)]
                mtp_snap = None
                if case != "no_history":
                    mc = _make_mtp_cache()
                    mk = mx.full((1, 1, 1023, 4), 1.0, dtype=mx.float16)
                    mc[0].kv.update_and_fetch(mk, mk)
                    mtp_snap = snapshot_cache(mc)
                entry = bank.put(
                    runtime=rt,
                    token_ids=prompt,
                    cache=c_full,
                    logits=mx.ones((1, 8)),
                    hidden=mx.ones((1, 1, 4)),
                    session_id="s-batch",
                    hidden_variant="post_norm",
                    template_hash="tmpl",
                    mtp_history_policy="cycle",
                    draft_head_identity=None,
                    policy_fingerprint="fp",
                    gdn_boundaries=ckpt,
                    keep_live_ref=False,
                )
                assert entry is not None
                if mtp_snap is not None:
                    entry.mtp_history_snapshot = mtp_snap
                    entry.mtp_snapshot_epoch = entry.snapshot_epoch
                enc = encode_payload(
                    cache_snapshot=snapshot_cache(c_full),
                    logits=mx.ones((1, 8)),
                    hidden=mx.ones((1, 1, 4)),
                    mtp_history_snapshot=mtp_snap,
                    gdn_boundaries=ckpt,
                    has_recurrent=True,
                    block_size=128,
                )
                md = cold._metadata_for_entry(
                    entry, capabilities=["exact", "gdn_boundaries"], payload_nbytes=enc.nbytes
                )
                md["entry_dir"] = "entries/" + md["entry_id"]
                _save_payload(cold, md, enc.spec)
                blobs = {md["entry_id"]: enc.tensors}
                bank.clear()
                bank.cold_tier = cold
                real_dec = cold._decode_restore_row
                cold._decode_restore_row = (
                    lambda meta, tokens, payload, read_tensor, _rd=real_dec, _bl=blobs, **a: _rd(
                        meta, tokens, payload, _bl[meta["entry_id"]].__getitem__, **a
                    )
                )
                st_b = SimpleNamespace(
                    runtime=rt,
                    args=SimpleNamespace(mtp_history_policy="cycle"),
                    draft_head_identity=None,
                )
                lane_b = SimpleNamespace(
                    prefill_request=SimpleNamespace(keywords={"target_cache_factory": _make_kv_cache})
                )
                obs_b: dict[str, Any] = {}
                hook_b, _ = srv._build_mtp_batch_session_hooks(
                    st_b,
                    prompt_ids=prompt,
                    session_bank=bank,
                    session_id="s-batch",
                    template_hash="tmpl",
                    policy_fingerprint="fp",
                    lane=lane_b,
                    request_observability=obs_b,
                )
                got_b = hook_b()
                sql_h = _saved_hits(cold, md["entry_id"])
                if case == "valid":
                    assert got_b is not None and got_b.restore_point == 768
                    assert obs_b["mtp_batch_session_restore"]["hit"] is True
                    assert bank.ssd_hits == 1 and cold.stats()["restore_hits"] == 1 and sql_h == 1
                else:
                    assert got_b is None
                    assert obs_b["mtp_batch_session_restore"]["hit"] is False
                    assert bank.ssd_hits == 0 and cold.stats()["restore_hits"] == 0 and sql_h == 0
                cold.close()
