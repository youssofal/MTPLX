"""CPU-only regression tests for memory, swap, 32 GB 104K fit, lease budgeting, and buffer limits."""

from __future__ import annotations

import gc
from types import SimpleNamespace
import weakref

import mlx.core as mx
import numpy as np
import pytest

from mtplx import memory_plan as mp
from mtplx import one_copy
from mtplx import session_bank as sb_mod
from mtplx import system_memory as sm
from mtplx.attention_context import attention_phase
from mtplx.cache_state import CacheSnapshot, snapshot_untrimmable_cache
from mtplx.engine import buffer_limits
from mtplx.engine import runtime as engine_runtime
from mtplx.engine_session import EngineSessionManager
from mtplx.models.inkling.cache import WindowCache
from mtplx.models.inkling.runtime import InklingRuntime
from mtplx.server import openai as srv
from mtplx.session_bank import SessionBank


GIB = 1024**3
MIB = 1024**2


# ---------------------------------------------------------------------------
# 1. iogpu.wired_limit_mb + zero-copy prompt_flash -> 32 GB & 24 GB fits
# ---------------------------------------------------------------------------


class TestWiredLimitAndZeroCopyPricing:
    def test_iogpu_wired_limit_lifts_32gb_envelope_with_safe_os_margin(self):
        # Default 32 GB without raised wired limit: 75% = 24 GiB.
        assert mp.usable_engine_bytes(32 * GIB, wired_limit_bytes=0) == 24 * GIB
        assert mp.max_engine_bytes(32 * GIB, wired_limit_bytes=0) == 24 * GIB

        # User raised iogpu.wired_limit_mb to 28 GiB: honored cleanly (leaves 4 GiB OS margin).
        assert mp.usable_engine_bytes(32 * GIB, wired_limit_bytes=28 * GIB) == 28 * GIB
        assert mp.max_engine_bytes(32 * GIB, wired_limit_bytes=28 * GIB) == 28 * GIB
        assert mp.engine_envelope_bytes(32 * GIB, wired_limit_bytes=28 * GIB) == 28 * GIB

        # Excessively high wired limit (31 GiB on 32 GB) is clamped by the 4 GiB OS margin.
        assert mp.usable_engine_bytes(32 * GIB, wired_limit_bytes=31 * GIB) == 28 * GIB

        # 24 GB with raised wired limit (20 GiB): honored (leaves 4 GiB OS margin).
        assert mp.usable_engine_bytes(24 * GIB, wired_limit_bytes=20 * GIB) == 20 * GIB
        assert mp.usable_engine_bytes(24 * GIB, wired_limit_bytes=23 * GIB) == 20 * GIB

        # Untouched desktop headroom (90/144/192 GiB) is preserved at default wired_limit_mb (0 or <=75%).
        assert mp.usable_engine_bytes(128 * GIB, wired_limit_bytes=0) == 90 * GIB
        assert mp.usable_engine_bytes(128 * GIB, wired_limit_bytes=96 * GIB) == 90 * GIB
        assert mp.usable_engine_bytes(192 * GIB, wired_limit_bytes=0) == 144 * GIB
        assert mp.usable_engine_bytes(512 * GIB, wired_limit_bytes=0) == 192 * GIB
        # Option B: raised iogpu.wired_limit_mb (>75% RAM) lifts 128 GB up to RAM - 16 GiB (112 GiB),
        # while explicit opt-out preserves the 90 GiB cap.
        assert mp.usable_engine_bytes(128 * GIB, wired_limit_bytes=120 * GIB) == 112 * GIB
        assert (
            mp.usable_engine_bytes(
                128 * GIB,
                wired_limit_bytes=120 * GIB,
                allow_raised_wired_uplift=False,
            )
            == 90 * GIB
        )

    def test_memory_budget_never_inherits_host_wired_limit(self, monkeypatch):
        monkeypatch.setattr(mp, "detect_total_ram_bytes", lambda: 32 * GIB)
        monkeypatch.setattr(mp, "detect_iogpu_wired_limit_bytes", lambda: 28 * GIB)

        # Full 32 GB machine honors 28 GiB wired limit.
        full = mp.plan_memory(
            total_ram_bytes=32 * GIB,
            model_weights_bytes=16 * GIB,
            kv_bytes_per_token=32768,
            model_max_context=131072,
        )
        assert full.usable_bytes == 28 * GIB
        assert full.usable_source == "wired_limit"
        assert "(iogpu.wired_limit_mb)" in mp.describe_plan(full)

        # Tighter --memory-budget 24G does NOT inherit the host's 28 GiB wired limit.
        budgeted = mp.plan_memory(
            total_ram_bytes=32 * GIB,
            memory_budget_bytes=24 * GIB,
            model_weights_bytes=16 * GIB,
            kv_bytes_per_token=32768,
            model_max_context=131072,
        )
        assert budgeted.usable_bytes == 18 * GIB
        assert budgeted.usable_source == "formula"

    def test_32gb_mac_with_28gb_wired_limit_fits_104k_inkling_prompt(self):
        # Inkling 2 Mini Bare Speed geometry (~16.8 GiB weights, 32 KB/tok global KV, 4 KB/tok draft KV).
        common = dict(
            total_ram_bytes=32 * GIB,
            model_weights_bytes=int(16.8 * GIB),
            kv_bytes_per_token=32768,
            aux_bytes_per_token=4096,
            fixed_cache_bytes=700 * MIB,
            runtime_transients_bytes=int(1.78 * GIB),
            tight_runtime_transients_bytes=int(1.0 * GIB),
            tight_machine_measured=True,
            model_max_context=131072,
            requested_context=104_000,
        )
        # Before fix: 24 GiB cap + phantom 4,096 B/tok copy charge refuses / overcommits 104K.
        before = mp.plan_memory(
            **common,
            attention_kv_copy_bytes_per_token=4096,
            wired_limit_bytes=0,
        )
        assert before.context_overcommitted is True
        assert before.context_window_fit < 104_000

        # After fix: 28 GiB wired limit + zero-copy prompt_flash fits 104K cleanly with headroom.
        after = mp.plan_memory(
            **common,
            attention_kv_copy_bytes_per_token=0,
            wired_limit_bytes=28 * GIB,
        )
        assert after.model_fits is True
        assert after.usable_bytes == 28 * GIB
        assert after.usable_source == "wired_limit"
        assert after.context_overcommitted is False
        assert after.context_window_fit >= 104_000

    def test_24gb_mac_gains_context_without_phantom_kv_copy_charge(self):
        common = dict(
            total_ram_bytes=24 * GIB,
            model_weights_bytes=int(16.8 * GIB),
            kv_bytes_per_token=32768,
            aux_bytes_per_token=4096,
            fixed_cache_bytes=500 * MIB,
            runtime_transients_bytes=int(1.78 * GIB),
            tight_runtime_transients_bytes=int(0.6 * GIB),
            tight_machine_measured=True,
            tight_window_tokens=65536,
            model_max_context=131072,
            wired_limit_bytes=20 * GIB,
        )
        with_phantom = mp.plan_memory(**common, attention_kv_copy_bytes_per_token=4096)
        zero_copy = mp.plan_memory(**common, attention_kv_copy_bytes_per_token=0)
        assert zero_copy.model_fits is True
        assert zero_copy.context_window_fit > with_phantom.context_window_fit

    def test_apply_metal_memory_caps_honors_raised_wired_limit(self, monkeypatch):
        monkeypatch.delenv("MTPLX_MEMORY_LIMIT_BYTES", raising=False)
        monkeypatch.delenv("MTPLX_WIRED_LIMIT_BYTES", raising=False)
        monkeypatch.setattr(mp, "detect_total_ram_bytes", lambda: 32 * GIB)
        monkeypatch.setattr(mp, "detect_iogpu_wired_limit_bytes", lambda: 28 * GIB)

        applied_calls: dict[str, int] = {}

        class _FakeMx:
            class metal:
                @staticmethod
                def is_available():
                    return True

            @staticmethod
            def set_memory_limit(val):
                applied_calls["memory"] = int(val)
                return 0

            @staticmethod
            def set_wired_limit(val):
                applied_calls["wired"] = int(val)
                return 0

        res = srv._apply_metal_memory_caps(mx_module=_FakeMx, total_ram_bytes=32 * GIB)
        assert res["applied"] is True
        assert applied_calls["memory"] == 28 * GIB
        assert applied_calls["wired"] == 28 * GIB

    def test_attention_kv_copy_bytes_zero_under_prompt_flash_and_billed_on_stock(self, monkeypatch):
        from mtplx.models.inkling.fast import prompt_route

        rt = SimpleNamespace(
            model=SimpleNamespace(config={"num_key_value_heads": 8, "head_dim": 128}),
            target_footprint=SimpleNamespace(full_bytes_per_token=32768),
        )
        assert mp.effective_attention_kv_copy_bytes_per_token(4096, zero_copy_attention=True) == 0
        assert mp.effective_attention_kv_copy_bytes_per_token(4096, zero_copy_attention=False) == 4096

        # Both prompt_flash and fast decode active -> zero copy.
        monkeypatch.delenv("MTPLX_INKLING_PROMPT_FLASH", raising=False)
        monkeypatch.delenv("MTPLX_INKLING_FAST", raising=False)
        monkeypatch.delenv("MTPLX_INKLING_STAGES", raising=False)
        monkeypatch.setattr(prompt_route, "flash_attention_on", lambda _tokens=None: True)
        assert InklingRuntime.attention_kv_copy_bytes_per_token(rt) == 0

        # Prompt flash off -> stock fallback bills 4,096 B/tok.
        monkeypatch.setattr(prompt_route, "flash_attention_on", lambda _tokens=None: False)
        assert InklingRuntime.attention_kv_copy_bytes_per_token(rt) == 4096

        # Fast decode off -> stock decode fallback bills 4,096 B/tok.
        monkeypatch.setattr(prompt_route, "flash_attention_on", lambda _tokens=None: True)
        monkeypatch.setenv("MTPLX_INKLING_FAST", "off")
        assert InklingRuntime.attention_kv_copy_bytes_per_token(rt) == 4096


# ---------------------------------------------------------------------------
# 2. Engine::release_idle_temporaries() wired before prefill, 507, and pressure
# ---------------------------------------------------------------------------


class TestReleaseIdleTemporariesWiring:
    def test_module_helpers_safe_when_engine_not_loaded(self, monkeypatch):
        monkeypatch.setattr(engine_runtime, "_ENGINE", None)
        assert engine_runtime.idle_temporaries_bytes() == 0
        assert engine_runtime.release_idle_temporaries() == 0

        class _FakeEngine:
            def __init__(self):
                self.pool = 320 * MIB
                self.releases = 0

            def in_flight(self):
                return False

            def stuck(self):
                return False

            def counters(self):
                return {"pool_bytes": self.pool}

            def release_idle_temporaries(self):
                self.releases += 1
                freed, self.pool = self.pool, 0
                return freed

        fake = _FakeEngine()
        monkeypatch.setattr(engine_runtime, "_ENGINE", fake)
        assert engine_runtime.idle_temporaries_bytes() == 320 * MIB
        assert engine_runtime.release_idle_temporaries() == 320 * MIB
        assert fake.releases == 1
        assert engine_runtime.idle_temporaries_bytes() == 0

    def test_release_idle_temporaries_runs_before_prefill_admission(self, monkeypatch):
        temps = {"bytes": 360 * MIB, "releases": 0}
        active = {"bytes": 18 * GIB + 360 * MIB}

        class _Rt:
            def idle_temporaries_bytes(self):
                return temps["bytes"]

            def release_idle_temporaries(self):
                temps["releases"] += 1
                freed = temps["bytes"]
                temps["bytes"] = 0
                active["bytes"] -= freed
                return freed

        monkeypatch.setattr(
            srv,
            "_mlx_memory_stats_live",
            lambda: {"ok": True, "active_memory_bytes": active["bytes"], "cache_memory_bytes": 0},
        )
        monkeypatch.setattr(srv, "_release_allocator_pool", lambda: {"pool_bytes": 0})
        monkeypatch.setattr(srv, "phys_footprint_bytes", lambda *a, **k: 0)
        monkeypatch.setattr(
            srv,
            "_read_system_memory",
            lambda: sm.SystemMemory(
                available_bytes=10 * GIB,
                total_bytes=32 * GIB,
                level_percent=70,
                free_bytes=4 * GIB,
                file_backed_bytes=6 * GIB,
                wired_bytes=18 * GIB,
                compressor_bytes=0,
                swap_used_bytes=0,
            ),
        )
        state = SimpleNamespace(
            runtime=_Rt(),
            metal_memory_caps={"memory_limit_bytes": 28 * GIB},
            memory_plan=mp.plan_memory(
                total_ram_bytes=32 * GIB,
                model_weights_bytes=17 * GIB,
                kv_bytes_per_token=32768,
                wired_limit_bytes=28 * GIB,
            ),
            allow_swap=False,
            dashboard=SimpleNamespace(),
            sessions=None,
            lock=None,
        )
        receipt = srv._prefill_admission_shed(
            state, prompt_ids=list(range(128)), session_bank=None, session_id="s1"
        )
        assert temps["releases"] == 1
        assert temps["bytes"] == 0
        assert receipt is not None
        assert receipt.get("refused") is not True
        assert receipt["idle_temporaries_released_bytes"] == 360 * MIB
        assert "engine_idle_temporaries" in receipt["reclamation_steps"]

    def test_release_idle_temporaries_prevents_pre_stream_507(self, monkeypatch):
        from fastapi import HTTPException

        # Mac starts at 0.50 GiB free, abort floor is ~1.0 GiB; releasing 0.40 GiB of
        # pinned decode temporaries allows OS memory to recover to 1.20 GiB -> no 507!
        avail = {"bytes": int(0.50 * GIB)}
        temps = {"bytes": int(0.40 * GIB), "releases": 0}

        class _Rt:
            def idle_temporaries_bytes(self):
                return temps["bytes"]

            def release_idle_temporaries(self):
                temps["releases"] += 1
                freed = temps["bytes"]
                temps["bytes"] = 0
                avail["bytes"] = int(1.20 * GIB)
                return freed

        monkeypatch.setattr(srv, "_engine_busy_signal", lambda _state: False)
        monkeypatch.setattr(
            srv,
            "_read_system_memory",
            lambda: sm.SystemMemory(
                available_bytes=avail["bytes"],
                total_bytes=32 * GIB,
                level_percent=40,
                free_bytes=avail["bytes"],
                file_backed_bytes=0,
                wired_bytes=20 * GIB,
                compressor_bytes=0,
                swap_used_bytes=0,
            ),
        )
        monkeypatch.setattr(
            srv,
            "_mlx_memory_stats_live",
            lambda: {"ok": True, "active_memory_bytes": 18 * GIB, "cache_memory_bytes": 0},
        )
        monkeypatch.setattr(srv, "_release_allocator_pool", lambda: {"pool_bytes": 0})
        monkeypatch.setattr(srv, "_settle_released_memory", lambda _x: None)
        state = SimpleNamespace(
            runtime=_Rt(),
            metal_memory_caps={"memory_limit_bytes": 24 * GIB},
            allow_swap=False,
            sessions=None,
            lock=None,
            dashboard=SimpleNamespace(),
        )
        # Releasing idle temporaries saves the request from HTTP 507.
        assert srv._reject_memory_short_before_stream(state, 4096) is None
        assert temps["releases"] == 1

        # When memory stays under abort floor even after release, release still ran before 507.
        avail["bytes"] = int(0.10 * GIB)
        temps["bytes"] = int(0.30 * GIB)
        temps["releases"] = 0

        def _release_still_short():
            temps["releases"] += 1
            freed = temps["bytes"]
            temps["bytes"] = 0
            avail["bytes"] += freed
            return freed

        state.runtime.release_idle_temporaries = _release_still_short
        with pytest.raises(HTTPException) as exc:
            srv._reject_memory_short_before_stream(state, 4096)
        assert exc.value.status_code == 507
        assert temps["releases"] == 1

    def test_release_idle_temporaries_in_prefill_guard_and_owner_idle(self, monkeypatch):
        temps = {"bytes": 256 * MIB, "releases": 0}

        class _Rt:
            def idle_temporaries_bytes(self):
                return temps["bytes"]

            def release_idle_temporaries(self):
                temps["releases"] += 1
                freed = temps["bytes"]
                temps["bytes"] = 0
                return freed

        monkeypatch.setattr(srv, "_release_allocator_pool", lambda: {"pool_bytes": 0})
        state = SimpleNamespace(
            runtime=_Rt(),
            dashboard=SimpleNamespace(),
            allow_swap=False,
            sessions=None,
        )
        guard = srv._PrefillSystemGuard(state)
        receipt = guard._shed_reusable_memory({"reason": "engine_limit", "pool": 0})
        assert temps["releases"] == 1
        assert receipt["idle_temporaries_released_bytes"] == 256 * MIB

        # Owner-idle return also drains idle temporaries even when MLX cache was 0.
        temps["bytes"] = 192 * MIB
        temps["releases"] = 0
        monkeypatch.setattr(
            srv, "_mlx_allocator_public_stats", lambda: {"cache_memory_bytes": 0}
        )
        monkeypatch.setattr(
            srv,
            "_clear_mlx_cache_after_request",
            lambda _s, *, reason: {"cleared": True, "reason": reason},
        )
        idle_receipt = srv._return_mlx_pool_when_owner_idle(state)
        assert temps["releases"] == 1
        assert idle_receipt["cleared"] is True
        assert idle_receipt["idle_temporaries_released_bytes"] == 192 * MIB


# ---------------------------------------------------------------------------
# 3. Tight <= 36 GiB MLX cache limits + proactive < 48 GiB shed floor
# ---------------------------------------------------------------------------


class TestCacheLimitAndSwapFloors:
    @pytest.mark.parametrize(
        "ram_gib, expected_mib",
        [(8, 128), (16, 128), (24, 256), (32, 512), (36, 512), (48, 4096), (64, 4096), (96, 6144), (128, 8192)],
    )
    def test_mlx_cache_limit_tiers_tight_under_36gb(self, monkeypatch, ram_gib, expected_mib):
        monkeypatch.setattr(srv, "_total_ram_bytes", lambda: ram_gib * GIB)
        assert srv._default_mlx_cache_limit_bytes() == expected_mib * MIB
        # --memory-budget applies the exact same tight <= 36 GiB tiers.
        if ram_gib <= 36:
            assert srv._default_mlx_cache_limit_bytes(memory_budget=ram_gib * GIB) == expected_mib * MIB

    def test_sub_48gb_proactive_shed_floor_without_raising_abort_floor(self, monkeypatch):
        monkeypatch.delenv("MTPLX_SYSTEM_MEMORY_ABORT_FLOOR_BYTES", raising=False)
        monkeypatch.delenv("MTPLX_SYSTEM_MEMORY_SHED_FLOOR_BYTES", raising=False)

        # 24 GB with 18 GB wired: sheds proactively at 2.25 GiB while abort stays below 1 GiB.
        shed24, abort24 = sm.system_memory_floors(24 * GIB, wired_bytes=18 * GIB)
        assert shed24 == (18 * GIB) // 8
        assert abort24 < 1 * GIB

        # 32 GB with 24 GB wired: sheds proactively at 3.0 GiB while eased abort stays below 1.25 GiB.
        shed32, abort32 = sm.system_memory_floors(32 * GIB, wired_bytes=24 * GIB)
        assert shed32 == 3 * GIB
        assert int(1.0 * GIB) <= abort32 < int(1.25 * GIB)

        # 36 GB with 27 GB wired: sheds at 3.375 GiB while abort stays < 1.5 GiB.
        shed36, abort36 = sm.system_memory_floors(36 * GIB, wired_bytes=27 * GIB)
        assert shed36 == (27 * GIB) // 8
        assert abort36 < int(1.5 * GIB)

        # 48+ GB unchanged.
        assert sm.system_memory_floors(48 * GIB, wired_bytes=36 * GIB) == (int(4.5 * GIB), int(2.25 * GIB))


# ---------------------------------------------------------------------------
# 4. Zero 30-second synchronous SSD spill stall
# ---------------------------------------------------------------------------


class TestNoBlockingWriteOutStall:
    def test_release_write_out_cap_lowered_and_gated_under_pressure_or_tight_ram(self, monkeypatch):
        monkeypatch.delenv("MTPLX_RELEASE_WRITE_OUT_BEFORE_RELEASE", raising=False)
        assert sb_mod.RELEASE_WRITE_OUT_MAX_S == 2.0

        roomy_reading = sm.SystemMemory(
            available_bytes=32 * GIB,
            total_bytes=128 * GIB,
            level_percent=80,
            free_bytes=16 * GIB,
            file_backed_bytes=16 * GIB,
            wired_bytes=80 * GIB,
            compressor_bytes=0,
            swap_used_bytes=0,
        )
        tight_reading = sm.SystemMemory(
            available_bytes=6 * GIB,
            total_bytes=32 * GIB,
            level_percent=50,
            free_bytes=3 * GIB,
            file_backed_bytes=3 * GIB,
            wired_bytes=20 * GIB,
            compressor_bytes=0,
            swap_used_bytes=0,
        )
        low_avail_reading = sm.SystemMemory(
            available_bytes=4 * GIB,
            total_bytes=128 * GIB,
            level_percent=20,
            free_bytes=1 * GIB,
            file_backed_bytes=3 * GIB,
            wired_bytes=96 * GIB,
            compressor_bytes=0,
            swap_used_bytes=0,
        )
        roomy_state = SimpleNamespace(memory_budget_bytes=None, memory_plan=None)
        tight_plan_state = SimpleNamespace(
            memory_budget_bytes=None,
            memory_plan=SimpleNamespace(tight_machine=True, total_ram_bytes=128 * GIB),
        )
        budget_32_state = SimpleNamespace(memory_budget_bytes=32 * GIB, memory_plan=None)

        # Roomy non-urgent state above shed floor: allowed (capped at 2.0 s).
        assert srv._should_write_out_before_release(roomy_state, reading=roomy_reading, urgent=False) is True
        # Urgent mid-prefill guard: NEVER blocks on SSD write-out.
        assert srv._should_write_out_before_release(roomy_state, reading=roomy_reading, urgent=True) is False
        # Tight <= 36 GiB Mac or --memory-budget 32G or tight_machine plan: skips synchronous write-out.
        assert srv._should_write_out_before_release(roomy_state, reading=tight_reading, urgent=False) is False
        assert srv._should_write_out_before_release(budget_32_state, reading=roomy_reading, urgent=False) is False
        assert srv._should_write_out_before_release(tight_plan_state, reading=roomy_reading, urgent=False) is False
        # Roomy Mac already below shed floor: skips synchronous write-out.
        assert srv._should_write_out_before_release(roomy_state, reading=low_avail_reading, urgent=False) is False

        # Explicit env override still works in both directions.
        monkeypatch.setenv("MTPLX_RELEASE_WRITE_OUT_BEFORE_RELEASE", "0")
        assert srv._should_write_out_before_release(roomy_state, reading=roomy_reading, urgent=False) is False
        monkeypatch.setenv("MTPLX_RELEASE_WRITE_OUT_BEFORE_RELEASE", "1")
        assert srv._should_write_out_before_release(roomy_state, reading=tight_reading, urgent=True) is True


# ---------------------------------------------------------------------------
# 5. one_copy_lease RAM accumulation: window overhang, boundary dedup,
#    honest held_nbytes budgeting, and evicted payload release
# ---------------------------------------------------------------------------


def _make_window_cache(max_size: int, tokens: int, *, heads: int = 2, dim: int = 8) -> WindowCache:
    wc = WindowCache(max_size=max_size)
    # Multi-token update leaves keys.shape[2] == max_size + chunk - 1 > max_size.
    first = mx.arange(1, 1 + max_size * heads * dim, dtype=mx.float32).reshape(1, heads, max_size, dim)
    second = mx.arange(
        1 + max_size * heads * dim,
        1 + tokens * heads * dim,
        dtype=mx.float32,
    ).reshape(1, heads, tokens - max_size, dim)
    wc.update_and_fetch(first, first * 2.0)
    wc.update_and_fetch(second, second * 2.0)
    mx.eval(wc.keys, wc.values)
    return wc


class TestOneCopyLeaseMemoryBudgeting:
    def test_trim_oversized_window_caches_preserves_exact_newest_window(self):
        wc = _make_window_cache(max_size=16, tokens=48)
        assert wc.keys.shape[2] == 47  # 16 - 1 + 32 overhang
        expected_k = np.array(wc.keys[:, :, -16:, :])
        expected_v = np.array(wc.values[:, :, -16:, :])

        freed = one_copy.trim_oversized_window_caches([wc])
        assert freed > 0
        assert wc.keys.shape[2] == 16
        assert wc.values.shape[2] == 16
        assert wc._idx == 16
        assert wc.offset == 48
        assert np.array_equal(np.array(wc.keys), expected_k)
        assert np.array_equal(np.array(wc.values), expected_v)

        # Idempotent once compacted.
        assert one_copy.trim_oversized_window_caches([wc]) == 0

    def test_prompt_lease_drops_redundant_prompt_len_minus_1_and_trims_overhang(self, monkeypatch):
        monkeypatch.delenv("MTPLX_ONE_COPY", raising=False)
        wc = _make_window_cache(max_size=16, tokens=48)
        assert wc.keys.shape[2] > 16
        snap_early = snapshot_untrimmable_cache([wc])
        snap_tail = snapshot_untrimmable_cache([wc])
        snap_pm1 = snapshot_untrimmable_cache([wc])
        inkling_rt = SimpleNamespace(one_copy_store=True)

        fields = one_copy.prompt_lease_fields(
            [wc],
            committed_mtp_cache=None,
            hidden=mx.ones((1, 1, 8)),
            prompt_len=48,
            boundaries=[(24, snap_early, None), (40, snap_tail, None), (47, snap_pm1, None)],
            runtime=inkling_rt,
        )
        # WindowCache overhang was compacted before banking.
        assert wc.keys.shape[2] == 16
        # Redundant prompt_len - 1 (47) was deduplicated since prompt_len (48) sits 1 token beside it
        # and earlier anchors (24, 40) already cover divergence.
        positions = [int(r[0]) for r in fields["gdn_boundaries"]]
        assert positions == [24, 40, 48]

    def test_short_prompt_heavy_boundaries_compacted_and_eviction_frees_gpu_arrays(self, monkeypatch):
        monkeypatch.delenv("MTPLX_ONE_COPY", raising=False)
        rt = SimpleNamespace(model_path="/tmp/test-inkling", mtp_enabled=False, one_copy_store=True)

        # Simulate heavy 180 MiB checkpoints without allocating 720 MiB in unit test RAM.
        fake_boundary_bytes = 180 * MIB
        orig_snapshot_nbytes = sb_mod._snapshot_nbytes

        def _scaled_snapshot_nbytes(snap: CacheSnapshot) -> int:
            raw = orig_snapshot_nbytes(snap)
            return fake_boundary_bytes if raw > 0 else 0

        monkeypatch.setattr(sb_mod, "_snapshot_nbytes", _scaled_snapshot_nbytes)

        bank = SessionBank(
            max_entries=16,
            max_bytes=2 * GIB,
            per_session_max_bytes=1 * GIB,
            idle_ttl_s=3600,
        )
        wc1 = _make_window_cache(max_size=16, tokens=48)
        boundaries = [
            (pos, snapshot_untrimmable_cache([wc1]), None)
            for pos in (16, 24, 36, 48)
        ]
        # Store short (< 8192) prompt lease with 4 heavy boundaries (4 x 180 MiB = 720 MiB).
        e1 = bank.put(
            runtime=rt,
            token_ids=list(range(48)),
            cache=[wc1],
            logits=mx.zeros((1, 16)),
            hidden=mx.ones((1, 1, 8)),
            keep_live_ref=True,
            session_id=None,  # anonymous session, like live X-Ray!
            gdn_boundaries=boundaries,
            snapshot_epoch=48,
        )
        assert e1 is not None
        assert e1.live_ref_only is True
        # Compacted from 4 heavy boundaries down to <= 2 on short prompt!
        assert len(e1.gdn_boundaries) <= 2
        assert int(e1.gdn_boundaries[-1][0]) == 48
        # _session_nbytes now honestly sums held_nbytes (NOT 0!) for anonymous leases too.
        assert bank._session_nbytes(None) == e1.held_nbytes
        assert bank._session_nbytes(None) > 0

        # Track references to e1's cache and boundary arrays so we prove eviction frees them.
        ref_wc1 = weakref.ref(wc1)
        ref_snap = weakref.ref(e1.gdn_boundaries[-1][1])
        del wc1, boundaries

        # Store 4 more distinct anonymous leases exceeding the 1 GiB per-session budget;
        # e1 must be evicted (budget respected!) and its GPU payload cleared immediately.
        for idx in range(1, 5):
            wc_i = _make_window_cache(max_size=16, tokens=48)
            b_i = [(24, snapshot_untrimmable_cache([wc_i]), None), (48, snapshot_untrimmable_cache([wc_i]), None)]
            bank.put(
                runtime=rt,
                token_ids=[idx * 1000 + t for t in range(48)],
                cache=[wc_i],
                logits=mx.zeros((1, 16)),
                hidden=mx.ones((1, 1, 8)),
                keep_live_ref=True,
                session_id=None,
                gdn_boundaries=b_i,
                snapshot_epoch=48,
            )

        assert bank.total_nbytes <= bank.per_session_max_bytes
        assert e1.cache_ref is None
        assert e1.gdn_boundaries == []
        assert e1.logits is None
        assert e1.hidden is None
        assert e1.held_nbytes == 0
        gc.collect()
        assert ref_wc1() is None
        assert ref_snap() is None

    def test_single_oversized_lease_is_never_self_evicted_while_shedding_boundaries(self, monkeypatch):
        monkeypatch.delenv("MTPLX_ONE_COPY", raising=False)
        rt = SimpleNamespace(model_path="/tmp/test-inkling", mtp_enabled=False, one_copy_store=True)

        fake_boundary_bytes = 200 * MIB
        orig_snapshot_nbytes = sb_mod._snapshot_nbytes
        monkeypatch.setattr(
            sb_mod,
            "_snapshot_nbytes",
            lambda snap: fake_boundary_bytes if orig_snapshot_nbytes(snap) > 0 else 0,
        )

        # Tiny 100 MiB budget: lease must shed down to 1 anchor AND still stay stored (not self-evicted).
        bank = SessionBank(
            max_entries=8,
            max_bytes=100 * MIB,
            per_session_max_bytes=100 * MIB,
            idle_ttl_s=3600,
        )
        wc = _make_window_cache(max_size=16, tokens=48)
        boundaries = [(pos, snapshot_untrimmable_cache([wc]), None) for pos in (20, 32, 48)]
        entry = bank.put(
            runtime=rt,
            token_ids=list(range(48)),
            cache=[wc],
            logits=mx.zeros((1, 16)),
            hidden=mx.ones((1, 1, 8)),
            keep_live_ref=True,
            session_id="s1",
            gdn_boundaries=boundaries,
            snapshot_epoch=48,
        )
        assert entry is not None
        assert bank.has_session_entries("s1")
        assert [int(r[0]) for r in entry.gdn_boundaries] == [48]


# ---------------------------------------------------------------------------
# 6. buffer_limits phase wiring via attention_phase
# ---------------------------------------------------------------------------


class TestBufferLimitsPhaseWiring:
    def test_attention_phase_drives_prefill_and_decode_buffer_limits(self, monkeypatch):
        monkeypatch.delenv(buffer_limits.ROLLBACK_ENV, raising=False)
        monkeypatch.delenv("MLX_MAX_MB_PER_BUFFER", raising=False)
        monkeypatch.delenv("MTPLX_MLX_COMMAND_BUFFER_MB", raising=False)

        calls: list[tuple[int, int]] = []
        current = {"ops": 64, "mb": 50}

        def fake_native_limits(ops: int, mb: int):
            calls.append((int(ops), int(mb)))
            if int(mb) > 0:
                current["mb"] = int(mb)
            return current["ops"], current["mb"], True

        monkeypatch.setattr(buffer_limits, "_native", lambda: fake_native_limits)
        buffer_limits.disable()

        try:
            rep = buffer_limits.enable("test")
            assert rep["lifted_outside_prefill"] is True
            assert rep["mlx_mb"] == 50
            assert buffer_limits._STATE["lifted"] is False

            # Prefill keeps MLX's bounded limit through exit (no eager lift on exit).
            with attention_phase("prefill"):
                assert buffer_limits._STATE["prefill_depth"] == 1
                assert buffer_limits._STATE["lifted"] is False
                assert current["mb"] == 50
            assert buffer_limits._STATE["prefill_depth"] == 0
            assert buffer_limits._STATE["lifted"] is False
            assert current["mb"] == 50

            # Decode lifts the limit to LIFTED_MB.
            with attention_phase("decode_verify"):
                assert buffer_limits._STATE["lifted"] is True
                assert current["mb"] == buffer_limits.LIFTED_MB

            # Next prefill restores MLX's bounded limit immediately.
            with attention_phase("prefill"):
                assert buffer_limits._STATE["lifted"] is False
                assert current["mb"] == 50

            # AR decode lifts again.
            with attention_phase("ar_decode"):
                assert buffer_limits._STATE["lifted"] is True
                assert current["mb"] == buffer_limits.LIFTED_MB
        finally:
            buffer_limits.disable()

        assert current["mb"] == 50
        assert buffer_limits.report()["lifted_outside_prefill"] is False

    def test_buffer_limits_respects_rollback_env(self, monkeypatch):
        monkeypatch.setenv(buffer_limits.ROLLBACK_ENV, "mlx")
        buffer_limits.disable()
        rep = buffer_limits.enable("test")
        assert rep["lifted_outside_prefill"] is False
        assert "rollback" in rep["reason"]


# ---------------------------------------------------------------------------
# 7. Round 1B P0-4 & P1-9 regression tests
# ---------------------------------------------------------------------------


class TestInFlightPersistenceProtectionAndGuaranteed507:
    def test_p0_4_memory_pressure_eviction_defers_payload_release_during_active_ssd_write(self):
        """P0-4: While an SSD persistence worker is actively encoding an entry,
        concurrent memory-pressure eviction (dynamic_ceiling / shrink_to_bytes)
        must NOT clear cache_snapshot / logits / gdn_boundaries until the writer
        finishes — and MUST release them immediately once the writer exits."""
        import threading

        entered_encode = threading.Event()
        allow_encode_finish = threading.Event()
        observed_during_write: dict[str, object] = {}

        class _SlowColdTier:
            def __init__(self):
                self.written = 0

            def put_entry(self, entry, *, capabilities=None, raise_on_yield=False):
                entered_encode.set()
                assert allow_encode_finish.wait(timeout=5.0)
                # Read the entry payload AFTER concurrent eviction ran!
                observed_during_write["has_snapshot"] = bool(entry.cache_snapshot.states)
                observed_during_write["has_logits"] = entry.logits is not None
                observed_during_write["has_boundaries"] = len(entry.gdn_boundaries) > 0
                self.written += 1
                return True

        worker_threads: list[threading.Thread] = []

        def _threaded_dispatch(fn):
            from concurrent.futures import Future

            fut: Future = Future()

            def _run():
                try:
                    fut.set_result(fn())
                except BaseException as exc:
                    fut.set_exception(exc)

            t = threading.Thread(target=_run, daemon=True)
            worker_threads.append(t)
            t.start()
            return fut

        cold = _SlowColdTier()
        bank = SessionBank(
            max_entries=8,
            max_bytes=2 * GIB,
            per_session_max_bytes=2 * GIB,
            idle_ttl_s=3600,
            cold_tier=cold,
        )
        bank.cold_enqueue_dispatch = _threaded_dispatch
        bank.cold_enqueue_cancel = lambda _key: 0

        rt = SimpleNamespace(model_path="/tmp/test-p04", mtp_enabled=False, one_copy_store=False)
        wc = _make_window_cache(max_size=16, tokens=24)
        boundaries = [(24, snapshot_untrimmable_cache([wc]), None)]
        entry = bank.put(
            runtime=rt,
            token_ids=list(range(24)),
            cache=[wc],
            logits=mx.zeros((1, 16)),
            hidden=mx.ones((1, 1, 8)),
            keep_live_ref=False,
            session_id="ssd-race",
            gdn_boundaries=boundaries,
            snapshot_epoch=24,
        )
        assert entry is not None
        # Wait until the worker has transitioned queued -> actively writing.
        assert entered_encode.wait(timeout=5.0)
        assert bank._persistence_active_for(entry) is True
        assert bank._persistence_pending_for(entry) is True

        # Concurrently trigger memory-pressure eviction (same call as openai.py:26960).
        evicted = bank.shrink_to_bytes(0, reason="dynamic_ceiling", protect_active=False)
        assert evicted == 1
        assert entry.token_ids not in bank._entries
        # Payload MUST still be intact while writer is mid-encode!
        assert bool(entry.cache_snapshot.states)
        assert entry.logits is not None
        assert len(entry.gdn_boundaries) == 1

        # Let the SSD encoder finish reading and writing.
        allow_encode_finish.set()
        assert bank.flush_persistence(timeout_s=5.0) is True
        for t in worker_threads:
            t.join(timeout=5.0)

        # Encoder saw 100% intact payload, AND deferred release cleared it right after!
        assert cold.written == 1
        assert observed_during_write == {
            "has_snapshot": True,
            "has_logits": True,
            "has_boundaries": True,
        }
        assert entry.cache_snapshot.states == ()
        assert entry.logits is None
        assert entry.hidden is None
        assert entry.gdn_boundaries == []
        assert bank._persistence_active_for(entry) is False

    def test_p1_9_guaranteed_507_does_not_evict_warm_restore_source(self, monkeypatch):
        """P1-9: With SSD caching off, Step 11 must verify that releasing the warm
        restore source actually lets the cold-prefill request clear the refusal floor;
        if 507 is still guaranteed, keep the warm restore source intact."""
        from pathlib import Path

        from mtplx.engine_session import EngineSessionManager
        from mtplx.session_bank import SessionBankEntry

        monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
        monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL_LAYOUT", "auto")
        monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "auto")
        monkeypatch.setattr(srv, "_record_guard_event", lambda _s, _p: None)

        bank = SessionBank(max_entries=16, max_bytes=32 * GIB, per_session_max_bytes=16 * GIB)
        manager = EngineSessionManager(bank=bank)
        shared = tuple(range(1_024))
        old_tokens = shared + tuple(range(100_000, 213_000))
        old_entry = SessionBankEntry(
            token_ids=old_tokens,
            token_hash="p19-old",
            cache_snapshot=CacheSnapshot(states=(), meta_states=()),
            logits=None,
            hidden=None,
            model_path="/tmp/test-p19",
            mtp_enabled=True,
            hidden_variant="post_norm",
            nbytes=3 * GIB,
            session_id="warm-session",
            live_ref_only=True,
            cache_ref=object(),
            oversized_nbytes=3 * GIB,
            lease_pinned_nbytes=3 * GIB,
        )
        bank._entries[old_tokens] = old_entry
        bank._touch_session("warm-session")

        # Bank reports 3 GiB held by warm-session; even after freeing all 3 GiB,
        # base 94 GiB + cold growth (~5.5 GiB) = 99.5 GiB > 96 GiB limit -> guaranteed 507!
        monkeypatch.setattr(
            bank,
            "restore_plan",
            lambda probe_ids, **_kw: {
                "reuse_tokens": len(shared),
                "mode": "near_prefix",
                "source": old_entry,
                "keys": {old_tokens},
            },
        )
        base_bytes = 94 * GIB

        def _live_stats():
            return {
                "ok": True,
                "active_memory_bytes": base_bytes + int(bank.total_nbytes),
                "cache_memory_bytes": 0,
            }

        monkeypatch.setattr(srv, "_mlx_memory_stats_live", _live_stats)
        monkeypatch.setattr(srv, "_release_allocator_pool", lambda: {"pool_bytes": 0})
        monkeypatch.setattr(srv, "phys_footprint_bytes", lambda *a, **k: 0)
        monkeypatch.setattr(srv, "_read_system_memory", lambda: None)

        plan = mp.plan_memory(
            total_ram_bytes=128 * GIB,
            model_weights_bytes=77 * GIB,
            kv_bytes_per_token=32_768,
            model_max_context=262_144,
        )
        state = SimpleNamespace(
            runtime=SimpleNamespace(model_path=Path("models/example"), mtp_enabled=True),
            metal_memory_caps={"memory_limit_bytes": 96 * GIB},
            memory_plan=plan,
            allow_swap=False,
            sessions=manager,
            dashboard=SimpleNamespace(),
            lock=None,
        )

        # Prompt has 74K tokens -> extra_cold_growth (~32 MiB) << 3 GiB evictable,
        # YET cold growth (~5.5 GiB) + base (94 GiB) = 99.5 GiB > 96 GiB (guaranteed 507!).
        receipt = srv._prefill_admission_shed(
            state,
            prompt_ids=list(shared) + list(range(500_000, 573_000)),
            session_bank=bank,
            session_id="new-session",
        )
        assert receipt is not None
        assert receipt["refused"] is True
        assert "restore_source_before_refusal" not in receipt["reclamation_steps"]
        assert old_tokens in bank._entries, "guaranteed 507 must NOT evict the warm restore source!"

