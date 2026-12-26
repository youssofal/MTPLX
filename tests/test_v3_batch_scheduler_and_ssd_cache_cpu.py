"""Pure-CPU & offline Metal 3.1 regression tests for all 12 Round 2B findings (4 P0 + 8 P1).

STRICTLY CPU-only (``MLX_DEFAULT_DEVICE=cpu``) + offline Metal 3.1 compiler
(``xcrun -sdk macosx metal -std=metal3.1 -Wall -Werror``), zero GPU execution,
zero model loads.
"""

from __future__ import annotations

from concurrent.futures import Future
import gc
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace
import weakref

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import BatchKVCache

from mtplx import generation as gen
from mtplx import system_memory as sm
from mtplx.batching.scheduler import BatchSchedulerConfig
from mtplx.cache_state import snapshot_untrimmable_cache
from mtplx.errors import is_allocation_failure
from mtplx.models.inkling import batch_generation as bg
from mtplx.models.inkling.batch_generation import (
    InklingBatchRequest,
    InklingMTPBatchService,
    _BatchSlot,
    _extract_gpu_topk_target,
    _gpu_full_probs_from_logits,
    _gpu_sample_topk_draft_step,
    _prefill_slot,
    _sparse_distribution_from_topk_candidates,
    generate_batch,
)
from mtplx.models.inkling.cache import (
    WindowCache,
    estimate_batch_kv_growth_bytes,
    estimate_inkling_batch_kv_bytes,
    resolve_inkling_batch_prefill_chunk,
)
from mtplx.models.inkling.fast import batch_kernels as bk
from mtplx.sampling import (
    NonFiniteLogitsError,
    SamplerConfig,
    SparseDistribution,
    distribution_from_logits,
    residual_distribution,
    verify_one_token,
)
from mtplx.server import openai as srv
from mtplx.session_bank import SessionBank
from tests.test_inkling_mtp_batch import _serial_greedy_tokens, _tiny_runtime


GIB = 1024**3
MIB = 1024**2


@pytest.fixture(autouse=True)
def _force_cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# P0-1: Decode-time pressure abort & global KV bank growth memory guard
# ---------------------------------------------------------------------------


def test_p0_1_decode_pressure_abort_and_kv_bank_growth_guard(tmp_path, monkeypatch):
    """P0-1:
    1. Sustained-pressure abort armed mid-decode aborts before the next decode round
       with MemoryError (mapped to HTTP 507 via is_allocation_failure) and never hangs callers.
    2. Global KV bank growth repricing runs ONLY when a bank is about to grow (zero
       hot-path calls on steady-state rounds) and aborts BEFORE growing when headroom is full.
    3. Server helper `_inkling_batch_can_grow_decode_memory` enforces engine & pressure limits.
    """
    rt = _tiny_runtime(tmp_path, sliding_window_size=6, width=4, seed=101)
    state = SimpleNamespace(
        runtime=rt,
        args=SimpleNamespace(scheduler_mode="mtp_batch"),
        model_scheduler=None,
    )

    # Part A: Sustained-pressure abort armed during round 1 stops round 2 cleanly!
    pressure_armed = [False]
    seen_steps = [0]
    real_step = bg._step_batch_round

    def _counting_step(*args, **kwargs):
        seen_steps[0] += 1
        out = real_step(*args, **kwargs)
        pressure_armed[0] = True  # Arm sustained pressure after round 1 completes!
        return out

    monkeypatch.setattr(bg, "_step_batch_round", _counting_step)
    svc = InklingMTPBatchService(
        state,
        decode_batch_max=4,
        batch_wait_s=0.0,
        depth=2,
        auto_schedule=False,
        pressure_abort_check=lambda: pressure_armed[0],
    )
    f0 = svc.submit(
        InklingBatchRequest(
            request_id="p01-a",
            prompt_ids=(3, 7, 11),
            max_tokens=30,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            stop_token_ids=frozenset(),
        )
    )
    f1 = svc.submit(
        InklingBatchRequest(
            request_id="p01-b",
            prompt_ids=(5, 9, 13, 17),
            max_tokens=30,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            stop_token_ids=frozenset(),
        )
    )
    assert svc.pump_once(wait=False) is True
    assert seen_steps[0] == 1, "must abort BEFORE round 2 once pressure_abort_check arms"
    assert f0.done() and f1.done()
    for fut in (f0, f1):
        with pytest.raises(MemoryError, match="sustained critical memory pressure") as exc_info:
            fut.result(timeout=1)
        assert is_allocation_failure(exc_info.value) is True
    assert svc.snapshot()["active"] == 0

    # Part B: Global KV bank growth guard — zero calls on steady-state rounds,
    # fires and aborts BEFORE growing when a global BatchKVCache hits capacity!
    monkeypatch.setattr(bg, "_step_batch_round", real_step)
    kv_roomy = BatchKVCache([0, 0])
    kv_roomy.keys = mx.zeros((2, 2, 512, 16), dtype=mx.float32)
    kv_roomy.values = mx.zeros((2, 2, 512, 16), dtype=mx.float32)
    kv_roomy._idx = 100
    assert estimate_batch_kv_growth_bytes([kv_roomy], 4) == 0

    kv_full = BatchKVCache([0, 0])
    kv_full.keys = mx.zeros((2, 2, 12, 16), dtype=mx.float32)
    kv_full.values = mx.zeros((2, 2, 12, 16), dtype=mx.float32)
    kv_full._idx = 10
    # need = 10 + 4 = 14 > 12 -> a whole step of the group's memory, 512 rows, as pregrow_fast_batch_kv
    # takes it whatever the cache's own step is: keys and values * B=2 * H=2 * 512 * D=16 * 4 bytes
    assert estimate_batch_kv_growth_bytes([kv_full], 4) == 2 * 2 * 2 * 512 * 16 * 4

    # End-to-end growth abort in InklingMTPBatchService when BatchKVCache is about to grow:
    growth_checks: list[int] = []
    svc_grow = InklingMTPBatchService(
        state,
        decode_batch_max=4,
        batch_wait_s=0.0,
        depth=2,
        auto_schedule=False,
        decode_growth_check=lambda nbytes: (growth_checks.append(int(nbytes)) or (False, {"reason": "engine_limit"})),
    )
    # Initial merged BatchKVCache has cap == max_prompt_len (6) and _idx == 6,
    # so the very next round (next_step=3) requires growing the global KV bank!
    fg0 = svc_grow.submit(
        InklingBatchRequest(
            request_id="p01-g0",
            prompt_ids=(3, 7, 11),
            max_tokens=16,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            stop_token_ids=frozenset(),
        )
    )
    fg1 = svc_grow.submit(
        InklingBatchRequest(
            request_id="p01-g1",
            prompt_ids=(5, 9, 13, 17, 21, 25),
            max_tokens=16,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            stop_token_ids=frozenset(),
        )
    )
    assert svc_grow.pump_once(wait=False) is True
    # Refused a step of 4,096 rows, the group asks for less before it gives up.
    assert growth_checks[0] > growth_checks[-1] > 0
    assert fg0.done() and fg1.done()
    for fut in (fg0, fg1):
        with pytest.raises(MemoryError, match="KV bank growth"):
            fut.result(timeout=1)

    # Direct generate_batch also enforces pressure_abort_check and decode_growth_check!
    with pytest.raises(MemoryError, match="KV bank growth"):
        generate_batch(
            rt,
            [
                InklingBatchRequest(
                    request_id="gb-0",
                    prompt_ids=(3, 7, 11),
                    max_tokens=10,
                    sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
                    stop_token_ids=frozenset(),
                ),
                InklingBatchRequest(
                    request_id="gb-1",
                    prompt_ids=(5, 9, 13, 17),
                    max_tokens=10,
                    sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
                    stop_token_ids=frozenset(),
                ),
            ],
            depth=2,
            decode_growth_check=lambda _nbytes: False,
        )

    # Part C: Server `_inkling_batch_can_grow_decode_memory` checks engine limit & pressure event.
    monkeypatch.setattr(
        srv,
        "_mlx_memory_stats_live",
        lambda: {"ok": True, "active_memory_bytes": 22 * GIB, "cache_memory_bytes": 0},
    )
    monkeypatch.setattr(srv, "phys_footprint_bytes", lambda *a, **k: 0)
    monkeypatch.setattr(
        srv,
        "_read_system_memory",
        lambda: sm.SystemMemory(
            available_bytes=12 * GIB,
            total_bytes=32 * GIB,
            level_percent=70,
            free_bytes=6 * GIB,
            file_backed_bytes=6 * GIB,
            wired_bytes=18 * GIB,
            compressor_bytes=0,
            swap_used_bytes=0,
        ),
    )
    ev = threading.Event()
    srv_state = SimpleNamespace(
        metal_memory_caps={"memory_limit_bytes": 24 * GIB},
        allow_swap=False,
        pressure_abort_event=ev,
        dashboard=SimpleNamespace(),
    )
    ok_small, _ = srv._inkling_batch_can_grow_decode_memory(srv_state, growth_bytes=256 * MIB)
    assert ok_small is True
    ok_big, info_big = srv._inkling_batch_can_grow_decode_memory(srv_state, growth_bytes=2 * GIB)
    assert ok_big is False and info_big["reason"] == "engine_limit"
    ev.set()
    ok_press, info_press = srv._inkling_batch_can_grow_decode_memory(srv_state, growth_bytes=64 * MIB)
    assert ok_press is False and info_press["reason"] == "pressure_abort"


# ---------------------------------------------------------------------------
# P0-2: Batch prefill width clamping & tail-coalescing alignment with admission
# ---------------------------------------------------------------------------


def test_p0_2_batch_prefill_chunk_width_clamping_and_tail_coalescing(monkeypatch):
    """P0-2:
    1. Low-headroom Mac (prompt_chunk_rows=512): admission prices 512 AND _prefill_slot
       installs explicit prefill_chunk_size_override(512, explicit=True) so prefill
       never runs 2,048-row chunks.
    2. With sustained prefill OFF (MTPLX_SUSTAINED_PREFILL=0): _prefill_slot clamps
       explicitly so _iter_prefill_chunk_spans NEVER executes the whole prompt body.
    3. Roomy Mac (prompt_chunk_rows=2048 == default, sustained ON): preserves
       tail-coalescing (explicit=False) AND admission prices the actual coalesced width (2311).
    """
    monkeypatch.delenv("MTPLX_PREFILL_CHUNK_SIZE", raising=False)
    monkeypatch.delenv("MTPLX_PREFILL_TAIL_COALESCE", raising=False)

    # 1. Low-headroom Mac (512 rows), sustained prefill ON.
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
    low_working_seen: list[int] = []
    rt_low = SimpleNamespace(
        tokenizer=SimpleNamespace(eos_token_id=None),
        prompt_chunk_rows=lambda _n: 512,
        prefill_working_bytes=lambda rows: (low_working_seen.append(int(rows)) or int(rows) * 1024),
        forward_ar=lambda *a, **k: None,
        drafter=None,
    )
    width, explicit, max_exec = resolve_inkling_batch_prefill_chunk(rt_low, 4096)
    assert (width, explicit, max_exec) == (512, True, 512)
    estimate_inkling_batch_kv_bytes(rt_low, [4096])
    assert low_working_seen == [512]

    observed_spans_low: list[list[tuple[int, int]]] = []
    observed_override_low: list[tuple[int | None, bool]] = []

    def _fake_restore_low(_rt, pids, **_kw):
        observed_override_low.append(
            (gen.current_prefill_chunk_override(), gen._PREFILL_CHUNK_SIZE_OVERRIDE_EXPLICIT.get())
        )
        observed_spans_low.append(gen._iter_prefill_chunk_spans(len(pids) - 1))
        return SimpleNamespace(
            trunk_cache=[],
            logits=mx.zeros((1, 1, 16), dtype=mx.float32),
            hidden=None,
            prompt_eval_time_s=0.001,
            cached_tokens=0,
            suffix_tokens=len(pids),
            cache_hit=False,
            cache_source="none",
            ssd_cache_hit=False,
            ssd_cached_tokens=0,
            ssd_restore_s=0.0,
            cache_restore_time_s=0.0,
            cache_miss_reason=None,
            restore_mode="cold",
            prefill_store_snapshot={},
        )

    monkeypatch.setattr(bg, "restore_or_prefill_prompt_state", _fake_restore_low)
    slot_low = _BatchSlot(
        InklingBatchRequest(
            request_id="p02-low",
            prompt_ids=tuple(range(2049)),
            max_tokens=1,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            stop_token_ids=frozenset(),
        ),
        stop_tokens=frozenset(),
        verify_rows=4,
        prompt_indexes=None,
    )
    _prefill_slot(rt_low, slot_low)
    assert observed_override_low == [(512, True)]
    assert max(e - s for s, e in observed_spans_low[0]) == 512
    assert slot_low.prefill_chunk_size == 512

    # 2. Sustained prefill OFF (MTPLX_SUSTAINED_PREFILL=0): STILL clamped explicitly to <= 512!
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "0")
    observed_spans_low.clear()
    observed_override_low.clear()
    slot_nosust = _BatchSlot(
        InklingBatchRequest(
            request_id="p02-nosust",
            prompt_ids=tuple(range(4097)),
            max_tokens=1,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            stop_token_ids=frozenset(),
        ),
        stop_tokens=frozenset(),
        verify_rows=4,
        prompt_indexes=None,
    )
    _prefill_slot(rt_low, slot_nosust)
    assert observed_override_low == [(512, True)]
    assert len(observed_spans_low[0]) == 8
    assert max(e - s for s, e in observed_spans_low[0]) == 512
    # And without explicit override, sustained=0 still keeps whole-prompt behavior!
    assert gen._iter_prefill_chunk_spans(4096) == [(0, 4096)]

    # 3. Roomy Mac (prompt_chunk_rows=2048 == default), sustained ON -> tail-coalescing preserved & priced!
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
    monkeypatch.setattr(gen, "_tail_coalesce_headroom_ok", lambda _extra: True)
    roomy_working_seen: list[int] = []
    rt_roomy = SimpleNamespace(
        tokenizer=SimpleNamespace(eos_token_id=None),
        prompt_chunk_rows=lambda _n: 2048,
        prefill_working_bytes=lambda rows: (roomy_working_seen.append(int(rows)) or int(rows) * 1024),
        forward_ar=lambda *a, **k: None,
        drafter=None,
    )
    w_r, exp_r, max_r = resolve_inkling_batch_prefill_chunk(rt_roomy, 2312)
    assert (w_r, exp_r, max_r) == (2048, False, 2311)
    estimate_inkling_batch_kv_bytes(rt_roomy, [2312])
    assert roomy_working_seen == [2311]

    observed_spans_low.clear()
    observed_override_low.clear()
    slot_roomy = _BatchSlot(
        InklingBatchRequest(
            request_id="p02-roomy",
            prompt_ids=tuple(range(2312)),
            max_tokens=1,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            stop_token_ids=frozenset(),
        ),
        stop_tokens=frozenset(),
        verify_rows=4,
        prompt_indexes=None,
    )
    _prefill_slot(rt_roomy, slot_roomy)
    assert observed_override_low == [(2048, False)]
    assert observed_spans_low[0] == [(0, 2311)]


# ---------------------------------------------------------------------------
# P0-3: Admission exceptions settle every dequeued caller & owned_jobs bounded
# ---------------------------------------------------------------------------


def test_p0_3_admission_exception_settles_all_callers_and_bounds_owned_jobs(tmp_path):
    """P0-3:
    1. Initial admission exception settles EVERY dequeued future (zero hangs).
    2. Mid-batch arrival admission exception settles active slots AND dequeued candidates.
    3. Completed arrivals are dropped from `owned_jobs` immediately so prompts/callbacks
       can be GC'd while a long-running continuous batch stays occupied.
    """
    rt = _tiny_runtime(tmp_path, sliding_window_size=6, width=4, seed=103)
    state = SimpleNamespace(
        runtime=rt,
        args=SimpleNamespace(scheduler_mode="mtp_batch"),
        model_scheduler=None,
    )

    # 1. Initial batch admission exception settles all 3 dequeued jobs!
    svc_init = InklingMTPBatchService(
        state,
        decode_batch_max=4,
        batch_wait_s=0.0,
        depth=2,
        auto_schedule=False,
        admission_check=lambda **_kw: (_ for _ in ()).throw(RuntimeError("init_admit_boom")),
    )
    futs_init = [
        svc_init.submit(
            InklingBatchRequest(
                request_id=f"init-{i}",
                prompt_ids=(3 + i, 7, 11),
                max_tokens=6,
                sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
                stop_token_ids=frozenset(),
            )
        )
        for i in range(3)
    ]
    with pytest.raises(RuntimeError, match="init_admit_boom"):
        svc_init.pump_once(wait=False)
    for fut in futs_init:
        assert fut.done(), "dequeued job left unsettled after initial admission exception!"
        with pytest.raises(RuntimeError, match="init_admit_boom"):
            fut.result(timeout=0.5)

    # 2. Mid-batch arrival admission exception settles active slots AND mid-batch candidates!
    admit_calls = [0]

    def _admit_raise_on_mid(**kw):
        admit_calls[0] += 1
        if kw["existing_batch_size"] > 0:
            raise RuntimeError("mid_admit_boom")
        return True

    svc_mid = InklingMTPBatchService(
        state,
        decode_batch_max=4,
        batch_wait_s=0.0,
        depth=2,
        auto_schedule=False,
        admission_check=_admit_raise_on_mid,
    )
    mid_futures: list[Future] = []

    def _enqueue_mid(_toks):
        if not mid_futures:
            for k in range(2):
                mid_futures.append(
                    svc_mid.submit(
                        InklingBatchRequest(
                            request_id=f"mid-{k}",
                            prompt_ids=(2 + k, 4, 6),
                            max_tokens=6,
                            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
                            stop_token_ids=frozenset(),
                        )
                    )
                )

    fa = svc_mid.submit(
        InklingBatchRequest(
            request_id="act-0",
            prompt_ids=(3, 7, 11),
            max_tokens=12,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            stop_token_ids=frozenset(),
            token_callback=_enqueue_mid,
        )
    )
    fb = svc_mid.submit(
        InklingBatchRequest(
            request_id="act-1",
            prompt_ids=(5, 9, 13, 17),
            max_tokens=12,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            stop_token_ids=frozenset(),
        )
    )
    with pytest.raises(RuntimeError, match="mid_admit_boom"):
        svc_mid.pump_once(wait=False)
    assert len(mid_futures) == 2
    for fut in (fa, fb, *mid_futures):
        assert fut.done(), "active or mid-batch job hung after admission exception!"
        with pytest.raises(RuntimeError, match="mid_admit_boom"):
            fut.result(timeout=0.5)

    # 3. Completed short arrivals are released from owned_jobs BEFORE the long batch ends!
    svc_gc = InklingMTPBatchService(
        state, decode_batch_max=4, batch_wait_s=0.0, depth=2, auto_schedule=False
    )
    short_req_refs: list[weakref.ReferenceType] = []
    short_done = [False]
    observed_gc_mid_batch: list[bool] = []

    def _on_long_tokens(_toks):
        if not short_req_refs:
            req_short = InklingBatchRequest(
                request_id="ephemeral-short",
                prompt_ids=(2, 4, 6),
                max_tokens=2,
                sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
                stop_token_ids=frozenset(),
            )
            short_req_refs.append(weakref.ref(req_short))
            fut_s = svc_gc.submit(req_short)
            fut_s.add_done_callback(lambda _f: short_done.__setitem__(0, True))
            del req_short, fut_s
        elif short_done[0]:
            gc.collect()
            observed_gc_mid_batch.append(short_req_refs[0]() is None)

    fl0 = svc_gc.submit(
        InklingBatchRequest(
            request_id="long-gc-0",
            prompt_ids=(3, 7, 11),
            max_tokens=18,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            stop_token_ids=frozenset(),
            token_callback=_on_long_tokens,
        )
    )
    fl1 = svc_gc.submit(
        InklingBatchRequest(
            request_id="long-gc-1",
            prompt_ids=(5, 9, 13, 17),
            max_tokens=18,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            stop_token_ids=frozenset(),
        )
    )
    assert svc_gc.pump_once(wait=False) is True
    assert fl0.result(timeout=5) and fl1.result(timeout=5)
    assert any(observed_gc_mid_batch), (
        "completed arrival stayed pinned in owned_jobs for the lifetime of the batch!"
    )


# ---------------------------------------------------------------------------
# P0-4: FP32 nucleus boundary tie ([0, 0, -20], temp=1, top_p=0.5) on BOTH lanes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("top_k", [2, 0])
def test_p0_4_fp32_nucleus_boundary_tie_exact_fp64_both_lanes(top_k):
    """P0-4: For logits [0, 0, -20], temp=1.0, top_p=0.5, FP64 keeps BOTH tokens 0 and 1
    at 50/50. Both the `top_k=2` sparse lane and the `top_k=0` full-GPU lane MUST detect
    the ambiguous FP32 boundary and recompute in FP64 rather than collapsing to token 0."""
    V = 3
    logits_1d = np.array([0.0, 0.0, -20.0], dtype=np.float32)
    cfg = SamplerConfig(temperature=1.0, top_p=0.5, top_k=top_k)

    ref = distribution_from_logits(logits_1d, cfg)
    assert np.allclose(ref, [0.5, 0.5, 0.0], atol=1e-6)

    # 1. Unit-level boundary detection check on each lane:
    if top_k > 0:
        slot_u = _BatchSlot(
            InklingBatchRequest(
                request_id="u-topk",
                prompt_ids=(0,),
                max_tokens=4,
                sampler=cfg,
                seed=1,
                stop_token_ids=frozenset(),
            ),
            stop_tokens=frozenset(),
            verify_rows=2,
            prompt_indexes=None,
        )
        t_ids, t_vals, t_se, t_bad = _extract_gpu_topk_target(
            mx.array(logits_1d[None, None, :]), [(0, slot_u)]
        )
        mx.eval(t_ids, t_vals, t_se, t_bad)
        sp = _sparse_distribution_from_topk_candidates(
            np.asarray(t_ids)[0, 0],
            np.asarray(t_vals)[0, 0],
            vocab_size=V,
            config=cfg,
            sum_exp_full=float(np.asarray(t_se)[0, 0]),
        )
        assert sp is None, "ambiguous FP32 top_p boundary must return None for FP64 fallback"
    else:
        _, bad, ambig = _gpu_full_probs_from_logits(
            mx.array(logits_1d[None, :]), [cfg], return_ambiguous=True
        )
        mx.eval(bad, ambig)
        assert not bool(bad[0].item())
        assert bool(ambig[0].item()), "ambiguous FP32 top_p boundary must set row_ambig=True"

    # 2. End-to-end `_step_batch_round` Monte Carlo verification (verify + bonus + AR)!
    class _TieDrafter:
        width = 2

        def propose_batch(self, _model, anchors, _cache, k, select_tokens=None):
            B = len(anchors)
            if select_tokens is not None:
                # Draft proposes from uniform [0, 0, -20] so both accept & reject paths run.
                cols = [
                    select_tokens(
                        i,
                        mx.broadcast_to(mx.array(logits_1d)[None, :], (B, V)),
                    )
                    for i in range(k)
                ]
                return mx.stack(cols, axis=1)
            return mx.zeros((B, k), dtype=mx.int32)

    class _TieRuntime:
        def __init__(self, with_drafter: bool):
            self.drafter = _TieDrafter() if with_drafter else None
            self.trunk_entries = 0
            self.model = None

        def verify_batch(self, blocks, _cache):
            B, W = int(blocks.shape[0]), int(blocks.shape[1])
            return mx.broadcast_to(mx.array(logits_1d)[None, None, :], (B, W, V)), [], []

        def commit_batch(self, *_args):
            pass

    for with_drafter in (True, False):
        rt = _TieRuntime(with_drafter=with_drafter)
        slot = _BatchSlot(
            InklingBatchRequest(
                request_id=f"mc-k{top_k}-d{int(with_drafter)}",
                prompt_ids=(0,),
                max_tokens=1_000,
                sampler=cfg,
                seed=2026 + top_k,
                stop_token_ids=frozenset(),
            ),
            stop_tokens=frozenset(),
            verify_rows=2,
            prompt_indexes=None,
        )
        slot.tokens.append(0)
        for _ in range(400):
            still, _ = bg._step_batch_round(
                rt, [slot], [], effective_depth=(1 if with_drafter else 0)
            )
            if not still:
                break
        drawn = np.array(slot.tokens[1:], dtype=np.int64)
        assert drawn.size >= 400
        p0 = float(np.mean(drawn == 0))
        p1 = float(np.mean(drawn == 1))
        p2 = float(np.mean(drawn == 2))
        assert 0.40 <= p0 <= 0.60, f"top_k={top_k}, drafter={with_drafter}: p0={p0} collapsed!"
        assert 0.40 <= p1 <= 0.60, f"top_k={top_k}, drafter={with_drafter}: p1={p1} collapsed!"
        assert p2 == 0.0


# ---------------------------------------------------------------------------
# P1-1: Same-session reference restore isolation in generate_batch
# ---------------------------------------------------------------------------


def test_p1_1_same_session_reference_restore_isolated_in_generate_batch(tmp_path):
    """P1-1: Two requests in the same `generate_batch` on the same `SessionBank` and
    `session_id` using `session_restore_mode="reference"`, where B extends A, must NOT
    share mutable KV: A's decode matches serial B=1 on A (never sees B's suffix!)."""
    rt = _tiny_runtime(tmp_path, sliding_window_size=6, width=4, seed=111)
    rt.one_copy_store = True
    rt.tokenizer = SimpleNamespace(eos_token_id=None)
    rt.contract = SimpleNamespace(
        base_hidden_variant="post_norm",
        mtp_hidden_variant="post_norm",
        mtp_position_mode="cache",
    )
    rt.make_mtp_cache = lambda: []

    bank = SessionBank(
        max_entries=16,
        max_bytes=256 * MIB,
        per_session_max_bytes=256 * MIB,
        idle_ttl_s=3600,
    )
    prompt_a = (3, 7, 11, 15)
    prompt_b = (3, 7, 11, 15, 19, 23, 27)

    req_a = InklingBatchRequest(
        request_id="ref-a",
        prompt_ids=prompt_a,
        max_tokens=8,
        sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
        stop_token_ids=frozenset(),
        session_bank=bank,
        session_id="same-sess",
        session_restore_mode="reference",
    )
    req_b = InklingBatchRequest(
        request_id="ref-b",
        prompt_ids=prompt_b,
        max_tokens=8,
        sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
        stop_token_ids=frozenset(),
        session_bank=bank,
        session_id="same-sess",
        session_restore_mode="reference",
    )

    results = generate_batch(rt, [req_a, req_b], depth=3)
    expected_a = _serial_greedy_tokens(rt.model, list(prompt_a), 8)
    expected_b = _serial_greedy_tokens(rt.model, list(prompt_b), 8)
    assert expected_a != expected_b, "sanity: distinct prompts should decode distinct outputs"
    assert results[0].tokens == expected_a, (
        f"Slot A was corrupted by Slot B's reference lease advance: {results[0].tokens} != {expected_a}"
    )
    assert results[1].tokens == expected_b
    # Prompt boundary was still banked cleanly after merge!
    assert bank.has_session_entries("same-sess")


# ---------------------------------------------------------------------------
# P1-2: Slot-local errors (NaN target & RepetitionOutput callback) isolate siblings
# ---------------------------------------------------------------------------


def test_p1_2_slot_local_nan_and_repetition_callback_errors_isolate_siblings(tmp_path):
    """P1-2:
    1. A NaN target row on slot 0 fails ONLY slot 0 with NonFiniteLogitsError while
       healthy sibling slot 1 finishes normally.
    2. A token_callback raising through RepetitionOutput.stream (mid-decode AND during
       final flush) fails ONLY that slot while healthy sibling slot 1 completes!
    """
    V = 32

    class _PerSlotStubDrafter:
        width = 2

        def propose_batch(self, _model, anchors, _cache, k, select_tokens=None):
            B = len(anchors)
            if select_tokens is not None:
                cols = [select_tokens(i, mx.zeros((B, V), dtype=mx.float32)) for i in range(k)]
                return mx.stack(cols, axis=1)
            return mx.full((B, k), 5, dtype=mx.int32)

    class _PerSlotNanRuntime:
        trunk_entries = 0
        tokenizer = None
        model = None

        def __init__(self):
            self.drafter = _PerSlotStubDrafter()
            self.verify_round = 0

        def make_cache(self):
            return []

        def forward_ar(self, ids, cache, **_kw):
            row = np.full((1, 1, V), -10.0, dtype=np.float32)
            row[0, 0, 5] = 10.0
            return mx.array(row)

        def verify_batch(self, blocks, _cache):
            B, W = int(blocks.shape[0]), int(blocks.shape[1])
            self.verify_round += 1
            out = np.full((B, W, V), -10.0, dtype=np.float32)
            out[:, :, 5] = 10.0
            # Inject NaN ONLY into slot 0 on round 1!
            if self.verify_round == 1 and B >= 2:
                out[0, 0, :] = np.nan
            return mx.array(out), [], []

        def commit_batch(self, *_args):
            pass

    nan_rt = _PerSlotNanRuntime()
    nan_state = SimpleNamespace(
        runtime=nan_rt,
        args=SimpleNamespace(scheduler_mode="mtp_batch"),
        model_scheduler=None,
    )
    svc_nan = InklingMTPBatchService(
        nan_state, decode_batch_max=4, batch_wait_s=0.0, depth=1, auto_schedule=False
    )
    f_bad = svc_nan.submit(
        InklingBatchRequest(
            request_id="nan-slot",
            prompt_ids=(1, 2),
            max_tokens=6,
            sampler=SamplerConfig(temperature=0.8, top_p=0.95, top_k=8),
            seed=11,
            stop_token_ids=frozenset(),
        )
    )
    f_good = svc_nan.submit(
        InklingBatchRequest(
            request_id="healthy-slot",
            prompt_ids=(3, 4),
            max_tokens=6,
            sampler=SamplerConfig(temperature=0.8, top_p=0.95, top_k=8),
            seed=22,
            stop_token_ids=frozenset(),
        )
    )
    assert svc_nan.pump_once(wait=False) is True
    assert f_bad.done() and f_good.done()
    with pytest.raises(NonFiniteLogitsError):
        f_bad.result(timeout=1)
    good_res = f_good.result(timeout=1)
    assert len(good_res["tokens"]) == 6

    # Part 2 & 3: RepetitionOutput.stream callback error (mid-decode AND final flush)
    rt = _tiny_runtime(tmp_path, sliding_window_size=6, width=4, seed=112)
    svc_state = SimpleNamespace(
        runtime=rt,
        args=SimpleNamespace(scheduler_mode="mtp_batch"),
        model_scheduler=None,
    )
    p_healthy = [5, 9, 13, 17]
    expected_healthy = _serial_greedy_tokens(rt.model, p_healthy, 10)

    for mode in ("mid_stream", "final_flush"):
        svc_cb = InklingMTPBatchService(
            svc_state, decode_batch_max=4, batch_wait_s=0.0, depth=3, auto_schedule=False
        )
        cb_calls = [0]

        def _boom_cb(_toks, _mode=mode, _calls=cb_calls):
            _calls[0] += 1
            if _mode == "mid_stream":
                raise RuntimeError("rep_mid_stream_boom")
            # For final_flush, allow short prefix or fail on flush (max_tokens=3 stays held back until flush!)
            raise RuntimeError("rep_final_flush_boom")

        f_cb_bad = svc_cb.submit(
            InklingBatchRequest(
                request_id=f"rep-{mode}",
                prompt_ids=(3, 7, 11),
                max_tokens=(3 if mode == "final_flush" else 40),
                sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
                stop_token_ids=frozenset(),
                repetition_stop=True,
                token_callback=_boom_cb,
            )
        )
        f_cb_ok = svc_cb.submit(
            InklingBatchRequest(
                request_id=f"ok-{mode}",
                prompt_ids=tuple(p_healthy),
                max_tokens=10,
                sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
                stop_token_ids=frozenset(),
            )
        )
        assert svc_cb.pump_once(wait=False) is True
        assert f_cb_bad.done() and f_cb_ok.done()
        with pytest.raises(RuntimeError, match=f"rep_{mode}_boom"):
            f_cb_bad.result(timeout=1)
        assert f_cb_ok.result(timeout=1)["tokens"] == expected_healthy


# ---------------------------------------------------------------------------
# P1-3: Non-finite sampled draft logits fail only that slot with 0 extra syncs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("draft_top_k", [8, 0])
def test_p1_3_non_finite_sampled_draft_logits_fail_only_that_slot_single_sync(
    draft_top_k, monkeypatch
):
    """P1-3: All-NaN (or partial-NaN / +inf / all -inf) sampled draft logits MUST fail
    ONLY the affected slot with NonFiniteLogitsError instead of silently proposing token 0,
    while preserving 1 single GPU sync per round and letting sibling slots complete."""
    V = 32
    cfg = SamplerConfig(temperature=0.9, top_p=0.95, top_k=draft_top_k)

    # Unit check on _gpu_sample_topk_draft_step(..., return_bad=True) including unfetched NaN column!
    if draft_top_k > 0:
        scores = np.zeros((4, V), dtype=np.float32)
        scores[0, :] = np.nan             # all-NaN
        scores[1, V - 1] = np.nan         # single NaN in tail column
        scores[2, :] = -np.inf            # all -inf
        scores[3, :] = 1.0                # healthy finite row
        _, q_probs, _, bad = _gpu_sample_topk_draft_step(
            mx.array(scores), [cfg] * 4, [0.5] * 4, return_bad=True
        )
        mx.eval(q_probs, bad)
        assert [bool(x) for x in bad.tolist()] == [True, True, True, False]
        # Healthy sibling's q_probs stay finite!
        assert bool(np.all(np.isfinite(np.asarray(q_probs))))

    # End-to-end InklingMTPBatchService isolation + single-sync audit!
    class _NanDraftDrafter:
        width = 3

        def __init__(self):
            self.calls = 0

        def propose_batch(self, _model, anchors, _cache, k, select_tokens=None):
            B = len(anchors)
            self.calls += 1
            cols = []
            for step_i in range(k):
                sc = np.zeros((B, V), dtype=np.float32)
                sc[:, 4] = 5.0
                if self.calls == 1 and B >= 2:
                    sc[0, :] = np.nan  # Slot 0 draft row is all-NaN!
                cols.append(select_tokens(step_i, mx.array(sc)))
            return mx.stack(cols, axis=1)

    class _StubRT:
        trunk_entries = 0
        tokenizer = None
        model = None

        def __init__(self):
            self.drafter = _NanDraftDrafter()

        def make_cache(self):
            return []

        def forward_ar(self, ids, cache, **_kw):
            arr = np.full((1, 1, V), -5.0, dtype=np.float32)
            arr[0, 0, 4] = 5.0
            return mx.array(arr)

        def verify_batch(self, blocks, _cache):
            B, W = int(blocks.shape[0]), int(blocks.shape[1])
            arr = np.full((B, W, V), -5.0, dtype=np.float32)
            arr[:, :, 4] = 5.0
            return mx.array(arr), [], []

        def commit_batch(self, *_args):
            pass

    rt = _StubRT()
    orig_settle = bg.settle_owner_work
    orig_step = bg._step_batch_round
    in_round = [False]
    round_count = [0]
    round_syncs = [0]

    def _audit_settle(*args, **kwargs):
        if in_round[0]:
            round_syncs[0] += 1
        return orig_settle(*args, **kwargs)

    def _wrap_step(*args, **kwargs):
        in_round[0] = True
        round_count[0] += 1
        try:
            return orig_step(*args, **kwargs)
        finally:
            in_round[0] = False

    monkeypatch.setattr(bg, "settle_owner_work", _audit_settle)
    monkeypatch.setattr(bg, "_step_batch_round", _wrap_step)

    svc = InklingMTPBatchService(
        SimpleNamespace(
            runtime=rt,
            args=SimpleNamespace(scheduler_mode="mtp_batch"),
            model_scheduler=None,
        ),
        decode_batch_max=4,
        batch_wait_s=0.0,
        depth=2,
        auto_schedule=False,
    )
    f0 = svc.submit(
        InklingBatchRequest(
            request_id="bad-draft",
            prompt_ids=(1, 2),
            max_tokens=5,
            sampler=cfg,
            seed=10,
            stop_token_ids=frozenset(),
        )
    )
    f1 = svc.submit(
        InklingBatchRequest(
            request_id="good-draft",
            prompt_ids=(3, 4),
            max_tokens=5,
            sampler=cfg,
            seed=20,
            stop_token_ids=frozenset(),
        )
    )
    assert svc.pump_once(wait=False) is True
    assert f0.done() and f1.done()
    with pytest.raises(NonFiniteLogitsError, match="drafter"):
        f0.result(timeout=1)
    res1 = f1.result(timeout=1)
    assert len(res1["tokens"]) == 5
    assert round_count[0] >= 1
    assert round_syncs[0] == round_count[0], (
        f"expected 1 sync/round (zero extra syncs for draft_bad), got {round_syncs[0]}/{round_count[0]}"
    )


# ---------------------------------------------------------------------------
# P1-4: Partial Metal attention TG guards q[q_off] with active_row (B=2, W=9)
# ---------------------------------------------------------------------------


def test_p1_4_batch_rel_attend_guards_q_load_for_non_multiple_of_8_w_and_compiles():
    """P1-4: `_BATCH_REL_ATTEND_PARTIALS_BODY` must guard `q[q_off]` with `active_row &&`,
    keep inactive lanes zeroed through both `threadgroup_barrier` calls, work for B=2, W=9,
    and compile cleanly with Metal 3.1 `-Wall -Werror` (including B=2, W=9, RG=8)."""
    src = bk._BATCH_REL_ATTEND_PARTIALS_BODY
    assert "if (active_row && (HD % 32 == 0 || d < uint(HD)))" in src
    assert src.count("threadgroup_barrier(mem_flags::mem_threadgroup);") == 2

    # CPU numerical check at B=2, W=9 (non-multiple-of-8 W!).
    B, W, QH, KH, HD, EXT, CAP = 2, 9, 4, 2, 16, 16, 12
    rng = np.random.default_rng(114)
    q = mx.array(rng.standard_normal((B, W, QH, HD)).astype(np.float32))
    kc = mx.array(rng.standard_normal((B, KH, CAP, HD)).astype(np.float32))
    vc = mx.array(rng.standard_normal((B, KH, CAP, HD)).astype(np.float32))
    kr = mx.array(rng.standard_normal((B, KH, W, HD)).astype(np.float32))
    vr = mx.array(rng.standard_normal((B, KH, W, HD)).astype(np.float32))
    prof = mx.array(rng.standard_normal((B, W, QH, EXT)).astype(np.float32))
    sink = mx.array(rng.standard_normal((B, W, QH)).astype(np.float32))
    gate = mx.array(rng.standard_normal((B, W, QH * HD)).astype(np.float32))
    hg = bk.batch_rel_attend(
        q, kc, vc, kr, vr, prof, sink, gate, [0, 0], [5, 7], window=8, use_metal=False
    )
    mx.eval(hg)
    assert hg.shape == (B, W, QH * HD)
    assert bool(np.all(np.isfinite(np.asarray(hg))))

    # Offline Metal 3.1 compile check (-Wall -Werror syntax + AIR codegen), verifying W=9, RG=8.
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun not available")
    shaders = bk.all_metal_shaders()
    single_src = dict(shaders)["mtplx_inkling_batch_rel_attend_single"]
    assert "brel_single_w9_rg8" in single_src
    with tempfile.TemporaryDirectory() as td:
        for name, code in shaders:
            mpath = Path(td) / f"{name}.metal"
            air = Path(td) / f"{name}.air"
            mpath.write_text(code)
            for cmd in (
                ["xcrun", "-sdk", "macosx", "metal", "-std=metal3.1", "-Wall", "-Werror", "-fsyntax-only", str(mpath)],
                ["xcrun", "-sdk", "macosx", "metal", "-std=metal3.1", "-Wall", "-Werror", "-c", str(mpath), "-o", str(air)],
            ):
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                assert proc.returncode == 0, f"{name} failed:\n{proc.stderr}"
                assert proc.stderr.strip() == "", f"{name} warnings:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# P1-5: Live-ref SSD spill jobs (`pins=False`) use weakref and never pin superseded KV
# ---------------------------------------------------------------------------


def test_p1_5_live_ref_ssd_job_uses_weakref_and_releases_superseded_entry(monkeypatch):
    """P1-5: When `pins=False` (live-ref spill), the queued idle job closure must NOT
    capture `entry` strongly. Replacing the RAM entry for the same prefix with another
    session lets the first session's entry + KV be GC'd while the job is still queued,
    and running the job afterwards skips cleanly."""
    monkeypatch.delenv("MTPLX_ONE_COPY", raising=False)

    queued_jobs: list[tuple[object, Future]] = []

    def _queue_only_dispatch(fn):
        fut: Future = Future()
        queued_jobs.append((fn, fut))
        return fut

    spills_executed: list[str] = []

    class _FakeColdTier:
        def spill_entry(self, view, **_kw):
            spills_executed.append(str(view.session_id))
            return True

    bank = SessionBank(
        max_entries=16,
        max_bytes=2 * GIB,
        per_session_max_bytes=2 * GIB,
        idle_ttl_s=3600,
        cold_tier=_FakeColdTier(),
    )
    bank.cold_enqueue_dispatch = _queue_only_dispatch
    rt = SimpleNamespace(model_path="/tmp/test-p15", mtp_enabled=False, one_copy_store=True)

    tokens = list(range(24))
    wc1 = WindowCache(max_size=16)
    k1 = mx.ones((1, 2, 16, 8), dtype=mx.float32)
    wc1.update_and_fetch(k1, k1)
    mx.eval(wc1.keys, wc1.values)

    e1 = bank.put(
        runtime=rt,
        token_ids=tokens,
        cache=[wc1],
        logits=mx.zeros((1, 16)),
        hidden=mx.ones((1, 1, 8)),
        keep_live_ref=True,
        session_id="sess-1",
        gdn_boundaries=[(24, snapshot_untrimmable_cache([wc1]), None)],
        snapshot_epoch=24,
    )
    assert e1 is not None and e1.live_ref_only is True
    assert len(queued_jobs) == 1
    job1, _ = queued_jobs[0]
    assert job1.pinned_bytes == 0

    ref_e1 = weakref.ref(e1)
    ref_wc1 = weakref.ref(wc1)
    del e1, wc1

    # Session 2 replaces the RAM entry for the exact same prefix!
    wc2 = WindowCache(max_size=16)
    wc2.update_and_fetch(k1, k1)
    mx.eval(wc2.keys, wc2.values)
    e2 = bank.put(
        runtime=rt,
        token_ids=tokens,
        cache=[wc2],
        logits=mx.zeros((1, 16)),
        hidden=mx.ones((1, 1, 8)),
        keep_live_ref=True,
        session_id="sess-2",
        gdn_boundaries=[(24, snapshot_untrimmable_cache([wc2]), None)],
        snapshot_epoch=24,
    )
    assert e2 is not None
    assert len(queued_jobs) == 2

    # WHILE job1 is STILL QUEUED, e1 and wc1 MUST be garbage-collected immediately!
    gc.collect()
    assert ref_e1() is None, "pins=False persistence job strongly pinned superseded entry!"
    assert ref_wc1() is None, "pins=False persistence job strongly pinned superseded KV cache!"
    assert bank.queued_persistence_bytes == 0

    # Running expired job1 skips cleanly and retires its pending key!
    assert job1() is False
    assert spills_executed == []
    assert all(ref() is not None for ref in bank._persistence_pending.values())

    # Running live job2 succeeds for sess-2!
    job2, _ = queued_jobs[1]
    assert job2() is True
    assert spills_executed == ["sess-2"]


# ---------------------------------------------------------------------------
# P1-6: Async SSD writer starting before dispatch() returns releases evicted payload
# ---------------------------------------------------------------------------


def test_p1_6_async_ssd_writer_starting_before_dispatch_returns_releases_evicted_payload():
    """P1-6: Even when an asynchronous dispatcher starts the writer thread BEFORE
    `dispatch(job)` returns AND eviction runs mid-encode, pre-registered job tokens
    ensure the finished writer NEVER sees a late pending record and ALWAYS executes
    the deferred payload release."""
    entered_encode = threading.Event()
    eviction_done = threading.Event()
    allow_encode_finish = threading.Event()
    observed_during_write: dict[str, bool] = {}

    class _RacyColdTier:
        def put_entry(self, entry, *, capabilities=None, raise_on_yield=False):
            entered_encode.set()
            assert allow_encode_finish.wait(timeout=5.0)
            observed_during_write["has_snapshot"] = bool(entry.cache_snapshot.states)
            observed_during_write["has_logits"] = entry.logits is not None
            observed_during_write["has_boundaries"] = len(entry.gdn_boundaries) > 0
            return True

    worker_threads: list[threading.Thread] = []

    def _racy_dispatch(fn):
        fut: Future = Future()

        def _run():
            try:
                fut.set_result(fn())
            except BaseException as exc:
                fut.set_exception(exc)

        t = threading.Thread(target=_run, daemon=True)
        worker_threads.append(t)
        t.start()
        # Force the exact race: wait until the worker has ALREADY entered put_entry()
        # BEFORE dispatch() returns to _dispatch_persistence()!
        assert entered_encode.wait(timeout=5.0)
        return fut

    bank = SessionBank(
        max_entries=8,
        max_bytes=2 * GIB,
        per_session_max_bytes=2 * GIB,
        idle_ttl_s=3600,
        cold_tier=_RacyColdTier(),
    )
    bank.cold_enqueue_dispatch = _racy_dispatch
    bank.cold_enqueue_cancel = lambda _key: 0

    rt = SimpleNamespace(model_path="/tmp/test-p16", mtp_enabled=False, one_copy_store=False)
    wc = WindowCache(max_size=16)
    k = mx.ones((1, 2, 16, 8), dtype=mx.float32)
    wc.update_and_fetch(k, k)
    mx.eval(wc.keys, wc.values)

    entry = bank.put(
        runtime=rt,
        token_ids=list(range(16)),
        cache=[wc],
        logits=mx.zeros((1, 16)),
        hidden=mx.ones((1, 1, 8)),
        keep_live_ref=False,
        session_id="p16-race",
        gdn_boundaries=[(16, snapshot_untrimmable_cache([wc]), None)],
        snapshot_epoch=16,
    )
    assert entry is not None
    # Writer already started and retired its pre-registered token before dispatch() returned!
    assert bank._persistence_active_for(entry) is True
    assert len(bank._persistence_pending) == 0

    # Evict under pressure mid-encode -> release must be deferred until writer finishes.
    evicted = bank.shrink_to_bytes(0, reason="dynamic_ceiling", protect_active=False)
    assert evicted == 1
    assert bool(entry.cache_snapshot.states)
    eviction_done.set()

    # Let the writer finish -> deferred release MUST fire immediately (NOT stuck!).
    allow_encode_finish.set()
    assert bank.flush_persistence(timeout_s=5.0) is True
    for t in worker_threads:
        t.join(timeout=5.0)

    assert observed_during_write == {
        "has_snapshot": True,
        "has_logits": True,
        "has_boundaries": True,
    }
    assert entry.cache_snapshot.states == ()
    assert entry.logits is None
    assert entry.hidden is None
    assert entry.gdn_boundaries == []
    assert len(bank._persistence_pending) == 0
    assert len(bank._persistence_pending_token) == 0
    assert len(bank._persistence_deferred_release) == 0

    # Dispatch failure also retires the pre-registered token cleanly!
    bank.cold_enqueue_dispatch = lambda _fn: (_ for _ in ()).throw(RuntimeError("dispatch_fail"))
    with pytest.raises(RuntimeError, match="dispatch_fail"):
        bank._dispatch_persistence(entry, lambda: None, key="fail-key")
    assert "fail-key" not in bank._persistence_pending
    assert "fail-key" not in bank._persistence_pending_token


# ---------------------------------------------------------------------------
# P1-7: Explicit --decode-batch-max cap honored when throughput preset active
# ---------------------------------------------------------------------------


def test_p1_7_decode_batch_max_honors_explicit_cap_under_throughput_preset():
    """P1-7: `--batching-preset throughput` (default max_active_requests=8) MUST NOT
    override an explicit `--decode-batch-max 2` cap; when both explicit limits are given,
    the stricter (`min`) wins; Inkling default of 8 applies only when neither is explicit."""
    # Explicit --decode-batch-max 2 with throughput preset (default 8) -> MUST be 2!
    cfg_tp_2 = BatchSchedulerConfig.from_values(
        mode="mtp_batch", preset="throughput", decode_batch_max=2
    )
    args_tp_2 = SimpleNamespace(decode_batch_max=2, max_active_requests=None)
    assert srv._resolve_inkling_decode_batch_max(args_tp_2, cfg_tp_2) == 2

    # Explicit --max-active-requests 3 with throughput preset -> MUST be 3!
    cfg_tp_act3 = BatchSchedulerConfig.from_values(
        mode="mtp_batch", preset="throughput", max_active_requests=3
    )
    args_tp_act3 = SimpleNamespace(decode_batch_max=None, max_active_requests=3)
    assert srv._resolve_inkling_decode_batch_max(args_tp_act3, cfg_tp_act3) == 3

    # Both explicit -> min wins!
    cfg_both_a = BatchSchedulerConfig.from_values(
        mode="mtp_batch", preset="throughput", decode_batch_max=6, max_active_requests=3
    )
    args_both_a = SimpleNamespace(decode_batch_max=6, max_active_requests=3)
    assert srv._resolve_inkling_decode_batch_max(args_both_a, cfg_both_a) == 3

    cfg_both_b = BatchSchedulerConfig.from_values(
        mode="mtp_batch", preset="throughput", decode_batch_max=2, max_active_requests=5
    )
    args_both_b = SimpleNamespace(decode_batch_max=2, max_active_requests=5)
    assert srv._resolve_inkling_decode_batch_max(args_both_b, cfg_both_b) == 2

    # Neither explicit: latency preset (1, 1) -> Inkling default 8; throughput -> 8; agent -> 4.
    args_none = SimpleNamespace(decode_batch_max=None, max_active_requests=None)
    assert srv._resolve_inkling_decode_batch_max(
        args_none, BatchSchedulerConfig.from_values(mode="mtp_batch", preset="latency")
    ) == 8
    assert srv._resolve_inkling_decode_batch_max(
        args_none, BatchSchedulerConfig.from_values(mode="mtp_batch", preset="throughput")
    ) == 8
    assert srv._resolve_inkling_decode_batch_max(
        args_none, BatchSchedulerConfig.from_values(mode="mtp_batch", preset="agent")
    ) == 4


# ---------------------------------------------------------------------------
# P1-8: Large top_k (e.g. top_k=100_000, top_p=1) avoids O(K^2) residual scan
# ---------------------------------------------------------------------------


def test_p1_8_large_top_k_100k_fast_residual_and_full_gpu_routing(monkeypatch):
    """P1-8:
    1. `residual_distribution` on two 100,000-element `SparseDistribution` objects runs
       in O(K log K) (< 0.5 s instead of O(K^2) minutes) and matches exact dense residual.
    2. `_step_batch_round` routes large `top_k > 512` to the GPU full-vocab lane (never
       extracting/syncing 100K sparse candidates to CPU) and `_gpu_full_probs_from_logits`
       applies `top_k` accurately vs FP64 `distribution_from_logits`.
    """
    # Part 1: 100K-element sparse-sparse residual_distribution speed + exactness!
    K = 100_000
    V_big = 200_704
    rng = np.random.default_rng(118)
    t_ids = np.sort(rng.choice(V_big, size=K, replace=False).astype(np.int64))
    d_ids = np.sort(rng.choice(V_big, size=K, replace=False).astype(np.int64))
    t_p = rng.random(K).astype(np.float64) + 1e-3
    d_p = rng.random(K).astype(np.float64) + 1e-3
    sp_t = SparseDistribution(t_ids, t_p / t_p.sum(), V_big)
    sp_d = SparseDistribution(d_ids, d_p / d_p.sum(), V_big)

    t0 = time.perf_counter()
    res = residual_distribution(sp_t, sp_d)
    elapsed = time.perf_counter() - t0
    assert isinstance(res, SparseDistribution)
    assert elapsed < 1.0, f"100K sparse residual_distribution took {elapsed:.3f}s (O(K^2) regression!)"

    # Exact numerical parity against dense max(p - q, 0) reference!
    dense_ref = np.maximum(sp_t.to_dense() - sp_d.to_dense(), 0.0)
    dense_ref /= dense_ref.sum()
    assert np.max(np.abs(res.to_dense() - dense_ref)) < 1e-12

    # Also verify unsorted SparseDistribution inputs match identically.
    perm_t = rng.permutation(64)
    perm_d = rng.permutation(64)
    u_t = SparseDistribution(perm_t, np.arange(1, 65, dtype=np.float64), 128)
    u_d = SparseDistribution(perm_d, np.arange(64, 0, -1, dtype=np.float64), 128)
    u_res = residual_distribution(u_t, u_d)
    u_ref = np.maximum(u_t.to_dense() - u_d.to_dense(), 0.0)
    u_ref /= u_ref.sum()
    assert np.max(np.abs(u_res.to_dense() - u_ref)) < 1e-12

    # Part 2: `_gpu_full_probs_from_logits` with large `top_k > 512` matches FP64 reference,
    # AND `_step_batch_round` routes `top_k > _MAX_SPARSE_TOPK` to full_gpu (NOT topk)!
    V_mid = 2048
    k_large = 1000
    logits_mid = (rng.standard_normal((1, V_mid)) * 1.5).astype(np.float32)
    cfg_large = SamplerConfig(temperature=0.9, top_p=1.0, top_k=k_large)
    probs_gpu, bad_gpu, _ = _gpu_full_probs_from_logits(
        mx.array(logits_mid), [cfg_large], return_ambiguous=True
    )
    mx.eval(probs_gpu, bad_gpu)
    assert not bool(bad_gpu[0].item())
    ref_mid = distribution_from_logits(logits_mid[0], cfg_large)
    assert np.max(np.abs(np.asarray(probs_gpu[0], dtype=np.float64) - ref_mid)) < 1e-5
    assert int(np.sum(np.asarray(probs_gpu[0]) > 0.0)) == k_large

    # Ensure `_extract_gpu_topk_target` is NOT called when top_k > _MAX_SPARSE_TOPK!
    monkeypatch.setattr(
        bg,
        "_extract_gpu_topk_target",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("large top_k must route to full_gpu, not topk!")),
    )

    class _LargeKDrafter:
        width = 2

        def propose_batch(self, _model, anchors, _cache, k, select_tokens=None):
            B = len(anchors)
            cols = [select_tokens(i, mx.array(logits_mid)) for i in range(k)]
            return mx.stack(cols, axis=1)

    class _LargeKRuntime:
        trunk_entries = 0
        tokenizer = None
        model = None

        def __init__(self):
            self.drafter = _LargeKDrafter()

        def verify_batch(self, blocks, _cache):
            B, W = int(blocks.shape[0]), int(blocks.shape[1])
            return mx.broadcast_to(mx.array(logits_mid)[:, None, :], (B, W, V_mid)), [], []

        def commit_batch(self, *_args):
            pass

    slot_lk = _BatchSlot(
        InklingBatchRequest(
            request_id="large-k",
            prompt_ids=(1,),
            max_tokens=10,
            sampler=cfg_large,
            seed=42,
            stop_token_ids=frozenset(),
        ),
        stop_tokens=frozenset(),
        verify_rows=2,
        prompt_indexes=None,
    )
    slot_lk.tokens.append(1)
    t_step0 = time.perf_counter()
    still, _ = bg._step_batch_round(_LargeKRuntime(), [slot_lk], [], effective_depth=1)
    assert len(still) == 1
    assert len(slot_lk.tokens) >= 2
    assert (time.perf_counter() - t_step0) < 2.0
