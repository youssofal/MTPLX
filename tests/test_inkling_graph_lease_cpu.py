"""CPU tests for Inkling MLX lazy-graph detachment across reference-lease retries."""

from __future__ import annotations

import gc
import os
import shutil
import subprocess
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache, KVCache

from mtplx.models.inkling import batch_generation as batch, generation
from mtplx.models.inkling.cache import WindowCache, cache_arrays
from mtplx.models.inkling.dflash2 import DFlash2Bridge
from mtplx.models.inkling.fast import decoder as fast_decoder
from mtplx.models.inkling.runtime import InklingRuntime
from mtplx.sampling import SamplerConfig
from mtplx.server.openai import _generation_final_bank_values
from tests.test_inkling_dflash2_integration_cpu import (
    _TinyInklingRuntime,
    _make_tiny_dflash2_drafter,
    _make_tiny_inkling_model,
)
from tests.test_inkling_mtp_batch import _tiny_drafter
from tests.test_inkling_one_copy_store import _bank


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        with mx.stream(mx.cpu):
            yield
    finally:
        mx.set_default_device(prev)


def _tiny_with_bundled_drafter(tmp_path):
    model, cfg = _make_tiny_inkling_model()
    draft, _, _ = _make_tiny_dflash2_drafter(cfg["text_config"], sliding_window=80)
    bundled = _tiny_drafter(tmp_path, model)
    rt = _TinyInklingRuntime(
        model,
        dflash2=DFlash2Bridge(draft, max_tree_width=4),
        drafter=bundled,
    )
    rt.backend_id = "inkling2_loop"
    rt.one_copy_store = rt.session_restore_uses_bank_boundary = True
    rt.note_session_restore_decline = InklingRuntime.note_session_restore_decline
    return rt


def _generate(rt, ids, bank=None, *, session="ink-fix-one", **changes):
    kwargs = dict(
        max_tokens=8,
        sampler=SamplerConfig(temperature=0),
        depth=None,
        seed=13,
        stop_token_ids=set(),
        token_callback=None,
        prefill_callback=None,
        session_bank=bank,
        session_id=session,
        session_restore_mode="reference_lease",
        session_template_hash=None,
        session_draft_head_identity=None,
        session_policy_fingerprint=None,
        capture_final_state=True,
        commit_prompt_state_to_bank=True,
        vision_splice=None,
        constraint=None,
        abort_check=None,
        first_token_logprobs_top_k=None,
        store_prefix_snapshot=False,
    )
    kwargs.update(changes)
    return generation.generate(rt, ids, **kwargs)


def _libmlx_heap_counts() -> dict[str, int] | None:
    if not shutil.which("heap"):
        return None
    mx.synchronize()
    gc.collect()
    out = subprocess.check_output(["heap", str(os.getpid())], text=True)
    keys = ("ArrayDesc", "SliceUpdate", "Reshape", "fast::RoPE", "fast::RMSNorm", "Matmul")
    counts = {k: 0 for k in keys}
    for line in out.splitlines():
        if "libmlx" not in line:
            continue
        for k in keys:
            if k in line:
                counts[k] += int(line.split()[0])
    return counts


def test_cache_arrays_collects_backing_buffers_without_lazy_state_slices():
    class _NoStateKVCache(KVCache):
        @property
        def state(self):
            raise AssertionError("cache_arrays must read backing keys/values, not .state slices")

    kv = _NoStateKVCache()
    kv.update_and_fetch(
        mx.zeros((1, 2, 4, 8), dtype=mx.float32),
        mx.ones((1, 2, 4, 8), dtype=mx.float32),
    )
    assert kv.offset == 4 < kv.keys.shape[2]

    win = WindowCache(max_size=16)
    win.update_and_fetch(
        mx.zeros((1, 2, 4, 8), dtype=mx.float32),
        mx.ones((1, 2, 4, 8), dtype=mx.float32),
    )

    arr_cache = ArraysCache(2)
    arr_cache[0] = mx.zeros((1, 1, 8), dtype=mx.float32)

    collected = cache_arrays([kv, win, arr_cache, None])
    assert [id(a) for a in collected] == [
        id(kv.keys),
        id(kv.values),
        id(win.keys),
        id(win.values),
        id(arr_cache[0]),
    ]


def test_solo_dflash2_submits_bundled_draft_with_ctx_and_settles_final_cache(
    tmp_path, monkeypatch
):
    rt = _tiny_with_bundled_drafter(tmp_path)
    bank = _bank()
    ids = [i % 89 for i in range(95)]

    async_calls: list[set[int]] = []
    orig_async = mx.async_eval

    def _spy_async(*args, **kwargs):
        ids_set: set[int] = set()
        stack = list(args)
        while stack:
            item = stack.pop()
            if isinstance(item, mx.array):
                ids_set.add(id(item))
            elif isinstance(item, (list, tuple)):
                stack.extend(item)
        async_calls.append(ids_set)
        return orig_async(*args, **kwargs)

    settled_calls: list[set[int]] = []
    orig_settle = generation.settle_owner_work

    def _spy_settle(*args, **kwargs):
        ids_set: set[int] = set()
        stack = list(args)
        while stack:
            item = stack.pop()
            if isinstance(item, mx.array):
                ids_set.add(id(item))
            elif isinstance(item, (list, tuple)):
                stack.extend(item)
        settled_calls.append(ids_set)
        return orig_settle(*args, **kwargs)

    round_bundled_ids: list[set[int]] = []
    orig_step = rt.dflash2.step

    def _spy_step(*args, **kwargs):
        before = len(async_calls)
        out = orig_step(*args, **kwargs)
        # Exactly one async_eval inside DFlash2Bridge.step per round (ctx + bundled draft together).
        assert len(async_calls) - before == 1
        round_bundled_ids.append(async_calls[-1])
        return out

    monkeypatch.setattr(mx, "async_eval", _spy_async)
    monkeypatch.setattr(generation, "settle_owner_work", _spy_settle)
    monkeypatch.setattr(rt.dflash2, "step", _spy_step)

    res = _generate(rt, ids, bank, max_tokens=6)
    assert res.stats.verify_calls >= 1
    assert len(round_bundled_ids) == res.stats.verify_calls

    final_cache = res.final_state.final_trunk_cache
    final_ids = {id(a) for a in cache_arrays(final_cache)}
    assert final_ids
    assert settled_calls and final_ids <= settled_calls[-1]

    # Also verify batch._InklingReply.finish_inkling_reply(peers=False) settles cache arrays.
    batch_settled: list[set[int]] = []
    orig_batch_settle = batch.settle_owner_work

    def _spy_batch_settle(*args, **kwargs):
        ids_set: set[int] = set()
        stack = list(args)
        while stack:
            item = stack.pop()
            if isinstance(item, mx.array):
                ids_set.add(id(item))
            elif isinstance(item, (list, tuple)):
                stack.extend(item)
        batch_settled.append(ids_set)
        return orig_batch_settle(*args, **kwargs)

    monkeypatch.setattr(batch, "settle_owner_work", _spy_batch_settle)
    req = batch.InklingBatchRequest(
        "r0",
        tuple(ids),
        5,
        SamplerConfig(temperature=0),
        session_id="batch-s",
        session_bank=_bank(),
        stop_token_ids=frozenset(),
    )
    out_batch = batch.generate_batch(rt, [req])[0]
    assert out_batch.final_state is not None
    batch_final_ids = {id(a) for a in cache_arrays(out_batch.final_state.final_trunk_cache)}
    assert batch_final_ids and any(batch_final_ids <= s for s in batch_settled)


def test_repeated_block_prefix_reference_lease_has_bounded_mlx_graph_and_dspark_parity(
    tmp_path, monkeypatch
):
    # Force entry.prefix_len - matched > max_gap so retries hit block_prefix_reference_lease.
    monkeypatch.setenv("MTPLX_SESSION_NEAR_PREFIX_MAX_TOKEN_GAP", "2")
    monkeypatch.setenv("MTPLX_SESSION_PREFIX_BLOCK_SIZE", "32")
    monkeypatch.setenv("MTPLX_SESSION_BLOCK_PREFIX_MIN_MATCH_TOKENS", "64")

    rt = _tiny_with_bundled_drafter(tmp_path)
    bank = _bank()
    ids = [i % 89 for i in range(95)]
    state = SimpleNamespace(runtime=rt)
    expected_tokens = None
    snap_early = None
    snap_late = None

    for req_i in range(1, 13):
        res = _generate(rt, ids, bank, max_tokens=8)
        if expected_tokens is None:
            expected_tokens = list(res.tokens)
            assert res.stats.session_restore_mode == "cold"
        else:
            assert res.stats.session_restore_mode == "block_prefix_reference_lease"
            assert res.stats.cached_tokens == len(ids)
            assert list(res.tokens) == expected_tokens
        answer = ids + res.tokens
        values = _generation_final_bank_values(
            state, res.final_state, prompt_ids=ids, final_token_ids=answer
        )
        bank.put(
            runtime=rt,
            keep_live_ref=True,
            session_id="ink-fix-one",
            hidden_variant="post_norm",
            mtp_history_policy="cycle",
            snapshot_epoch=len(answer),
            **values,
        )
        del res, values
        if req_i == 2:
            snap_early = _libmlx_heap_counts()
        elif req_i == 12:
            snap_late = _libmlx_heap_counts()

    if snap_early is not None and snap_late is not None:
        assert snap_late["SliceUpdate"] == 0
        assert snap_late["Reshape"] == 0
        assert snap_late["Matmul"] == 0
        assert snap_late["fast::RoPE"] == 0
        assert snap_late["fast::RMSNorm"] == 0
        assert snap_late["ArrayDesc"] - snap_early["ArrayDesc"] <= 8

    # Follow-up DSpark turn on the same leased session must match cold DSpark bit-for-bit.
    warm_dspark = _generate(
        rt, ids, bank, max_tokens=6, verify_strategy="target_prefix"
    )
    cold_dspark = _generate(
        rt, ids, None, max_tokens=6, verify_strategy="target_prefix", capture_final_state=False
    )
    assert warm_dspark.stats.cached_tokens == len(ids)
    assert warm_dspark.tokens == cold_dspark.tokens


def test_cancelled_solo_dflash2_reference_lease_leaves_no_unbounded_lazy_chain(
    tmp_path, monkeypatch
):
    rt = _tiny_with_bundled_drafter(tmp_path)
    bank = _bank()
    ids = [i % 89 for i in range(95)]
    state = SimpleNamespace(runtime=rt)

    cold = _generate(rt, ids, bank, max_tokens=8)
    answer = ids + cold.tokens
    values = _generation_final_bank_values(
        state, cold.final_state, prompt_ids=ids, final_token_ids=answer
    )
    bank.put(
        runtime=rt,
        keep_live_ref=True,
        session_id="ink-fix-one",
        hidden_variant="post_norm",
        mtp_history_policy="cycle",
        snapshot_epoch=len(answer),
        **values,
    )
    del cold, values

    snap_early = None
    snap_late = None
    orig_step = rt.dflash2.step

    for req_i in range(1, 11):
        calls = 0

        def _abort_on_round_2(**kwargs):
            nonlocal calls
            out = orig_step(**kwargs)
            calls += 1
            return out

        monkeypatch.setattr(rt.dflash2, "step", _abort_on_round_2)
        res = _generate(
            rt,
            ids,
            bank,
            max_tokens=8,
            abort_check=lambda: calls >= 2,
        )
        assert res.final_state is None
        assert res.stats.cached_tokens == len(ids)
        del res
        if req_i == 2:
            snap_early = _libmlx_heap_counts()
        elif req_i == 10:
            snap_late = _libmlx_heap_counts()

    if snap_early is not None and snap_late is not None:
        assert snap_late["SliceUpdate"] == 0
        assert snap_late["Matmul"] == 0
        assert snap_late["ArrayDesc"] - snap_early["ArrayDesc"] <= 8


def test_fast_decoder_forward_one_async_submits_commit_and_bundled_draft(monkeypatch):
    trunk_k = mx.zeros((1, 2, 8, 4), dtype=mx.float32)
    draft_kv = KVCache()
    draft_kv.update_and_fetch(
        mx.zeros((1, 2, 2, 4), dtype=mx.float32),
        mx.ones((1, 2, 2, 4), dtype=mx.float32),
    )

    class _FakeState:
        def commit(self, deltas, kept):
            assert kept == 1

        def arrays(self):
            return [trunk_k]

    class _FakeDrafter:
        def observe(self, captures, dcache):
            dcache[0].update_and_fetch(
                mx.ones((1, 2, 1, 4), dtype=mx.float32),
                mx.ones((1, 2, 1, 4), dtype=mx.float32),
            )

    dec = fast_decoder.FastDecoder.__new__(fast_decoder.FastDecoder)
    dec.rt = SimpleNamespace(drafter=_FakeDrafter())
    dec.trunk = 1
    dec.decline = lambda *a, **kw: None
    dec._state = lambda _cache: _FakeState()
    dec.step = lambda ids, st: (
        mx.zeros((1, 1, 8), dtype=mx.float32),
        [mx.zeros((1, 1, 4), dtype=mx.float32)],
        [SimpleNamespace(arrays=lambda: [])],
    )

    submitted: list[set[int]] = []
    orig_async = mx.async_eval

    def _spy_async(*args, **kwargs):
        ids_set: set[int] = set()
        stack = list(args)
        while stack:
            item = stack.pop()
            if isinstance(item, mx.array):
                ids_set.add(id(item))
            elif isinstance(item, (list, tuple)):
                stack.extend(item)
        submitted.append(ids_set)
        return orig_async(*args, **kwargs)

    monkeypatch.setattr(mx, "async_eval", _spy_async)
    monkeypatch.setattr(fast_decoder, "commit_async", lambda: True)

    out = dec.forward_one(mx.array([[1]], dtype=mx.int32), [None, draft_kv], True, True, None)
    assert isinstance(out, tuple) and len(out) == 2
    assert len(submitted) == 1
    assert {id(trunk_k), id(draft_kv.keys), id(draft_kv.values)} <= submitted[0]
