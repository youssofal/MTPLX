"""A long context's draft steps write the draft head's cache in place (12 Nov 2026).

The pipelined draft chain hands depth d + 1 to the GPU while depth d still
runs. MLX writes a slice update in place only when nothing else holds the
buffer, and a command buffer that has not finished holds every buffer it
reads, so each write of depths 2 and 3 copied the draft head's whole cache:
about 1.7 ms a round at a 128K bank on the M5 Max, twice that at 256K, the
part of the draft phase that grew with the conversation. Past
``qwen4_draft_device_chain.INPLACE_WAIT_BYTES`` a depth is handed over after
the one before it finished (it is still built while that one runs).

This file pins the size test, and on the tiny pack in the product's shape
that the wait changes nothing but when a depth is encoded: with it forced on
every round, the tokens and every round's verify logits are those of the
chain without it, sampled (the pipelined chain) and greedy (the one-eval
chain), and each depth after a round's first waited once.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import mlx.core as mx
import pytest
from e2e_tiny import (
    GREEDY,
    NATIVE,
    RoundTap,
    bind_runtime,
    build_pack,
    generate,
    install_sampled_chain,
    real_engine_available,
)

import mtplx.graphbank as graphbank
from mtplx import demotions, fast_sampling
from mtplx import qwen4_draft_device_chain as chain


def _buffer(nbytes: int):
    return SimpleNamespace(nbytes=nbytes)


def test_the_size_is_every_buffer_a_draft_step_writes():
    mib = 1 << 20
    qsa = SimpleNamespace(
        kv=SimpleNamespace(keys=_buffer(40 * mib), values=_buffer(40 * mib)),
        raw_keys=_buffer(30 * mib),
        pooled=_buffer(10 * mib),
        pooled_f32_t=_buffer(20 * mib - 1),
    )
    plain = SimpleNamespace(keys=_buffer(mib), values=_buffer(mib))
    empty = SimpleNamespace(kv=SimpleNamespace(keys=None, values=None), raw_keys=None)
    assert chain.INPLACE_WAIT_BYTES == 128 * mib
    assert not chain.writes_wait(None)
    assert not chain.writes_wait([])
    assert not chain.writes_wait([empty])
    # 140 MiB less a byte, then one more layer's 2 MiB.
    assert chain.writes_wait([qsa])
    assert chain.writes_wait([qsa], env={"MTPLX_QWEN4_DRAFT_INPLACE_WAIT": "1"})
    assert not chain.writes_wait([qsa], env={"MTPLX_QWEN4_DRAFT_INPLACE_WAIT": "0"})
    assert not chain.writes_wait([SimpleNamespace(**{**vars(qsa), "raw_keys": _buffer(17 * mib)})])
    assert chain.writes_wait([SimpleNamespace(**{**vars(qsa), "raw_keys": _buffer(17 * mib)}), plain])


def test_a_real_draft_head_cache_is_measured_by_its_arrays():
    from mtplx.models.qwen4_exp import QSACache

    cache = QSACache(compress_ratio=4)
    assert not chain.writes_wait([cache])
    keys = mx.zeros((1, 2, 1024, 256), dtype=mx.bfloat16)
    cache.kv.update_and_fetch(keys, keys)
    cache.write_raw(mx.zeros((1, 1, 128), dtype=mx.bfloat16))
    expected = 2 * keys.nbytes + int(cache.raw_keys.nbytes)
    assert chain._cache_bytes(cache) == expected


gpu = pytest.mark.skipif(
    not mx.metal.is_available(),
    reason="bfloat16 expert gathers need the GPU; the CPU has no exact full-model lane",
)
needs_engine = pytest.mark.skipif(not real_engine_available(), reason="the compiled executor is not built")


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    smoke, model, rows, restore = build_pack(ngram="host", sidecar_dir=tmp_path_factory.mktemp("ngram"))
    yield smoke, model, rows, restore
    restore()


@pytest.fixture
def lane(monkeypatch):
    for name in tuple(os.environ):
        if name.startswith(("MTPLX_QWEN4_", "MTPLX_NATIVE_ENGINE")) or name in {
            "MTPLX_COMPILED_VERIFY",
            "MTPLX_STATE_REBASE_EVERY",
            "MTPLX_FAMILY_CAPTURE_COMMIT",
            "MTPLX_COMPILED_VERIFY_GROWTH_RESERVE",
            "MTPLX_DROP_EVENTS",
        }:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    # The product's Flash-Next lane, as tests/engine/test_product_shape_tiny.py runs it.
    monkeypatch.setenv("MTPLX_BATCH_TARGET_ARRAYS", "1")
    monkeypatch.setenv("MTPLX_LAZY_TARGET_DISTRIBUTIONS", "0")
    monkeypatch.setenv("MTPLX_DEFER_VERIFY_HIDDEN_EVAL", "1")
    monkeypatch.setenv("MTPLX_FAMILY_CAPTURE_COMMIT", "1")
    monkeypatch.setattr(graphbank, "_compiled_verify_bits_gate_ok", lambda _rt: True)
    monkeypatch.setitem(graphbank._FIXED_M4_NARROW, "proven", set())
    monkeypatch.setitem(graphbank._FIXED_M4_NARROW, "retired", None)
    monkeypatch.setitem(graphbank._FIXED_M4_NARROW, "recurring", set())
    monkeypatch.setitem(fast_sampling._STEP_READ, "verdict", None)
    monkeypatch.setitem(fast_sampling._STEP_READ, "checked", set())
    demotions.reset()
    yield
    demotions.reset()


def _request(pack, monkeypatch, sampler, wait: bool):
    """One request on a fresh runtime, the wait forced on or off."""

    monkeypatch.setattr(chain, "INPLACE_WAIT_BYTES", 0 if wait else 1 << 62)
    rt, _site = bind_runtime(pack, monkeypatch, executor="native")
    install_sampled_chain(rt, monkeypatch)
    before = chain._WAITS["depths"]
    result = generate(pack, rt, monkeypatch, max_tokens=96, sampler=sampler)
    return result, chain._WAITS["depths"] - before


@gpu
@needs_engine
@pytest.mark.parametrize("sampler", [NATIVE, GREEDY], ids=["native_sampler", "greedy"])
def test_writes_in_place_give_the_tokens_and_logits_of_the_pipelined_chain(pack, lane, monkeypatch, sampler):
    tap = RoundTap(monkeypatch)
    off, off_waits = _request(pack, monkeypatch, sampler, wait=False)
    off_rounds = tap.take()
    on, on_waits = _request(pack, monkeypatch, sampler, wait=True)

    assert off_waits == 0
    assert list(on.tokens) == list(off.tokens) and len(on.tokens) == 96
    assert tap.take() == off_rounds and len(off_rounds) > 8
    drafted = list(on.stats.drafted_by_depth or [])
    assert drafted == list(off.stats.drafted_by_depth or [])
    if sampler is NATIVE:
        assert on.stats.sampled_draft_chain_status == "installed"
        # Every round drafted on the chain (no copy rounds here), each with all
        # its depths issued: one wait for each depth after the round's first.
        chain_rounds = on.stats.sampled_draft_chain_rounds
        assert chain_rounds > 8
        assert on_waits == sum(drafted) - chain_rounds
    else:
        # The one-eval greedy chain, each depth after the round's first.
        assert on_waits > 0
