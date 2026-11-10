"""The draft chain through the generation loop, on a tiny Flash-Next in memory.

``mtplx/engine/draft_chain.py`` runs a round's draft steps as one function of
arrays (replayed by the native executor when it is on).  Here the greedy
chain is driven through ``generation.generate_mtpk`` with the switch on, and

- the answer is the answer of the stock loop, token for token;
- every round is run a second time the stock way from the same cache state
  and compared in full (token and stream of every depth; keys, values, raw
  keys, pooled keys and its mirror, the offset);
- with the executor built, rounds are native replays and nothing is refused;
- an answer cancelled between rounds leaves the next answer unchanged.

The tiny model's attention heads are 64 wide here (the end-to-end site tests
use 32): 64 is one of the widths MLX serves a short query at with the kernels
whose key-length classes the chain's attention width relies on.  The sampled
reader needs the compact draft head, which a tiny model does not have; it is
proven on the synthetic real-geometry model (agent A's receipts
``draft-chain-v2-*`` of 10 November 2026).
"""

from __future__ import annotations

import dataclasses
import os

import mlx.core as mx
import mlx.utils
import pytest

from e2e_tiny import GREEDY, bind_runtime, generate, real_engine_available, smoke_module

import mtplx.graphbank as graphbank
from mtplx import demotions
from mtplx.engine import draft_chain

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs the GPU")

WIDTH = 64


@pytest.fixture(scope="module")
def pack():
    """The tiny pack of the site tests, with attention heads ``WIDTH`` wide."""

    import mlx_lm.models.cache as cache_module

    import mtplx.models.qwen4_exp as qwen4_exp
    from mtplx.models.qwen4_exp import Model, ModelArgs, Qwen4ExpMTP
    from mtplx.mtp_patch import validate_mtp_support

    smoke = smoke_module()
    previous_device = mx.default_device()
    mx.set_default_device(mx.gpu)
    previous_arrays_cache = qwen4_exp.ArraysCache
    qwen4_exp.ArraysCache = cache_module.ArraysCache
    mx.random.seed(0)
    args = dataclasses.replace(
        smoke._tiny_text_args(),
        head_dim=WIDTH,
        indexer_head_dim=32,
        indexer_compress_ratio=4,
        ple_layer_ids=[1],
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
    )
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=dataclasses.asdict(args)))
    model.language_model.mtp = Qwen4ExpMTP(model.language_model.args)
    model.update(
        mlx.utils.tree_map(
            lambda p: p.astype(mx.bfloat16) if p.dtype == mx.float32 else p,
            model.parameters(),
        )
    )
    model.eval()
    mx.eval(model.parameters())
    assert validate_mtp_support(model)
    rows = mx.zeros((16, args.hidden_size), dtype=mx.bfloat16)
    mx.eval(rows)

    def restore():
        qwen4_exp.ArraysCache = previous_arrays_cache
        mx.set_default_device(previous_device)

    yield smoke, model, rows, restore
    restore()


@pytest.fixture(autouse=True)
def _lane(monkeypatch):
    for name in tuple(os.environ):
        if name.startswith(("MTPLX_QWEN4_", "MTPLX_NATIVE_ENGINE")) or name in {
            "MTPLX_COMPILED_VERIFY",
            "MTPLX_STATE_REBASE_EVERY",
            "MTPLX_FAMILY_CAPTURE_COMMIT",
            "MTPLX_COMPILED_VERIFY_GROWTH_RESERVE",
        }:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    monkeypatch.setattr(graphbank, "_compiled_verify_bits_gate_ok", lambda _rt: True)
    demotions.reset()
    yield
    demotions.reset()


def _answer(pack, monkeypatch, *, chain: bool, engine: str, check: bool = False, **request):
    """One greedy answer on a fresh runtime; returns (result, chain report or None)."""

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", engine)
    monkeypatch.setenv(draft_chain.SWITCH_ENV, "1" if chain else "0")
    monkeypatch.setenv(draft_chain.ANY_GEOMETRY_ENV, "1")  # the head is 64 wide, not 256
    # With the executor off the compiled form of the function serves (a QA
    # switch: in the product such a round is the stock loop's).
    monkeypatch.setenv(draft_chain.FUNCTION_ENV, "1" if engine == "0" else "0")
    if check:
        monkeypatch.setenv(draft_chain.CHECK_ENV, "1")
    else:
        monkeypatch.delenv(draft_chain.CHECK_ENV, raising=False)
    executor = "native" if engine != "0" and real_engine_available() else "stand_in"
    rt, _site = bind_runtime(pack, monkeypatch, executor=executor)
    result = generate(pack, rt, monkeypatch, sampler=GREEDY, **request)
    served = getattr(rt, "_mtplx_native_draft_chain", None)
    return result, rt, (served.report() if served is not None else None)


def test_the_greedy_chain_gives_the_answer_of_the_stock_loop(pack, monkeypatch):
    off, _rt, none = _answer(pack, monkeypatch, chain=False, engine="0")
    assert none is None
    on, _rt, report = _answer(pack, monkeypatch, chain=True, engine="0")
    assert report is not None and report["served"] > 0, report
    assert report.get("greedy", 0) == report["served"], report
    assert on.tokens == off.tokens
    for count in ("drafted_tokens", "accepted_drafts", "rejected_drafts"):
        assert getattr(on.stats, count) == getattr(off.stats, count), count


def test_every_round_is_the_stock_round_bit_for_bit(pack, monkeypatch):
    off, _rt, _ = _answer(pack, monkeypatch, chain=False, engine="0", max_tokens=96)
    on, _rt, report = _answer(pack, monkeypatch, chain=True, engine="0", check=True, max_tokens=96)
    assert on.tokens == off.tokens
    assert report["checked"] == report["served"] > 0, report
    assert not report.get("check_mismatches"), report.get("mismatches")


@pytest.mark.skipif(not real_engine_available(), reason="the compiled executor is not built")
def test_rounds_are_native_replays_with_the_executor_on(pack, monkeypatch):
    off, _rt, _ = _answer(pack, monkeypatch, chain=False, engine="0", max_tokens=96)
    on, rt, report = _answer(pack, monkeypatch, chain=True, engine="auto", max_tokens=96)
    assert on.tokens == off.tokens
    assert report["native"] > 0, report
    site = rt._mtplx_native_draft_chain._site.report()
    assert site["programs_refused"] == {}, site["programs_refused"]
    assert site["native"] == report["native"]
    # A round the site does not take is the stock loop's, not the function's:
    # only the rounds that record, seal or check a program ran the function.
    assert report["served"] - report["native"] <= 6, report
    assert report["declined"].get("site_declines", 0) > 0, report


def test_a_cancelled_answer_leaves_the_next_one_unchanged(pack, monkeypatch):
    class Cancelled(Exception):
        pass

    off, _rt, _ = _answer(pack, monkeypatch, chain=False, engine="0")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "auto" if real_engine_available() else "0")
    monkeypatch.setenv(draft_chain.SWITCH_ENV, "1")
    monkeypatch.setenv(draft_chain.ANY_GEOMETRY_ENV, "1")
    monkeypatch.setenv(draft_chain.FUNCTION_ENV, "1")
    executor = "native" if real_engine_available() else "stand_in"
    rt, _site = bind_runtime(pack, monkeypatch, executor=executor)
    for cancel_after in (2, 5, 17):
        seen = []

        def callback(*args, **kwargs):
            seen.append(1)
            if len(seen) >= cancel_after:
                raise Cancelled()

        with pytest.raises(Cancelled):
            generate(pack, rt, monkeypatch, sampler=GREEDY, token_callback=callback)
    after = generate(pack, rt, monkeypatch, sampler=GREEDY)
    assert after.tokens == off.tokens
    report = rt._mtplx_native_draft_chain.report()
    assert report["served"] > 0 and not report.get("replay_lost"), report
