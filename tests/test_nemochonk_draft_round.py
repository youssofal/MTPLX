# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Nano's drafting round: the draft vocabulary, the history a rollout adds itself,
and a check that follows its drafts on the GPU."""

import pathlib
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.engine.site import load_early
from mtplx.kernels import nemochonk_draft_vocab as vocab
from mtplx.kernels import sampler_law
from mtplx.nemochonk_draft_program import (
    Behind,
    DeviceProposals,
    NemoChonkDraftProgram,
    OpenRollout,
)
from mtplx.sampling import SamplerConfig
from tests.test_v33_n11_nemochonk_cell4_fixes import _make_random_nano, _tiny_nano_args

load_early()
SAMPLER = SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005)  # Nano's own
GREEDY = SamplerConfig(temperature=0.0)
CLIENTS = SamplerConfig(temperature=0.7, top_p=0.9, top_k=40, min_p=0.02)
SHAPED = SamplerConfig(temperature=0.9, top_p=0.95, top_k=0, presence_penalty=0.6, frequency_penalty=0.2,
                       repetition_penalty=1.1, logit_bias=((7, 2.0), (9, -100.0)))
SHAPED_GREEDY = SamplerConfig(temperature=0.0, repetition_penalty=1.2, presence_penalty=0.3)


@pytest.fixture
def on_cpu():
    """The processor alone."""
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(before)


@pytest.mark.parametrize("kept", [0, 1, 2])
@pytest.mark.parametrize("sampler", [SAMPLER, GREEDY, CLIENTS])
def test_a_rollout_that_adds_the_kept_rows_matches_one_after_an_append(on_cpu, kept, sampler):
    """Also when the kept count and the token come as arrays, before the host knows them."""
    args = _tiny_nano_args(pattern="M-*E", mtp_layers=1)
    model = _make_random_nano(args)
    program = NemoChonkDraftProgram(SimpleNamespace(model=model, backend_id="nemochonk"), native=False)
    hidden = mx.random.normal((1, 5, args.hidden_size)) * 0.2
    rows = mx.random.normal((1, 3, args.hidden_size)) * 0.2
    tokens = [7, 9][:kept]

    def drafts(resume):
        cache = model.make_mtp_cache()
        mx.eval(model.mtp_update_cache(hidden, mx.array([[1, 2, 3, 4, 5]]), mtp_cache=cache), *cache[0].state_leaves)
        if resume is None and kept:
            model.mtp_update_cache(rows[:, :kept], mx.array([tokens]), mtp_cache=cache)
        if isinstance(resume, Behind):
            cache[0].promote_tensor_offset(64)
        mx.eval(*cache[0].state_leaves)
        out = program.rollout(
            rows[:, kept : kept + 1] if resume is None else None, 11, cache, 2, draft_sampler=sampler,
            uniforms=[0.3, 0.7], return_distributions=True, resume=resume, lead=isinstance(resume, Behind),
        )
        if isinstance(resume, Behind):
            assert isinstance(out, OpenRollout) and cache[0].offset == 5 == int(cache[0]._offset_arr)
            assert out.window.tolist() == [[11, *out.read()[0]]]
            out.settle(kept)
            out = out.read()
        # The history ends behind the primary, whichever way it got there.
        assert cache[0].offset == 5 + kept + 1 == int(cache[0]._offset_arr)
        return out[0], [d.probs for d in out[1]], np.asarray(cache[0].kv_cache[:, : cache[0].offset + 1])

    want = drafts(None)
    behind = Behind(rows, mx.array([[0, 7, 9]], dtype=mx.int32), mx.array(kept, dtype=mx.int32), mx.array(11, dtype=mx.int32))
    for got in (drafts((rows, tokens)), drafts(behind)):
        assert got[0] == want[0]
        for a, b in zip(got[1], want[1]):
            np.testing.assert_allclose(a, b, atol=1e-5)
        np.testing.assert_allclose(got[2], want[2], atol=1e-5)


@pytest.mark.parametrize("leave", ["skip", "drop"])
def test_drafts_that_are_dropped_leave_the_history_its_position(on_cpu, leave):
    """A recorded program may reuse the memory of its position input: the history must not share it."""
    args = _tiny_nano_args(pattern="M-*E", mtp_layers=1)
    model = _make_random_nano(args)

    class Reusing(_LiveSite):
        def begin(self, key, inputs, **_kw):
            outputs = list(self.fn(*inputs))
            mx.eval(*outputs)
            np.array(inputs[-1], copy=False)[...] = 1065353216  # any value that is not a position
            return SimpleNamespace(native=True, outputs=outputs, finish=lambda outputs: None)

    program = NemoChonkDraftProgram(SimpleNamespace(model=model, backend_id="nemochonk"), native=False)
    site = Reusing(SimpleNamespace(leads=[], finish_leads=lambda through=None: 0.0))
    program._native_enabled, program._site, build = True, site, program._get_rollout_program

    def built(*a, **kw):
        site.fn, host = build(*a, **kw)
        return site.fn, host

    program._get_rollout_program = built
    cache = model.make_mtp_cache()
    model.mtp_update_cache(mx.random.normal((1, 5, args.hidden_size)), mx.array([[1, 2, 3, 4, 5]]), mtp_cache=cache)
    cache[0].promote_tensor_offset(64)
    mx.eval(*cache[0].state_leaves)
    rows = mx.random.normal((1, 3, args.hidden_size))
    behind = Behind(rows, mx.array([[0, 7, 9]], dtype=mx.int32), mx.array(1, dtype=mx.int32), mx.array(11, dtype=mx.int32))
    out = program.rollout(None, 11, cache, 2, draft_sampler=SAMPLER, uniforms=[0.3, 0.7], resume=behind, lead=True)
    program._ahead = (out, (1, 11))
    getattr(program, leave)()
    assert cache[0].offset == 5 == int(cache[0]._offset_arr)


class _LiveSite:
    """A replay site whose program is live from the first call: it runs the function itself."""

    def __init__(self, engine, recorded=0):
        self._engine, self.counters, self.fn = engine, {"calls": 0, "native": 0, "native_calls": 0, "fallback": {}}, None
        self.recorded = recorded  # the calls it leaves to the library first

    def begin(self, key, inputs, **_kw):
        if self.recorded > self.counters["fallback"].get("recording", 0):
            self.counters["fallback"]["recording"] = self.counters["fallback"].get("recording", 0) + 1
            return SimpleNamespace(native=False, outputs=None, finish=lambda outputs: mx.eval(*outputs))
        for name in ("calls", "native", "native_calls"):
            self.counters[name] += 1
        return SimpleNamespace(native=True, outputs=list(self.fn(*inputs)), finish=lambda outputs: mx.eval(*outputs))

    declined = quiet_start = lambda self, *a: False
    plan = lambda self, *a, **kw: True
    snapshot = report = lambda self, **kw: {}


@pytest.mark.parametrize("sampler, seed, tokens, stop, traced", [
    (SAMPLER, 5, 60, (), True), (SAMPLER, 9, 300, (9,), False), (SAMPLER, 7, 1100, (), False),
    (GREEDY, 5, 60, (), True), (CLIENTS, 5, 60, (), False), (SHAPED, 5, 60, (), True), (SHAPED_GREEDY, 5, 60, (), False),
])
def test_drafts_started_ahead_give_the_same_answer(on_cpu, monkeypatch, sampler, seed, tokens, stop, traced):
    """Same tokens and the same caches left behind, over a stop token and a draft cache that has to grow.

    A traced answer drafts ahead as well, and its events hold every round's drafts. Whatever the setting."""
    from mtplx import generation, nemochonk_draft_program as ndp
    from mtplx.models.nemochonk import NemoChonkDSACache, nemochonk_reference_mode
    from mtplx.runtime import MTPContract, MTPLXRuntime

    args = _tiny_nano_args(pattern="M-*E", mtp_layers=1)
    model = _make_random_nano(args, seed=911)
    tokenizer = SimpleNamespace(eos_token_id=0, eos_token_ids={0}, encode=lambda t: [3, 9, 1, 5], decode=lambda ids, **kw: "")
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "on")
    claimed = []

    def answer(live):
        rt = MTPLXRuntime(model, tokenizer, pathlib.Path("."), True, MTPContract(), backend_id="nemochonk", config={})

        def for_request(rt, **_kw):
            program = NemoChonkDraftProgram(rt, native=False)
            if live:
                engine = SimpleNamespace(leads=[], finish_leads=lambda through=None: 0.0)
                program._native_enabled, program._site, accept = True, _LiveSite(engine), _LiveSite(engine, recorded=2)
                accept.fn = generation._nemochonk_accept_round
                build, claim = program._get_rollout_program, program.claim

                def built(*a, **kw):
                    program._site.fn, host = build(*a, **kw)
                    return program._site.fn, host

                def noted(kept, token):
                    rollout = claim(kept, token)
                    claimed.append(None if rollout is None else kept)
                    return rollout

                program._get_rollout_program, program.claim = built, noted
                monkeypatch.setattr(ndp, "accept_site", lambda _rt: accept)
            else:  # every draft is on the host before its check
                rollout = program.rollout
                program.rollout = lambda *a, **kw: rollout(*a, **{**kw, "lead": False})
            return program

        monkeypatch.setattr(ndp, "for_request", for_request)
        monkeypatch.setenv("MTPLX_DROP_EVENTS", str(int(not traced)))
        with nemochonk_reference_mode():
            return generation.generate_mtpk(
                rt, [3, 9, 1, 5], max_tokens=tokens, sampler=sampler, draft_sampler=sampler, speculative_depth=2,
                seed=seed, stop_token_ids=set(stop), verify_strategy="capture_commit", mtp_cache_policy="persistent",
                mtp_history_policy="committed", mtp_hidden_variant="post_norm", capture_final_state=True,
            )

    def kept_rows(state):
        for cache in (*state.final_committed_mtp_cache, *state.final_trunk_cache):
            rows = cache.offset if isinstance(cache, NemoChonkDSACache) else None
            yield from (np.asarray(leaf[:, :rows]) for leaf in cache.state)

    plain, live = answer(False), answer(True)
    assert live.tokens == plain.tokens and (len(live.tokens) == tokens or live.tokens[-1] in stop)
    assert live.stats.accepted_by_depth == plain.stats.accepted_by_depth
    for a, b in zip(kept_rows(plain.final_state), kept_rows(live.final_state), strict=True):
        np.testing.assert_array_equal(a, b)
    # Nearly every round took over drafts the round before had started: all but the first three and those that begin
    # within six tokens of the end. At temperature 0 this untrained model keeps no draft, so that is six rounds.
    if sampler.temperature > 0:
        assert {0, 1, 2} <= set(claimed) and claimed.count(None) <= 7
    else:
        assert set(claimed) > {None} and claimed.count(None) <= 9
    # The two acceptances the library ran are named, and no early drafts follow them.
    assert live.stats.v3_runtime_receipt["decline_counters"]["native_site:accept:recording"] == 2
    if traced:
        drafts = [[(d["depth"], d["token"], d.get("accepted")) for d in e["drafts"]] for e in live.stats.events]
        assert drafts == [[(d["depth"], d["token"], d.get("accepted")) for d in e["drafts"]] for e in plain.stats.events]
        assert sum(map(len, drafts)) == sum(live.stats.drafted_by_depth) > 0


@pytest.mark.parametrize("sampler, first", [
    (SAMPLER, [(None, 3), (3, 3), (-6, -6), (3, 2)]), (GREEDY, [(None, 3), (3, 3), (-3, -3), (3, 2)]),
])
def test_the_start_rehearses_the_copied_round_before_the_rare_ones(on_cpu, monkeypatch, sampler, first):
    """Time runs out on the rare widths, the last round of an answer. Copied text is checked at one width only, at
    temperature 0 that of a drafted round."""
    from mtplx import generation, rehearsal
    from mtplx.models.nemochonk import nemochonk_reference_mode
    from mtplx.runtime import MTPContract, MTPLXRuntime

    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "on")
    tokenizer = SimpleNamespace(eos_token_id=0, eos_token_ids={0}, encode=lambda t: [3, 9, 1, 5], decode=lambda ids, **kw: "")
    rt = MTPLXRuntime(_make_random_nano(_tiny_nano_args(pattern="M-*E", mtp_layers=1)), tokenizer, pathlib.Path("."), True,
                      MTPContract(), backend_id="nemochonk", config={})
    with nemochonk_reference_mode(), rehearsal.rehearsing(0, seconds=0.0) as start:
        generation.generate_mtpk(
            rt, [3, 9, 1, 5], max_tokens=64, sampler=sampler, draft_sampler=sampler, speculative_depth=2,
            verify_strategy="capture_commit", mtp_cache_policy="persistent", mtp_history_policy="committed",
        )
    assert list(start.walk.left)[:4] == first


def test_the_start_can_lay_a_short_chat_out_past_the_length_where_nano_reads_selected_rows(on_cpu, monkeypatch):
    """A first answer goes over 2,048 tokens before the server was ever idle: the start proves that check ahead."""
    from mtplx import generation, graphbank, rehearsal
    from mtplx.models.nemochonk import NemoChonkDSACache, nemochonk_reference_mode
    from mtplx.runtime import MTPContract, MTPLXRuntime

    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "on")
    tokenizer = SimpleNamespace(eos_token_id=0, eos_token_ids={0}, encode=lambda t: [3, 9, 1, 5], decode=lambda ids, **kw: "")
    rt = MTPLXRuntime(_make_random_nano(_tiny_nano_args(pattern="M-*E", mtp_layers=1)), tokenizer, pathlib.Path("."), True,
                      MTPContract(), backend_id="nemochonk", config={})
    rows, promote = set(), NemoChonkDSACache.promote_tensor_offset
    monkeypatch.setattr(NemoChonkDSACache, "promote_tensor_offset", lambda self, size, *a: rows.add(size) or promote(self, size, *a))
    with nemochonk_reference_mode(), rehearsal.rehearsing(2696, seconds=5.0) as start:
        generation.generate_mtpk(
            rt, [3, 9, 1, 5] * 6, max_tokens=64, sampler=SAMPLER, draft_sampler=SAMPLER, speculative_depth=2,
            verify_strategy="capture_commit", mtp_cache_policy="persistent", mtp_history_policy="committed",
        )
    assert start.held == 2696 and rows == {graphbank.sparse_rows(2696)} == {16384}


# A custom kernel runs on the GPU in a run pinned to the processor too, and several of these hold it for seconds.
gpu = pytest.mark.skipif(not mx.metal.is_available() or mx.default_device() != mx.gpu, reason="needs a GPU")


@gpu
def test_the_draft_vocabulary_finds_the_likely_tokens_and_their_real_logits():
    tokens = 8192
    dense = mx.random.normal((tokens, vocab.WIDTH), key=mx.random.key(4)) * 0.02 + 0.01
    packed = tuple(a.astype(mx.bfloat16) if a.dtype == mx.float32 else a for a in mx.quantize(dense, 64, 4))
    assert vocab.supported(*packed, 64, 4)
    table = vocab.build(*packed)
    real = mx.dequantize(*packed, group_size=64, bits=4).astype(mx.float32)
    for seed in range(8):
        # A hidden row that points at a few tokens, as a trained head's does.
        pull = mx.random.normal((3, 1), key=mx.random.key(90 + seed)) + 3.0
        x = mx.sum(pull * real[mx.array([5, 700 + seed, tokens - 1 - seed])], axis=0)
        x = (x + 0.02 * mx.random.normal((vocab.WIDTH,), key=mx.random.key(seed))).astype(mx.bfloat16)
        exact = np.asarray(real @ x.astype(mx.float32))
        ids, logits = (np.asarray(a) for a in vocab.top64(x, table, *packed))
        assert len(set(ids.tolist())) == 64 and (np.diff(logits) <= 0).all()
        np.testing.assert_allclose(logits, exact[ids], rtol=2e-4, atol=2e-3)
        assert set(np.argsort(-exact)[:3]) <= set(ids[:8].tolist())


@gpu
def test_a_replay_follows_its_lead_on_the_gpu_and_mlx_waits_for_one_nothing_followed():
    from mtplx.engine import runtime
    from mtplx.engine.selftest import bits, record

    if not runtime.available():
        pytest.skip(runtime.unavailable())
    engine = runtime.engine()
    key = lambda seed: [mx.random.normal((256, 256), key=mx.random.key(seed))]

    def first(a):
        for _ in range(12):
            a = mx.softmax(a @ a.T, axis=-1)
        return [a]

    second = lambda a: [mx.tanh(a @ a) + 1.0]
    lead, *_ = record(engine, first, key, name="lead")
    follow, *_ = record(engine, second, key, name="follow")
    for seed in range(20, 26):
        x = key(seed)
        mx.eval(*x)
        want = second(*first(*x))
        mx.eval(*want)
        led, reason = engine.lead(lead, x)
        assert reason == "" and id(led[0]) in engine.leads[0][1]
        got, reason = engine.try_run(follow, led)
        assert reason == "" and bits(got[0]) == bits(want[0])
        engine.finish_leads()
        assert not engine.leads
        # Handed to MLX instead: its work waits for the lead by itself.
        led, reason = engine.lead(lead, x)
        assert reason == ""
        assert bits(second(*led)[0]) == bits(want[0])
        engine.finish_leads()


@gpu
def test_a_chain_of_leads_runs_on_without_the_host_and_reuses_its_programs():
    from mtplx.engine import runtime
    from mtplx.engine.selftest import bits, record

    if not runtime.available():
        pytest.skip(runtime.unavailable())
    engine = runtime.engine()
    key = lambda seed: [mx.random.normal((128, 128), key=mx.random.key(seed))]
    steps = [lambda a: [mx.softmax(a @ a.T, axis=-1)], lambda a: [mx.tanh(a @ a) + 1.0], lambda a: [a / (1.0 + mx.abs(a))]]
    programs = [record(engine, step, key, name=f"chain{i}")[0] for i, step in enumerate(steps)]
    owners = [SimpleNamespace(gpu_ns=[]) for _ in steps]
    for owner in owners:
        owner.count_lead = lambda run, to=owner.gpu_ns: to.append(run["gpu_ns"])
    x = key(31)
    want = x
    for i in range(60):
        want = steps[i % 3](*want)
        mx.eval(*want)
    for i in range(60):
        # As a round does: a program goes again once its last run is done,
        # with the two behind that one still open.
        engine.finish_leads(owners[i % 3])
        x, reason = engine.lead(programs[i % 3], x, owner=owners[i % 3])
        assert reason == "" and len(engine.leads) <= 3
    engine.finish_leads()
    assert bits(x[0]) == bits(want[0]) and all(len(o.gpu_ns) == 20 and min(o.gpu_ns) > 0 for o in owners)


@gpu
def test_a_lead_waits_for_a_gpu_that_is_busy_for_seconds():
    """Another program can hold the GPU for longer than the engine's plain limit of 2 s."""
    import time

    from mtplx.engine import runtime
    from mtplx.engine.selftest import record

    if not runtime.available():
        pytest.skip(runtime.unavailable())
    engine = runtime.engine()
    spin = mx.fast.metal_kernel(
        name="lead_patience_spin", input_names=["x", "count"], output_names=["y"],
        source="""
            uint i = thread_position_in_grid.x; float acc = x[i];
            for (uint k = 0, n = uint(count[0]); k < n; ++k) acc = acc * 1.0000001f + 1e-7f * float(k & 7u);
            y[i] = acc;""",
    )

    def busy(x, count):
        return list(spin(inputs=[x, count], grid=(x.size, 1, 1), threadgroup=(64, 1, 1), output_shapes=[x.shape], output_dtypes=[mx.float32]))

    def inputs(count):
        made = [mx.random.normal((4096,), key=mx.random.key(3)), mx.array([count], dtype=mx.float32)]
        mx.eval(*made)
        return made

    def seconds(count):
        started = time.perf_counter()
        mx.eval(*busy(*inputs(count)))
        return time.perf_counter() - started

    program, *_ = record(engine, busy, lambda _seed: inputs(64.0), name="patience")
    count = 2e6
    while seconds(count) < 0.1 and count < 1e9:
        count *= 4
    count = min(4e9, count * 2.6 / min(seconds(count), seconds(count)))
    engine.run_patient(program, inputs(64.0))  # its best time is now far below a second, as a round's is
    started = time.perf_counter()
    _, reason = engine.lead(program, inputs(count))
    assert reason == ""
    engine.finish_leads()
    assert time.perf_counter() - started > 2.0


@gpu
def test_acceptance_rewinds_the_recurrent_layers_to_the_rows_it_kept():
    from mtplx.generation import _nemochonk_accept_round
    from mtplx.kernels.nemochonk_gdp import gdp_rollback_o1
    from mtplx.models.nemochonk import NemoChonkGDPCache
    vocab_size, drafts = 512, 2
    ids = mx.arange(drafts * 64, dtype=mx.int32).reshape(drafts, 64)
    probs = mx.full((drafts, 64), 1 / 64, dtype=mx.float32)
    program = NemoChonkDraftProgram(SimpleNamespace(model=None, backend_id="nemochonk"), native=False)
    for wanted in (0, 1, 2):
        # The check puts all its weight on the drafts it is meant to keep.
        tokens = [int(ids[0, 3]), int(ids[1, 9])]
        targets = [tokens[0] if wanted > 0 else 500, tokens[1] if wanted > 1 else 501, 502]
        logits = mx.full((1, 3, vocab_size), -30.0).at[0, mx.arange(3), mx.array(targets)].add(60.0)
        cache = NemoChonkGDPCache(num_v_heads=2, v_head_dim=8, qk_head_dim=8, conv_dim=16, conv_kernel_size=4)
        cache.ssm_snapshots = mx.random.normal((1, 4, 2, 8, 8), key=mx.random.key(wanted))
        cache.conv_history = mx.random.normal((1, 6, 16), key=mx.random.key(9)).astype(mx.bfloat16)
        cache.last_step_tokens = cache.offset = 3
        want = gdp_rollback_o1(cache.ssm_snapshots, wanted + 1, conv_history=cache.conv_history, conv_state_len=3)
        window = mx.array([[1, *tokens]], dtype=mx.int32)
        drafted = OpenRollout(window, DeviceProposals(window[0, 1:], ids, probs), None, None, "")
        out, _, declined = program.accept(
            _nemochonk_accept_round, logits, None, drafted, [0.5, 0.5, 0.5], [None, cache], committed=100,
            law=sampler_law.laws([SAMPLER]), shape=sampler_law.Shape(SAMPLER, [], vocab_size).told([1]),
        )
        assert len(out) == 4 and int(out[0]) == wanted and int(out[1]) == targets[wanted] and int(out[3]) == 1
        assert declined == "compiled"
        state = cache.rewound[2]
        cache.trim(2 - wanted)
        if wanted < 2:
            assert cache.ssm_state is state and cache.rewound is None
            assert mx.array_equal(state, want[0]) and mx.array_equal(cache.conv_state, want[1])
        assert cache.offset == wanted + 1
