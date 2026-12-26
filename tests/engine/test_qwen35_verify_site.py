"""The 35B-A3B's verify forward on the native engine, inside the real generation loop.

On the tiny Qwen3.5-MoE of ``tests/a3b_tiny_synth.py`` (three gated delta-net
layers and one full-attention layer, routed and shared experts, 4-bit, a
one-layer MoE draft head), driven through ``generation.generate_mtpk`` on the
generic compiled verify bank (``capture_commit``, ``MTPLX_COMPILED_VERIFY=1``):

* engine off and on give the same tokens and the same verify logits and hidden
  rows in every round, bit for bit;
* with the engine on, the site takes the calls once a geometry has been
  recorded twice, sealed and checked, and nothing it records is refused;
* a second request of the same shape replays the first one's program;
* a long answer grows the bank in steps and never leaves the compiled lane;
* an image turn, roped at its grid positions, takes the site with its delta.

Each case runs against the compiled executor when it is built and against the
stand-in that replays by calling the compiled MLX function again (see
``e2e_tiny.ReplayByFunction``). Sampled at the family's settings (0.6, 0.95,
20); greedy is an extra arm.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

pytest.importorskip("mlx_lm.models.qwen3_5_moe")

from e2e_tiny import ReplayByFunction, native_report, real_engine_available  # noqa: E402

import mtplx.graphbank as graphbank  # noqa: E402
from mtplx import demotions, generation  # noqa: E402
from mtplx.engine import sites_qwen35, sites_qwen4  # noqa: E402
from mtplx.engine.site import ReplaySite  # noqa: E402
from mtplx.graphbank import VERIFY_SPEC_KIND_FULL_ATTN, VERIFY_SPEC_KIND_GDN  # noqa: E402
from mtplx.mtp_patch import MTPContract  # noqa: E402
from mtplx.runtime import MTPLXRuntime  # noqa: E402
from mtplx.sampling import SamplerConfig  # noqa: E402
from mtplx.vision.splice import VisionSplice  # noqa: E402
from tests import dense_mrope_synth as dsynth  # noqa: E402
from tests.a3b_tiny_synth import prompt, tiny_model, tiny_model_with_draft_head  # noqa: E402

gpu = pytest.mark.skipif(
    not mx.metal.is_available(), reason="bfloat16 expert gathers need the GPU"
)

FAMILY = SamplerConfig(temperature=0.6, top_p=0.95, top_k=20)
GREEDY = SamplerConfig(temperature=0.0, top_p=1.0, top_k=0)
SEED = 11
MAX_TOKENS = 64
# What a call of the site's lifecycle is counted as when MLX serves it.
LIFECYCLE = {"warming", "key_new", "recording", "sealing", "verifying"}

EXECUTORS = [
    "stand_in",
    pytest.param(
        "native",
        marks=pytest.mark.skipif(not real_engine_available(), reason="the compiled executor is not built"),
    ),
]


class _Tokenizer:
    def decode(self, ids):
        return " ".join(str(int(i)) for i in ids)


@pytest.fixture(scope="module")
def runtime(tmp_path_factory):
    model = tiny_model_with_draft_head(tmp_path_factory.mktemp("qwen35-site-head"))
    return MTPLXRuntime(
        model=model,
        tokenizer=_Tokenizer(),
        model_path=Path("models/tiny-a3b-native-verify"),
        mtp_enabled=True,
        contract=MTPContract(),
    )


@pytest.fixture(scope="module")
def image_runtime(tmp_path_factory):
    """The tiny MoE as a vision pack of it loads: the product's attention hook
    (a cache that owns a rotary origin rotates at it) and the image position
    adapter (``mtplx.dense_mrope``) installed."""

    from mtplx.attention_split import configure_split_full_attention
    from mtplx.dense_mrope import configure_dense_mrope

    model = tiny_model_with_draft_head(tmp_path_factory.mktemp("qwen35-site-image-head"), seed=1)
    configure_split_full_attention(model)
    install = configure_dense_mrope(model, dsynth.pack_config(model_type="qwen3_5_moe"))
    assert install is not None and install.installed, install
    assert install.trunk_layers == 1 and install.mtp_layers == 1
    return MTPLXRuntime(
        model=model,
        tokenizer=_Tokenizer(),
        model_path=Path("models/tiny-a3b-native-verify-image"),
        mtp_enabled=True,
        contract=MTPContract(),
    )


@pytest.fixture(autouse=True)
def _lane(monkeypatch):
    for name in tuple(os.environ):
        if name.startswith("MTPLX_NATIVE_ENGINE") or name.startswith("MTPLX_COMPILED_VERIFY"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "1")
    # These tests count a geometry's calls: record on its second call, and
    # from an answer's first token (the product waits 24 calls and 96 tokens).
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    # Prompt-lookup drafting adds windows of other widths; the case that keeps
    # it on says so.
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    demotions.reset()
    yield
    demotions.reset()


def _fresh_site(rt, monkeypatch, executor: str) -> ReplaySite:
    """A new site on the runtime (programs belong to the runtime, so each test
    starts from none), with the chosen executor."""

    monkeypatch.setattr(rt, sites_qwen35._ATTRIBUTE, None, raising=False)
    if executor == "native":
        return sites_qwen35.verify_site(rt)
    holder: dict[str, Any] = {}
    site = ReplaySite(sites_qwen35.VERIFY, engine=ReplayByFunction(holder), log=lambda line: None)
    setattr(rt, sites_qwen35._ATTRIBUTE, site)
    sites_qwen4._SITES.add(site)
    real = graphbank.CompiledVerifyBank._verify_program

    def remember(bank, key, length, hidden_variant):
        holder["fn"] = real(bank, key, length, hidden_variant)
        return holder["fn"]

    monkeypatch.setattr(graphbank.CompiledVerifyBank, "_verify_program", remember)
    return site


class _RoundTap:
    """A hash of every verify round's logits and hidden rows, in order."""

    def __init__(self, monkeypatch):
        self.rounds: list[str] = []
        real = graphbank.CompiledVerifyBank.forward_ar_capture
        tap = self

        def tapped(bank, *args, **kwargs):
            logits, hidden, captures = real(bank, *args, **kwargs)
            mx.eval(logits, hidden)
            digest = hashlib.blake2b(digest_size=12)
            for array in (logits, hidden):
                digest.update(np.asarray(array.astype(mx.float32)).tobytes())
            tap.rounds.append(digest.hexdigest())
            return logits, hidden, captures

        monkeypatch.setattr(graphbank.CompiledVerifyBank, "forward_ar_capture", tapped)

    def take(self) -> list[str]:
        rounds, self.rounds = self.rounds, []
        return rounds


def _image_turn() -> tuple[list[int], VisionSplice]:
    """The image prompt of the dense position tests (a 2 x 3 image after
    three tokens), its rows and its grid positions, as the serve layer
    builds them."""

    rows = (mx.random.normal((6, 128), key=mx.random.key(5)) * 0.05).astype(mx.bfloat16)
    splice = VisionSplice(
        image_pad_token_id=dsynth.PAD,
        embeddings=rows,
        image_digests=(1,),
        pad_counts=(6,),
        image_grids=(dsynth.GRID,),
        dense_mrope=dsynth.position_state(),
    )
    return list(dsynth.PROMPT), splice


def _answer(rt, *, sampler=FAMILY, seed=SEED, max_tokens=MAX_TOKENS, image=False, prompt_tokens=48):
    ids, splice = _image_turn() if image else (prompt(prompt_tokens), None)
    return generation.generate_mtpk(
        rt,
        ids,
        max_tokens=max_tokens,
        sampler=sampler,
        draft_sampler=sampler,
        speculative_depth=3,
        seed=seed,
        mtp_cache_policy="persistent",
        mtp_history_policy="committed",
        verify_strategy="capture_commit",
        stop_token_ids=set(),
        vision_splice=splice,
    )


def _bank(result) -> dict:
    return (result.stats.graphbank or {}).get("compiled_verify") or {}


def _reference(rt, monkeypatch, tap, **request):
    """The same request with the engine switched off: today's path."""

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    monkeypatch.setattr(rt, sites_qwen35._ATTRIBUTE, None, raising=False)
    result = _answer(rt, **request)
    report = native_report(result)
    assert report["native"] == 0 and set(report["fallback"]) == {"disabled"}
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE")
    return result, tap.take()


def test_the_site_serves_hybrid_expert_trunks_of_ordinary_attention_only(runtime):
    assert sites_qwen35.serves(runtime)
    layers = runtime.model.language_model.model.layers

    def wrapped(trunk_layers):
        return SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=trunk_layers))))

    # Flash-Next's shape: the same mix of recurrent and attention layers and
    # routed experts, with its own (sparse) attention module.
    other_attention = [
        layer if layer.is_linear else SimpleNamespace(is_linear=False, self_attn=object(), mlp=layer.mlp)
        for layer in layers
    ]
    assert not sites_qwen35.serves(wrapped(other_attention))
    # Every layer recurrent, or no experts: not this site's model.
    assert not sites_qwen35.serves(wrapped([layer for layer in layers if layer.is_linear]))
    assert not sites_qwen35.serves(SimpleNamespace(model=tiny_model(dense=True)))
    assert not sites_qwen35.serves(SimpleNamespace(model=None))


def test_the_windows_are_the_keys_and_values_of_full_attention_layers():
    spec = [
        (0, VERIFY_SPEC_KIND_GDN, 2),
        (1, VERIFY_SPEC_KIND_GDN, 2),
        (2, VERIFY_SPEC_KIND_GDN, 2),
        (3, VERIFY_SPEC_KIND_FULL_ATTN, 3),
        (4, VERIFY_SPEC_KIND_GDN, 2),
        (5, VERIFY_SPEC_KIND_FULL_ATTN, 3),
    ]
    # Inputs: the token rows, then the state leaves in the spec's order.
    assert sites_qwen35.windows(spec, 1, 4, first_output=26) == [
        (7, 2, 9, 4, 32), (8, 2, 9, 4, 33), (12, 2, 14, 4, 37), (13, 2, 14, 4, 38),
    ]
    # A full-attention layer with other leaves than keys, values, offset is not a window.
    assert sites_qwen35.windows([(0, VERIFY_SPEC_KIND_FULL_ATTN, 2)], 1, 4, first_output=2) == []


@gpu
@pytest.mark.skipif(not real_engine_available(), reason="the compiled executor is not built")
@pytest.mark.parametrize("image,sampler", [(False, GREEDY), (True, FAMILY)], ids=["text_greedy", "image_sampled"])
def test_dense_verify_replays_the_entire_step(tmp_path, monkeypatch, image, sampler):
    from mtplx.attention_split import configure_split_full_attention
    from mtplx.dense_mrope import configure_dense_mrope

    model = tiny_model_with_draft_head(tmp_path, dense=True)
    configure_split_full_attention(model)
    if image:
        assert configure_dense_mrope(model, dsynth.pack_config()).installed
    rt = MTPLXRuntime(model, _Tokenizer(), tmp_path, True, MTPContract())
    assert sites_qwen35.serves_dense(model)
    rt.dense_verify_default = True
    tap = _RoundTap(monkeypatch)
    request = dict(image=image, sampler=sampler)
    off, reference = _reference(rt, monkeypatch, tap, **request)
    sites_qwen35.verify_site(rt, dense=True)
    on = _answer(rt, **request)
    assert on.tokens == off.tokens and tap.take() == reference
    report = native_report(on)
    assert report["native"] > 0 and report["programs_refused"] == {}
    assert report["calls"] == _bank(on)["compiled_calls"]
    assert sum(report["fallback"].values()) + report["native"] == report["calls"]
    assert _bank(on)["rope_delta_input"] == image


@pytest.mark.parametrize("shape,dtype,split", [
    ((4096, 12288), mx.float16, 64), ((4096, 12288), mx.bfloat16, None), ((2560, 9216), mx.float16, None),
])
def test_dense_submission_uses_the_proven_shape_and_actual_activation_type(shape, dtype, split):
    args = SimpleNamespace(hidden_size=shape[0], intermediate_size=shape[1])
    text = SimpleNamespace(args=args, model=SimpleNamespace(norm=SimpleNamespace(weight=mx.ones((1,), dtype))))
    owner = SimpleNamespace(language_model=text)
    assert sites_qwen35._dense_submission_size(owner) == split


def _is_draft_reason(key: str) -> bool:
    return key.startswith(("draft_", "exact_draft_step_", "exact_proposal_chain_")) or key in {
        "greedy_chain_eager",
        "sampled_chain_eager",
        "vocab_guard_full",
    }


@gpu
@pytest.mark.skipif(not real_engine_available(), reason="the compiled executor is not built")
@pytest.mark.parametrize("dense", [False, True], ids=["routed", "dense"])
def test_a_failed_recording_closes_before_retry_and_counts_once(runtime, tmp_path, monkeypatch, dense):
    from mtplx.server.openai import _native_rounds

    if dense:
        model = tiny_model_with_draft_head(tmp_path, dense=True)
        runtime = MTPLXRuntime(model, _Tokenizer(), tmp_path, True, MTPContract(), dense_verify_default=True)
        site = sites_qwen35.verify_site(runtime, dense=True)
    else:
        site = _fresh_site(runtime, monkeypatch, "native")
    original = graphbank.CompiledVerifyBank._verify_program
    fallback = graphbank.CompiledVerifyBank._fallback
    failed = False

    def verify(bank, *args):
        function = original(bank, *args)

        def step(*operands):
            nonlocal failed
            if not failed and site._open is not None and site._open.kind == "record":
                failed = True
                raise KeyError("missing capture")
            return function(*operands)

        return step

    def retry(bank, *args, **kwargs):
        if kwargs["reason"] == "exception:KeyError":
            assert site._open is None and not site._engine.recording()
        return fallback(bank, *args, **kwargs)

    monkeypatch.setattr(graphbank.CompiledVerifyBank, "_verify_program", verify)
    monkeypatch.setattr(graphbank.CompiledVerifyBank, "_fallback", retry)
    result = _answer(runtime, sampler=GREEDY)
    rounds = _native_rounds(result.stats.to_dict())
    verify_native = int(native_report(result)["native"])
    draft_native = int(result.stats.draft_native_rounds or 0)
    verify_reasons = {k: v for k, v in rounds["mlx_reasons"].items() if not _is_draft_reason(k)}
    draft_reasons = {k: v for k, v in rounds["mlx_reasons"].items() if _is_draft_reason(k)}
    assert failed and verify_native > 0 and int(result.stats.verify_native_rounds) == verify_native
    assert rounds["native"] + rounds["mlx"] == rounds["rounds"]
    assert rounds["mlx_reasons"]["exception:KeyError"] == 1
    assert sum(verify_reasons.values()) + verify_native == rounds["rounds"]
    if draft_native > 0:
        assert rounds["native"] > 0
        assert sum(draft_reasons.values()) == rounds["rounds"] - draft_native
    else:
        assert rounds["native"] == 0
        assert sum(draft_reasons.values()) == rounds["rounds"]
    assert site.report()["abandoned"] == {"exception:KeyError": 1}


@gpu
@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("sampler", [FAMILY, GREEDY], ids=["family_sampler", "greedy"])
def test_engine_on_gives_the_tokens_and_logits_of_engine_off(runtime, monkeypatch, executor, sampler):
    tap = _RoundTap(monkeypatch)
    off, off_rounds = _reference(runtime, monkeypatch, tap, sampler=sampler)
    assert _bank(off)["compiled_calls"] >= 8  # the request ran on the compiled bank

    site = _fresh_site(runtime, monkeypatch, executor)
    on = _answer(runtime, sampler=sampler)
    assert on.tokens == off.tokens and len(on.tokens) == MAX_TOKENS
    assert tap.take() == off_rounds  # every round's logits and hidden, bit for bit
    bank, report = _bank(on), native_report(on)
    print(f"\n[qwen35-site] {executor}: {report}")
    # Every compiled verify call was the site's to count; the ones MLX served
    # are the lifecycle of each width's geometry, nothing else.
    assert report["calls"] == bank["compiled_calls"]
    assert bank["fallback_calls"] == 0
    assert set(report["fallback"]) <= LIFECYCLE
    assert report["native"] > 0 and report["programs_built"] >= 1
    assert report["programs_refused"] == {}
    assert site.report()["programs_live"] >= 1


@gpu
@pytest.mark.parametrize("executor", EXECUTORS)
def test_a_second_request_replays_the_first_ones_program(runtime, monkeypatch, executor):
    tap = _RoundTap(monkeypatch)
    off, off_rounds = _reference(runtime, monkeypatch, tap)
    _fresh_site(runtime, monkeypatch, executor)
    first = _answer(runtime)
    tap.take()
    second = _answer(runtime)
    assert first.tokens == off.tokens and second.tokens == off.tokens
    assert tap.take() == off_rounds
    report = native_report(second)
    print(f"\n[qwen35-site] second request, {executor}: {report}")
    assert report["programs_built"] == 0  # the first request's programs served
    # MLX serves at most: the first round, when it arrives as views of the
    # prefill's buffers (site.STRIDED_INPUTS), and the last rounds of the
    # budget, which draft fewer than three tokens once each per request (their
    # narrower geometries are still on their way to a program).
    assert set(report["fallback"]) <= LIFECYCLE | {"strided_inputs"}
    assert report["native"] >= report["calls"] - 4


@gpu
@pytest.mark.skipif(not real_engine_available(), reason="this proof needs the native executor")
@pytest.mark.parametrize("packings", [(5,), (6,), (8,), (4, 5, 6, 8)])
@pytest.mark.parametrize("sampler", [GREEDY, FAMILY], ids=["greedy", "native-temperature"])
def test_the_routed_bank_replays_each_actual_projection_packing(tmp_path, monkeypatch, packings, sampler):
    model = tiny_model_with_draft_head(tmp_path)
    used = []
    for _, module in model.named_modules():
        if getattr(module, "mode", None) != "affine" or not hasattr(module, "scales"):
            continue
        bits = packings[len(used) % len(packings)]
        weight = mx.dequantize(module.weight, module.scales, module.biases,
                               group_size=module.group_size, bits=module.bits)
        group = 32 if len(packings) > 1 and len(used) % 2 else 64
        module.weight, module.scales, module.biases = mx.quantize(weight, group_size=group, bits=bits)
        module.bits, module.group_size = bits, group
        used.append(bits)
    assert set(used) == set(packings)
    mx.eval(model.parameters())
    rt = MTPLXRuntime(model=model, tokenizer=_Tokenizer(), model_path=tmp_path,
                      mtp_enabled=True, contract=MTPContract())
    assert graphbank._compiled_verify_bits_gate_ok(rt)
    tap = _RoundTap(monkeypatch)
    off, hashes = _reference(rt, monkeypatch, tap, sampler=sampler)
    _batched_read(monkeypatch)
    _fresh_site(rt, monkeypatch, "native")
    on = _answer(rt, sampler=sampler)
    assert on.tokens == off.tokens and tap.take() == hashes
    report = native_report(on)
    assert report["native"] > 0 and not report["programs_refused"] and _bank(on)["fallback_calls"] == 0
    if sampler.temperature > 0:
        assert _bank(on)["round_reads"]["target_reads_in_verify_step"] == _bank(on)["compiled_calls"]
    print(f"[qwen35-site] packing {packings}: {report['native']} native, "
          f"{_bank(on)['compiled_calls']} compiled, {_bank(on)['fallback_calls']} eager")


@gpu
@pytest.mark.parametrize("executor", EXECUTORS)
def test_a_long_answer_grows_the_bank_in_steps_and_stays_compiled(runtime, monkeypatch, executor):
    """A small first grant and a step of 32 rows: the answer crosses the edge
    twice. Each crossing grows the attention banks by a step, the next call
    traces that capacity and the site records it, and no round leaves the
    compiled lane (the rule before: the rest of the answer eager).

    The prefill leaves the attention banks at a multiple of the stock cache's
    256 rows, so the prompt is 250 tokens: the first grant (250 + 8 rows,
    rounded to the step) is 288, and 96 tokens of answer cross 288 and 320."""

    monkeypatch.setattr(graphbank, "DENSE_CAPACITY_STEP", 32)
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY_GROWTH_RESERVE", "8")
    request = dict(prompt_tokens=250, max_tokens=96)
    tap = _RoundTap(monkeypatch)
    off, off_rounds = _reference(runtime, monkeypatch, tap, **request)
    _fresh_site(runtime, monkeypatch, executor)
    on = _answer(runtime, **request)
    assert on.tokens == off.tokens and tap.take() == off_rounds
    bank, report = _bank(on), native_report(on)
    print(f"\n[qwen35-site] stepped, {executor}: steps {bank.get('dense_capacity_steps')}, {report}")
    assert bank.get("dense_capacity_steps", 0) >= 2
    assert not bank.get("growth_demotions") and bank["fallback_calls"] == 0
    assert report["programs_refused"] == {} and report["programs_built"] >= 2


@gpu
def test_dense_copy_window_crosses_a_4096_row_grant_without_demoting(tmp_path):
    model = tiny_model_with_draft_head(tmp_path, dense=True)
    rt = MTPLXRuntime(model, _Tokenizer(), tmp_path, True, MTPContract(), dense_verify_default=True)
    bank = graphbank.CompiledVerifyBank(rt, max_verify_len=4, request_max_tokens=8256)
    cache = model.make_cache()
    prefill = mx.array([[2, 3, 4]], dtype=mx.int32)
    mx.eval(model(prefill, cache=cache), [entry.state for entry in cache])
    assert bank._fallback_reason(prefill, cache, True) is None
    for entry in cache:
        if isinstance(entry, graphbank.TensorOffsetKVCache):
            assert entry.keys.shape[2] == 4096
            entry.offset = 4090
    ids = mx.zeros((1, 17), dtype=mx.int32)
    logits, hidden, _ = bank.forward_ar_capture(ids, cache=cache, extended_window=True)
    mx.eval(logits, hidden, [entry.state for entry in cache])
    for entry in cache:
        if isinstance(entry, graphbank.TensorOffsetKVCache):
            assert entry.size() == 4107 and entry.keys.shape[2] == 8192
    assert bank.stats["dense_capacity_steps"] == 1
    assert bank.stats["compiled_calls"] == 1 and bank.stats["fallback_calls"] == 0


@gpu
@gpu
@pytest.mark.skipif(not real_engine_available(), reason="this proof needs the native executor")
@pytest.mark.parametrize("sampler,copied", [(FAMILY, {8, 16, 24}), (GREEDY, {8})], ids=["sampled", "greedy"])
def test_text_that_is_looked_up_keeps_to_the_widths_the_server_proves(tmp_path, monkeypatch, sampler, copied):
    """Every width of a check is a program of its own. Lookups of any length, one after the other: the answer
    checks no width that an idle server does not prove, and never one that the drafts and copies do not need."""

    from mtplx import rehearsal
    from mtplx.draft_lookup_chain import LookupChainSlot, LookupProposal

    rt = MTPLXRuntime(tiny_model_with_draft_head(tmp_path, dense=True), _Tokenizer(), tmp_path, True, MTPContract(),
                      dense_verify_default=True)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "1")
    asked = []

    def propose(self, max_draft_len=None, **_):
        asked.append(max_draft_len)
        length = min(max_draft_len, len(asked) % 31 + 1)
        return LookupProposal(tuple(prompt(length)), "prompt", 0, 4)

    def widths(result):
        return {int(key[1:key.index(":")]) for key in _bank(result)["compiled_keys"]}

    ready = {2, 3, 4} | copied  # three drafts and the token before them
    monkeypatch.setattr(rehearsal, "invented_tokens", prompt)  # the tiny model knows 256 words
    with rehearsal.rehearsing(100) as invented:
        walked = _answer(rt, sampler=sampler, max_tokens=4000)
    assert widths(walked) == ready and native_report(walked)["programs_live"] == len(ready)
    # (No draft step for a head this small, so the walk cannot call the drafted rounds proved. The copied ones have none.)
    assert not [pair for pair in invented.walk.unproved if pair[1] < 0]
    monkeypatch.setattr(LookupChainSlot, "propose", propose)
    met = set()
    for seed in range(5):  # (Words that do not fit make the lane pause, so an answer looks up nine times.)
        answer = _answer(rt, sampler=sampler, seed=seed, max_tokens=300)
        met |= widths(answer)
        assert len(answer.tokens) == 300 and _bank(answer)["fallback_calls"] == 0
    assert len(asked) > 31 and met <= ready and max(met) == max(copied - {24}), (len(asked), met)
    assert max(asked) == max(copied - {24}) - 1  # the next ready length, not one short of it


@gpu
@pytest.mark.skipif(not real_engine_available(), reason="this proof needs the native executor")
def test_a_longer_chat_of_a_dense_pack_is_not_a_stranger_to_the_engine(tmp_path, monkeypatch):
    """The rows a dense step attends over are part of its key, so a longer chat asks for another program. It is the same
    step all the same: a turn that opens on a new length waits for one call and one recording of a width, not for the
    96 words and the two recordings of a step nobody has seen."""

    monkeypatch.delenv("MTPLX_NATIVE_ENGINE_WARM_CALLS")
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS")
    rt = MTPLXRuntime(tiny_model_with_draft_head(tmp_path, dense=True), _Tokenizer(), tmp_path, True, MTPContract(),
                      dense_verify_default=True)
    for first in (1100, 4200, 8300):
        report = native_report(_answer(rt, prompt_tokens=first, max_tokens=200))
        outside = {why: n for why, n in report["fallback"].items() if n}
        if first > 1100:  # the first chat of all teaches the engine the step
            assert sum(outside.values()) <= 3 * 3 + 1 and outside.get("request_start", 0) <= 1, (first, outside)


@pytest.mark.parametrize("start,sizes", [
    (985, [(4096, 1023), (4096, 4095)]), (4055, [(4096, 4095), (8192, 8192)])], ids=["across 1,024", "across 4,096"])
def test_an_answer_goes_from_one_size_to_the_next_and_meets_no_other(tmp_path, monkeypatch, start, sizes):
    """A check's program is recorded for the rows of the bank and the rows it attends over. Where an answer crosses
    from one size into the next, no round makes a pair that only it would ever ask for: the bank grows when the
    narrowest check needs it, and none ends on a length that is an attention class of its own."""

    from mtplx.draft_lookup_chain import LookupChainSlot, LookupProposal

    rt = MTPLXRuntime(tiny_model_with_draft_head(tmp_path, dense=True), _Tokenizer(), tmp_path, True, MTPContract(),
                      dense_verify_default=True)
    met: list[tuple[int, int]] = []
    dispatch = graphbank.CompiledVerifyBank.forward_ar_capture

    def note(self, ids, *args, cache, **kwargs):
        out = dispatch(self, ids, *args, cache=cache, **kwargs)
        met.append(next((e.keys.shape[2], e.attention_rows) for e in cache if isinstance(e, graphbank.TensorOffsetKVCache)))
        return out

    rounds = iter(range(1, 10**6))
    monkeypatch.setattr(graphbank.CompiledVerifyBank, "forward_ar_capture", note)
    monkeypatch.setattr(LookupChainSlot, "propose", lambda self, max_draft_len=None, **_: LookupProposal(
        tuple(prompt(min(max_draft_len, n % 31 + 1))), "prompt", 0, 4) if (n := next(rounds)) % 3 == 0 else None)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "1")
    for seed in range(3):
        met.clear()
        answer = _answer(rt, seed=seed, prompt_tokens=start + seed, max_tokens=90)
        assert len(answer.tokens) == 90 and _bank(answer)["fallback_calls"] == 0
        assert list(dict.fromkeys(met)) == sizes


@pytest.mark.parametrize("dense", [True, False], ids=["dense", "experts"])
@pytest.mark.parametrize("limit", [100, 256, None], ids=["100 tokens", "256 tokens", "no limit"])
@pytest.mark.parametrize("prompt_rows,held", [(3, 256), (2900, 3072), (4092, 4096)], ids=["short", "long", "at the edge"])
def test_a_bank_that_grows_in_steps_holds_whole_ones(tmp_path, dense, limit, prompt_rows, held):
    """A step program is recorded for one capacity. What the prompt left (rows in 256s) and what the client lets an
    answer write must not make capacities of their own: no other answer would ever meet them again."""

    model = tiny_model_with_draft_head(tmp_path, dense=dense)
    rt = MTPLXRuntime(model, _Tokenizer(), tmp_path, True, MTPContract(), dense_verify_default=dense)
    bank = graphbank.CompiledVerifyBank(rt, max_verify_len=4, request_max_tokens=limit)
    assert bank.dense_capacity_step == 4096
    cache = model.make_cache()
    seed = mx.array([[2, 3, 4]], dtype=mx.int32)
    mx.eval(model(seed, cache=cache), [entry.state for entry in cache])
    for entry in cache:
        if hasattr(entry, "keys"):
            shape = (*entry.keys.shape[:2], held, entry.keys.shape[-1])
            entry.keys, entry.values = mx.zeros(shape, entry.keys.dtype), mx.zeros(shape, entry.values.dtype)
            entry.offset = prompt_rows

    def rows():
        return {e.keys.shape[2] for e in cache if isinstance(e, graphbank.TensorOffsetKVCache)}

    assert bank._fallback_reason(seed, cache, True) is None and rows() == {4096}
    assert bank.stats["dense_capacity_steps"] == 0  # opened on it, not grown into it
    for entry in cache:
        if isinstance(entry, graphbank.TensorOffsetKVCache):
            entry.offset = 4090
    copy = mx.zeros((1, 17), dtype=mx.int32)
    assert bank._fallback_reason(copy, cache, True, extended_window=True) is None and rows() == {8192}
    assert bank.stats["dense_capacity_steps"] == 1


@gpu
@pytest.mark.parametrize("executor", EXECUTORS)
def test_an_image_turn_takes_the_site_with_its_rotary_delta(image_runtime, monkeypatch, executor):
    """An image request roped at its grid positions is admitted to the
    compiled bank with its delta (its own traced graph, one more input) and
    replays on the site like a text request; engine on and off agree bit for
    bit on every round."""

    tap = _RoundTap(monkeypatch)
    off, off_rounds = _reference(image_runtime, monkeypatch, tap, image=True)
    _fresh_site(image_runtime, monkeypatch, executor)
    on = _answer(image_runtime, image=True)
    assert on.tokens == off.tokens and len(on.tokens) == MAX_TOKENS
    assert tap.take() == off_rounds
    admission = on.stats.compiled_verify_admission
    assert admission["positions"] == "vision_delta" and admission["rope_delta"] == dsynth.DELTA
    assert admission["engaged"] and admission["reason"] == "admitted"
    bank, report = _bank(on), native_report(on)
    print(f"\n[qwen35-site] image turn, {executor}: {report}")
    assert bank["rope_delta_input"] is True and bank["fallback_calls"] == 0
    assert report["native"] > 0 and report["programs_refused"] == {}
    assert "vision_request_eager_verify" not in on.stats.demotions


@gpu
@pytest.mark.parametrize("executor", EXECUTORS)
def test_prompt_lookup_windows_keep_the_tokens(runtime, monkeypatch, executor):
    """The capture-commit lane's prompt-lookup rounds are wider windows of
    the same bank: other geometries of the site, the same tokens."""

    monkeypatch.delenv("MTPLX_CONTEXT_COPY")
    tap = _RoundTap(monkeypatch)
    off, off_rounds = _reference(runtime, monkeypatch, tap, seed=SEED + 1)
    _fresh_site(runtime, monkeypatch, executor)
    on = _answer(runtime, seed=SEED + 1)
    assert on.tokens == off.tokens and tap.take() == off_rounds
    assert native_report(on)["programs_refused"] == {}


@gpu
def test_routed_copy_windows_take_the_compiled_bank_by_default(runtime, monkeypatch):
    from mtplx.context_copy import NgramIndex

    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "1")
    monkeypatch.delenv("MTPLX_CONTEXT_COPY_GATE", raising=False)
    monkeypatch.setattr(NgramIndex, "find", lambda self, history, **kw: (3, 16))
    monkeypatch.setenv("MTPLX_CCOPY_BANK_ROUTE", "0")
    reference = _answer(runtime, sampler=GREEDY)
    monkeypatch.delenv("MTPLX_CCOPY_BANK_ROUTE")
    result = _answer(runtime, sampler=GREEDY)
    assert result.tokens == reference.tokens
    assert result.stats.context_copy_rounds > 0
    assert _bank(result)["compiled_copy_calls"] == result.stats.context_copy_rounds
    assert _bank(result)["fallback_calls"] == 0
    print(f"[qwen35-site] copy windows: {result.stats.context_copy_rounds} compiled, 0 eager")


@gpu
@pytest.mark.skipif(not real_engine_available(), reason="this proof needs the native executor")
def test_direct_routed_generation_uses_the_native_bank_without_server_flags(runtime, monkeypatch):
    monkeypatch.delenv("MTPLX_COMPILED_VERIFY", raising=False)
    result = generation.generate_mtpk(runtime, prompt(48), max_tokens=48, sampler=GREEDY,
                                      speculative_depth=3, seed=SEED, stop_token_ids=set())
    assert native_report(result)["native"] > 0
    assert _bank(result)["compiled_calls"] == result.stats.verify_calls
    assert not _bank(result)["fallback_reasons"]


def _batched_read(monkeypatch) -> None:
    """The 35B lane's server default (``_server_runtime_env_overrides``): the
    round reads all its verify rows at once, so the compiled steps make that
    read themselves (``CompiledVerifyBank.set_step_read``)."""

    monkeypatch.setenv("MTPLX_BATCH_TARGET_ARRAYS", "1")
    monkeypatch.setenv("MTPLX_LAZY_TARGET_DISTRIBUTIONS", "0")


@gpu
@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("image", [False, True], ids=["text", "image"])
def test_the_verify_program_makes_the_rounds_read(runtime, image_runtime, monkeypatch, executor, image):
    """Every sampled round's distribution read is made inside the verify
    step (and so inside the replayed program), and the answer is the one the
    per-row reads after the forward give: the same tokens, every round's
    logits and hidden rows bit for bit."""

    rt = image_runtime if image else runtime
    tap = _RoundTap(monkeypatch)
    off, off_rounds = _reference(rt, monkeypatch, tap, image=image)
    _batched_read(monkeypatch)
    _fresh_site(rt, monkeypatch, executor)
    on = _answer(rt, image=image)
    assert on.tokens == off.tokens and len(on.tokens) == MAX_TOKENS
    assert tap.take() == off_rounds
    bank, report = _bank(on), native_report(on)
    reads = bank["round_reads"]
    print(f"\n[qwen35-site] in-step read, {executor}, image={image}: {reads}, {report}")
    assert bank["fallback_calls"] == 0 and report["native"] > 0
    assert report["programs_refused"] == {}
    # Every compiled round's read came back with its forward.
    assert reads["target_reads_in_verify_step"] == bank["compiled_calls"]
    assert reads["verify_step_reads_given_back"] == {} and reads["verify_step_read_off_reason"] is None


@gpu
@pytest.mark.parametrize("executor", EXECUTORS)
def test_a_greedy_round_makes_no_read_in_its_step(runtime, monkeypatch, executor):
    """Greedy has no distribution to read: its steps keep the graph they
    always had (and their programs), whatever the read setting."""

    tap = _RoundTap(monkeypatch)
    off, off_rounds = _reference(runtime, monkeypatch, tap, sampler=GREEDY)
    _batched_read(monkeypatch)
    _fresh_site(runtime, monkeypatch, executor)
    on = _answer(runtime, sampler=GREEDY)
    assert on.tokens == off.tokens and tap.take() == off_rounds
    assert _bank(on)["round_reads"]["target_reads_in_verify_step"] == 0


class _EveryStep:
    """A depth policy that drafts every step and keeps the metrics it is handed."""

    def __init__(self, depth: int, *, wants: bool = True):
        self.current_depth = depth
        self.wants_draft_metrics = wants
        self.seen: list[tuple] = []

    def should_continue_after_draft(self, *, drafted_depth, max_depth, draft_metrics):
        self.seen.append(
            (drafted_depth, draft_metrics.get("top2_margin"), draft_metrics.get("top1_prob_topk"))
        )
        return {"continue": True}

    def observe(self, *, attempted_depth, accepted_depths, cycle_ms=None):
        return {}


def _policy_answer(rt, policy):
    return generation.generate_mtpk(
        rt,
        prompt(48),
        max_tokens=MAX_TOKENS,
        sampler=FAMILY,
        draft_sampler=FAMILY,
        speculative_depth=3,
        seed=SEED,
        mtp_cache_policy="persistent",
        mtp_history_policy="committed",
        verify_strategy="capture_commit",
        stop_token_ids=set(),
        adaptive_policy=policy,
    )


@gpu
def test_the_depth_choice_reads_its_metrics_with_the_drafts_own_read(runtime, monkeypatch):
    """A draft step read its logits twice, the depth choice's top values and
    then the sampler's support. The top values now go to the GPU with the
    draft forward and are read after the sampler's read: the metrics are the
    ones the separate read gives, and the tokens are those of a policy that
    asks for no metrics at all (the sampler's draws are untouched)."""

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    reference = _policy_answer(runtime, _EveryStep(3, wants=False))
    real = generation._draft_confidence_top_values
    pairs: list[tuple] = []

    def alongside(logits, **kwargs):
        values = real(logits, **kwargs)
        pairs.append((values, generation._draft_confidence_metrics(logits, **kwargs)))
        return values

    monkeypatch.setattr(generation, "_draft_confidence_top_values", alongside)
    policy = _EveryStep(3)
    answer = _policy_answer(runtime, policy)
    assert answer.tokens == reference.tokens
    assert pairs and len(policy.seen) == len(pairs)
    for (values, separate), seen in zip(pairs, policy.seen):
        merged = generation._confidence_metrics_from_top_values(values)
        assert merged == separate
        assert seen[1:] == (merged["top2_margin"], merged["top1_prob_topk"])


@gpu
def test_the_draft_program_gives_the_eager_draft_steps(runtime, monkeypatch):
    """K12: every draft step as one compiled program over the draft history's
    buffers at their capacity, with the depth choice's top values and the
    sampler's support read made inside it. Its reference is the eager draft
    step as it runs inside an admitted request (attention over the history's
    buffer under a mask: ``draft_program.CapacityView``). Class B on the draft
    side: the program served steps, checked its capacity against the eager step
    first, and no check failed (written rows bit for bit, logits and hidden
    within the tolerance). Per-seed tokens may differ from the eager step's
    (the compiled sigmoid's fast exp moves last bits), so the agreement is
    printed, not asserted; the answer runs to its length."""

    from mtplx import draft_program

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    monkeypatch.setenv("MTPLX_DRAFT_PROGRAM", "1")
    monkeypatch.setenv("MTPLX_DRAFT_PROGRAM_HISTORY_STEP", "256")
    monkeypatch.setattr(draft_program, "RECHECK_STEPS", 16)
    # The program on but declining every step: each draft step is the eager
    # one, through the capacity view.
    monkeypatch.setenv("MTPLX_DRAFT_PROGRAM_MIN_HISTORY", "1000000")
    eager_policy = _EveryStep(3)
    eager = _policy_answer(runtime, eager_policy)
    eager_report = _bank(eager)["draft_program"]
    assert eager_report["steps"] == 0 and eager_report["eager_steps"].get("history_short", 0) > 0
    monkeypatch.delenv("MTPLX_DRAFT_PROGRAM_MIN_HISTORY")
    policy = _EveryStep(3)
    answer = _policy_answer(runtime, policy)
    report = _bank(answer)["draft_program"]
    same = sum(1 for a, b in zip(answer.tokens, eager.tokens) if a == b)
    print(f"\n[qwen35-site] draft program: {report}; tokens equal to the eager step's: {same} of {len(eager.tokens)}")
    assert report["admission"] == "admitted"
    assert report["steps"] > 0 and report["checks"] >= 1
    assert "check_differs" not in report["eager_steps"]
    assert report["check_max_relative_process"] <= draft_program.CHECK_TOLERANCE
    assert len(answer.tokens) == len(eager.tokens)
    assert len(policy.seen) > 0  # the depth choice read the program's metrics

@gpu
@pytest.mark.skipif(not real_engine_available(), reason="this check observes native command buffer replays")
def test_route_counts_one_forward_per_compiled_or_native_replay(runtime, monkeypatch):
    from mtplx.compile_state import in_compiled_step_body
    from mtplx.kernels import launch_cuts

    monkeypatch.setattr(runtime, "routed_moe_lane", True)
    # Earlier cases used this module-scoped runtime without the instrumented layer.
    monkeypatch.setattr(graphbank, "_SHARED_VERIFY_STEPS", {})
    monkeypatch.setitem(launch_cuts.CUTS, "test_verify_rows", ("A", "two layers on this compiled path"))
    monkeypatch.setattr(launch_cuts, "_ENGAGED", {})
    original = graphbank.CompiledVerifyBank._runtime_forward

    def layers(bank, *args, **kwargs):
        if in_compiled_step_body():
            launch_cuts.engaged("test_verify_rows")
            launch_cuts.engaged("test_verify_rows")
            launch_cuts.declined("test_verify_rows", "a layer kept stock")
        return original(bank, *args, **kwargs)

    monkeypatch.setattr(graphbank.CompiledVerifyBank, "_runtime_forward", layers)
    _fresh_site(runtime, monkeypatch, "native")
    expected = 0
    for n in (48, 80):
        answer = _answer(runtime, sampler=GREEDY, max_tokens=n)
        expected += _bank(answer)["compiled_calls"]
        assert answer.stats.launch_cuts["test_verify_rows"] == {
            "engaged": _bank(answer)["compiled_calls"], "declined": {"a layer kept stock": _bank(answer)["compiled_calls"]},
        }
        assert native_report(answer)["native"] > 0
        assert launch_cuts.report()["test_verify_rows"]["engaged"] == expected


def test_native_rounds_failed_recording_accounting_separates_verify_and_draft_reasons():
    from mtplx.server.openai import _native_rounds

    stats = {
        "verify_calls": 62,
        "verify_native_rounds": 56,
        "draft_total_rounds": 62,
        "draft_native_rounds": 0,
        "decline_counters": {
            "greedy_chain_eager": 62,
            "native_site:warming": 1,
            "native_site:key_new": 1,
            "native_site:recording": 2,
            "native_site:verifying": 1,
            "exception:KeyError": 1,
        },
        "graphbank": {
            "compiled_verify": {
                "fallback_reasons": {"exception:KeyError": 1},
                "native_engine": {
                    "native": 56,
                    "fallback": {"warming": 1, "key_new": 1, "recording": 2, "verifying": 1},
                },
            }
        },
    }
    rounds = _native_rounds(stats)
    verify_reasons = {k: v for k, v in rounds["mlx_reasons"].items() if not _is_draft_reason(k)}
    draft_reasons = {k: v for k, v in rounds["mlx_reasons"].items() if _is_draft_reason(k)}
    assert rounds["rounds"] == 62
    assert rounds["native"] == 0 and rounds["mlx"] == 62
    assert rounds["mlx_reasons"]["exception:KeyError"] == 1
    assert sum(verify_reasons.values()) + 56 == 62
    assert draft_reasons == {"greedy_chain_eager": 62}

    # With native drafting active, combined native reflects min(draft, verify) cleanly.
    stats_native_draft = {
        **stats,
        "draft_native_rounds": 58,
        "decline_counters": {
            "exact_draft_step_non_native": 4,
            "native_site:warming": 1,
            "native_site:key_new": 1,
            "native_site:recording": 2,
            "native_site:verifying": 1,
            "exception:KeyError": 1,
        },
    }
    rounds_both = _native_rounds(stats_native_draft)
    verify_both = {k: v for k, v in rounds_both["mlx_reasons"].items() if not _is_draft_reason(k)}
    draft_both = {k: v for k, v in rounds_both["mlx_reasons"].items() if _is_draft_reason(k)}
    assert rounds_both["native"] == 56 and rounds_both["mlx"] == 6
    assert rounds_both["mlx_reasons"]["exception:KeyError"] == 1
    assert sum(verify_both.values()) + 56 == 62
    assert draft_both == {"exact_draft_step_non_native": 4}
