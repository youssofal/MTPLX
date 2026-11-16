"""Shared pieces of the end-to-end site tests: a tiny Flash-Next in memory.

The tiny random pack of ``scripts/qwen4exp_mtp_tiny_smoke.py`` (trunk and MTP
head, no artifact) with one PLE layer and an M-RoPE contract, bfloat16 on the
GPU, driven through ``generation.generate_mtpk`` on the fixed-M4 compiled
verify lane exactly as the vision route test drives it. Sampled at the
family's native settings (temperature 1.0, top-p 0.95, top-k 20); greedy is an
extra arm, never the only one.

The executor behind the verify site is either the compiled module or, when it
is not built, a stand-in that replays by calling the compiled MLX function
again on the inputs it is given, which is bit-identical by construction and
exercises the whole site policy inside the real generation loop.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import os
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.utils
import numpy as np

import mtplx.generation as generation
import mtplx.graphbank as graphbank
from mtplx.engine import runtime as engine_runtime
from mtplx.engine import sites_qwen4
from mtplx.engine.site import ReplaySite
from mtplx.sampling import SamplerConfig
from mtplx.vision.mrope import build_mrope_positions
from mtplx.vision.splice import VisionSplice

_SMOKE = Path(__file__).resolve().parents[2] / "scripts" / "qwen4exp_mtp_tiny_smoke.py"
PAD = 120
IMAGE_TOKENS = 16
GRID = (1, 8, 8)
NATIVE = SamplerConfig(temperature=1.0, top_p=0.95, top_k=20)
GREEDY = SamplerConfig(temperature=0.0, top_p=1.0, top_k=0)
SEED = 1234
TEXT_IDS = [3, 5, 7, 9, 11, 13] + list(range(20, 54))


def smoke_module():
    spec = importlib.util.spec_from_file_location("qwen4exp_mtp_tiny_smoke", _SMOKE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


NGRAM_FILE = "ngram-table.safetensors"
NGRAM_SEED = 4242


def ngram_table(model):
    """The table of the layer that carries the n-gram embedding."""

    inner = model.language_model.model
    return inner.layers[int(inner._ple_stage_idx)].ple.ple_embedding.ngram_embedding


def build_pack(
    layer_types: list[str] | None = None,
    *,
    ngram: str = "zero",
    sidecar_dir: Path | None = None,
    config: dict | None = None,
):
    """(smoke module, model, image rows the tower would emit, restore callable).

    ``config`` builds the model a pack's whole ``config.json`` describes (a
    candidate shape at suite size) instead of the fixture's own; the model
    class, the draft head and the image rows all take their sizes from it.

    ``layer_types`` replaces the fixture's two layers (one recurrent layer,
    which carries the n-gram embedding, and one attention layer): a test of
    the recurrent layers' commit needs recurrent layers without it.

    ``ngram`` is the n-gram table. ``zero`` is the fixture's own: every row
    zero, on the device, so no test can see WHICH rows a round read.
    ``device`` gives it values. ``host`` gives it the same values in a file
    under ``sidecar_dir``, read on the host by the product's own reader: the
    real pack's form, which puts the verify step on the lane a request's
    report names ``staged_sidecar`` with ``host_ledger`` inputs.
    """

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
        head_dim=32,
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
    if layer_types is not None:
        args = dataclasses.replace(
            args, layer_types=list(layer_types), num_hidden_layers=len(layer_types)
        )
    if config is None:
        model = Model(ModelArgs(model_type="qwen4_exp", text_config=dataclasses.asdict(args)))
    else:
        model = Model(ModelArgs.from_dict(config))
        args = model.language_model.args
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
    if ngram != "zero" and model.language_model.model._ple_stage_idx is not None:
        table = ngram_table(model)
        mx.random.seed(NGRAM_SEED)
        weight = (0.5 * mx.random.normal(table.weight.shape)).astype(mx.bfloat16)
        mx.eval(weight)
        if ngram == "device":
            table.weight = weight
        elif ngram == "host":
            path = Path(sidecar_dir) / NGRAM_FILE
            # Raw rows (the real table is 4-bit in groups of 32; these rows
            # are 16 wide, below one group).
            mx.save_safetensors(
                str(path),
                {"ngram.weight": weight},
                metadata={"ngram_bits": "0", "ngram_group_size": "32"},
            )
            table.attach_sidecar(path)
        else:
            raise ValueError(f"no n-gram table called {ngram!r}")
    mx.random.seed(99)
    rows = mx.random.normal((IMAGE_TOKENS, args.hidden_size)).astype(mx.bfloat16)
    mx.eval(rows)

    def restore():
        qwen4_exp.ArraysCache = previous_arrays_cache
        mx.set_default_device(previous_device)

    return smoke, model, rows, restore


def image_prompt(tail: int = 18):
    ids = [3, 5, 7, 9, 11, 13] + [PAD] * IMAGE_TOKENS + list(range(20, 20 + tail))
    table, delta = build_mrope_positions(
        ids, image_token_id=PAD, image_grids=[GRID], spatial_merge_size=2
    )
    return ids, mx.array(table), int(delta)


class ReplayByFunction:
    """Stand-in executor: a "replay" is the compiled MLX function called again.

    It carries no program of its own, so it proves nothing about the compiled
    module; it lets the site's policy run inside the real generation loop.
    The function is the one the verify bank is about to call (``holder``).
    """

    def __init__(self, holder: dict[str, Any]) -> None:
        from site_fakes import FakeEngine

        self._fake = FakeEngine(lambda inputs: holder["fn"](*inputs))
        self.flip_bit_on_run: int | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._fake, name)

    def try_run(self, program: Any, inputs: list, *, profile: bool = False, extra_refs: int = 1):
        self._fake.wrong_on_run = self.flip_bit_on_run
        return self._fake.try_run(program, inputs, extra_refs=extra_refs)


def real_engine_available() -> bool:
    return engine_runtime.available()


def bind_runtime(pack, monkeypatch, *, executor: str):
    """One loaded runtime on the fixed-M4 lane, with the chosen executor.

    ``executor`` is ``native`` (the compiled module) or ``stand_in``. Returns
    (runtime, site). The site's programs live as long as the runtime, so
    several requests of a test share them, as requests of a server do.
    """

    from mtplx.qwen4_fixed_verify import install_qwen4_fixed_verify_route

    smoke, model, _rows, _restore = pack
    rt = smoke._tiny_runtime(model)
    install_qwen4_fixed_verify_route(rt)
    if executor == "native":
        site = sites_qwen4.verify_site(rt)
        return rt, site
    return rt, install_stand_in(rt, monkeypatch)


class _WholeVocabularyHead:
    """The draft head's capture surface with a table of every token id: the
    compact row the chain reads is the head's whole row."""

    def __init__(self, ids) -> None:
        self._ids = mx.array(ids.astype("int32"))
        self._vocab_rows = int(ids.shape[0])

    def arm_prescatter_capture(self, enabled: bool) -> None:
        pass

    def take_prescatter_row(self, dense):
        return dense.reshape(-1, dense.shape[-1])[-1]


def install_sampled_chain(rt, monkeypatch, sampler: SamplerConfig = NATIVE):
    """Draft as the product drafts Flash-Next: the pipelined sampled chain.

    The real pack binds the chain to its draft head's ranked table; the tiny
    pack has no such head, so the chain is bound to a table of the whole tiny
    vocabulary. The relaxed-tie reader is the family's draft reader.
    """

    from mtplx import qwen4_draft_device_chain as chain

    vocab = int(rt.model.language_model.args.vocab_size)
    ids = np.arange(vocab, dtype=np.int64)
    head = _WholeVocabularyHead(ids)
    plan = chain.SampledChainPlan(
        head=head,
        ids_np=ids,
        ids_mx=head._ids,
        rows=vocab,
        vocab_rows=vocab,
        top_k=int(sampler.top_k),
        temperature=float(sampler.temperature),
        top_p=float(sampler.top_p),
    )
    monkeypatch.setenv("MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN", "1")
    monkeypatch.setattr(generation._qwen4_sampled_chain, "claim", lambda _rt, _sampler: (plan, None))
    rt.qwen4_relaxed_draft_ties = True
    return plan


def install_stand_in(rt, monkeypatch) -> ReplaySite:
    """Give the runtime a verify site whose executor is ``ReplayByFunction``."""

    holder: dict[str, Any] = {}
    engine = ReplayByFunction(holder)
    site = ReplaySite(sites_qwen4.VERIFY, engine=engine, log=lambda line: None)
    site.stand_in = engine
    rt._mtplx_native_verify_site = site
    sites_qwen4._SITES.add(site)

    real_program = graphbank.CompiledVerifyBank._fixed_m4_program

    def remember_program(self, width):
        fn, host = real_program(self, width)
        holder["fn"] = fn
        return fn, host

    monkeypatch.setattr(graphbank.CompiledVerifyBank, "_fixed_m4_program", remember_program)
    return site


def generate(
    pack, rt, monkeypatch, *, ids=None, table=None, delta=None, sampler=NATIVE,
    max_tokens=48, seed=SEED, compiled="1", stop_token_ids=None, token_callback=None,
    **extra,
):
    """One request through the whole generation loop."""

    _smoke, _model, rows, _restore = pack
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", compiled)
    # These tests count a key's calls: record on its second call, unless a
    # test asks for the product's own wait.
    if "MTPLX_NATIVE_ENGINE_WARM_CALLS" not in os.environ:
        monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
    if "MTPLX_NATIVE_ENGINE_QUIET_TOKENS" not in os.environ:
        monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    # The dense bank rounded up inside its attention class is on by itself only
    # at the Flash-Next head geometry; the tiny pack takes it by the switch, so
    # these tests run the bank the product runs (a test that wants 2.12.3's
    # exact bank sets 0).
    if "MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET" not in os.environ:
        monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", "1024")
    debug_dump = os.environ.get("ENGINE_TEST_DUMP_DIR")
    if debug_dump and "MTPLX_NATIVE_ENGINE_DUMP" not in os.environ:
        # For reading a refusal after the fact: every program of the run, and
        # the second recording of a key whose two recordings disagreed.
        monkeypatch.setenv("MTPLX_NATIVE_ENGINE_DUMP", debug_dump)
    splice = (
        VisionSplice(
            image_pad_token_id=PAD,
            embeddings=rows,
            image_digests=(1,),
            pad_counts=(IMAGE_TOKENS,),
            image_grids=(GRID,),
            mrope_table=table,
            mrope_delta=delta,
        )
        if table is not None
        else None
    )
    kwargs = dict(
        max_tokens=max_tokens,
        sampler=sampler,
        draft_sampler=sampler,
        speculative_depth=3,
        seed=seed,
        mtp_cache_policy="persistent",
        mtp_history_policy="committed",
        verify_strategy="batched",
        stop_token_ids=set(stop_token_ids or ()),
        vision_splice=splice,
    )
    if token_callback is not None:
        kwargs["token_callback"] = token_callback
    kwargs.update(extra)
    return generation.generate_mtpk(rt, list(ids if ids is not None else TEXT_IDS), **kwargs)


class RoundTap:
    """A hash of the verify logits and hidden of every round, in order,
    whichever of the lane's entries served it: the four-row step, the step at
    two or three rows, or the eager window."""

    ENTRIES = ("forward_fixed_m4", "replay_fixed_m4_narrow", "forward_ar_capture")

    def __init__(self, monkeypatch):
        self.rounds: list[str] = []
        self._inside = 0
        for name in self.ENTRIES:
            monkeypatch.setattr(graphbank.CompiledVerifyBank, name, self._tapped(name))

    def _tapped(self, name: str):
        real = getattr(graphbank.CompiledVerifyBank, name)
        tap = self

        def tapped(bank, *args, **kwargs):
            tap._inside += 1
            try:
                out = real(bank, *args, **kwargs)
            finally:
                tap._inside -= 1
            # (An entry that hands the round to another returns None, or is
            # the outer of two calls: the round is hashed once.)
            if out is not None and tap._inside == 0:
                arrays = [leaf for leaf in out[:2] if isinstance(leaf, mx.array)]
                mx.eval(*arrays)
                digest = hashlib.blake2b(digest_size=12)
                for array in arrays:
                    digest.update(np.asarray(array.astype(mx.float32)).tobytes())
                tap.rounds.append(digest.hexdigest())
            return out

        return tapped

    def take(self) -> list[str]:
        rounds, self.rounds = self.rounds, []
        return rounds


def bank_report(result) -> dict:
    return (result.stats.graphbank or {}).get("compiled_verify") or {}


# A round the executor gave back because a state bank was still held when it
# looked: MLX's own completed-buffer handler, which runs late when the CPU is
# busy (the executor waits a millisecond for it). The round is served by MLX
# and counted; whether it happens depends on the machine's load, not on the
# code under test. These tests count a request's calls exactly, so in the
# report they compare such a round is the native round it would have been on
# a quiet machine (and is kept under its own key); more than a few of them
# fails the test, because that would be the code.
#
# The same late handler can fall inside a recording: MLX copies the array it
# could not write in place, the recording is one launch longer than the next,
# and the site keeps the shorter and records once more (its ``rechecks``). That
# third recording is the loaded machine's too, and is counted the same way.
LOAD_REASONS = ("state_shared",)
LOAD_ROUNDS_ALLOWED = 3


def native_report(result) -> dict:
    report = dict(bank_report(result).get("native_engine") or {})
    fallback = dict(report.get("fallback") or {})
    given_back = sum(int(fallback.pop(reason, 0)) for reason in LOAD_REASONS)
    recorded_again = min(int(report.get("rechecks", 0)), int(fallback.get("recording", 0)))
    if given_back or recorded_again:
        assert given_back + recorded_again <= LOAD_ROUNDS_ALLOWED, (
            f"{given_back} rounds were given back for a held state bank and {recorded_again} "
            f"recordings were made again: {report.get('fallback')}"
        )
        if recorded_again:
            fallback["recording"] -= recorded_again
            report["recorded_again_under_load"] = recorded_again
        if given_back:
            report["given_back_under_load"] = given_back
        report["fallback"] = fallback
        report["native"] = int(report.get("native", 0)) + given_back + recorded_again
    return report
