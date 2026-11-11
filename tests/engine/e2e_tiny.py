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
import importlib.util
import os
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.utils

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


def build_pack(layer_types: list[str] | None = None):
    """(smoke module, model, image rows the tower would emit, restore callable).

    ``layer_types`` replaces the fixture's two layers (one recurrent layer,
    which carries the n-gram embedding, and one attention layer): a test of
    the recurrent layers' commit needs recurrent layers without it.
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
LOAD_REASONS = ("state_shared",)
LOAD_ROUNDS_ALLOWED = 3


def native_report(result) -> dict:
    report = dict(bank_report(result).get("native_engine") or {})
    fallback = dict(report.get("fallback") or {})
    given_back = sum(int(fallback.pop(reason, 0)) for reason in LOAD_REASONS)
    if given_back:
        assert given_back <= LOAD_ROUNDS_ALLOWED, (
            f"{given_back} rounds were given back for a held state bank: {report.get('fallback')}"
        )
        report["fallback"] = fallback
        report["native"] = int(report.get("native", 0)) + given_back
        report["given_back_under_load"] = given_back
    return report
