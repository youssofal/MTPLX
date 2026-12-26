"""Whatever a Mac refuses, no round is driven by Python.

A user's Mac may refuse a fused kernel. Here it refuses all of them at once, on the chips we cannot buy (MLX reads
``MLX_METAL_GPU_ARCH`` when it creates its device, so a child process is told it runs on one), in both number formats,
for each kind of Qwen trunk, and once more with the native engine missing. The answer is longer than the 512 tokens
after which some packs once ran uncompiled. Every round must come from the native engine or from the graph that MLX
compiled.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import pytest

ROOT = Path(__file__).resolve().parents[2]

CHILD = r"""
import json, os, sys, tempfile
sys.path[:0] = [".", "tests/engine"]
from mtplx.engine.site import load_early
load_early()
from pathlib import Path
import mlx.core as mx
import pytest
from mlx.utils import tree_map

import e2e_tiny
from mtplx import generation
from mtplx.engine import runtime as engine
from mtplx.kernels import launch_cuts
from mtplx.mtp_patch import MTPContract
from mtplx.runtime import MTPLXRuntime
from mtplx.sampling import SamplerConfig
from tests.a3b_tiny_synth import prompt, tiny_model_with_draft_head

ANSWER = 620
dtype = getattr(mx, sys.argv[1])
in_format = lambda model: model.update(tree_map(lambda p: p.astype(dtype) if p.dtype == mx.bfloat16 else p, model.parameters())) or model

def rounds(result):
    bank = (result.stats.graphbank or {}).get("compiled_verify") or {}
    return {"tokens": len(result.tokens), **{k: v for k, v in bank.items() if not isinstance(v, (list, tuple))}}

class Tokenizer:
    def decode(self, ids):
        return " ".join(map(str, ids))

def hybrid(dense, lane):
    # The turbo profile asks for the compiled round by name. In its own lane a dense pack gets it on every profile.
    os.environ.pop("MTPLX_COMPILED_VERIFY", None) if lane else os.environ.update(MTPLX_COMPILED_VERIFY="1")
    model = in_format(tiny_model_with_draft_head(Path(tempfile.mkdtemp()), dense=dense))
    rt = MTPLXRuntime(model, Tokenizer(), Path("."), True, MTPContract(), dense_verify_default=lane)
    sampler = SamplerConfig(temperature=0.6, top_p=0.95, top_k=20)
    return generation.generate_mtpk(
        rt, prompt(48), max_tokens=ANSWER, sampler=sampler, draft_sampler=sampler, speculative_depth=3, seed=11, mtp_cache_policy="persistent",
        mtp_history_policy="committed", verify_strategy="capture_commit", stop_token_ids=set())

def qwen4():
    patch = pytest.MonkeyPatch()
    pack = e2e_tiny.build_pack()
    in_format(pack[1])
    rt, _site = e2e_tiny.bind_runtime(pack, patch, executor="native")
    return e2e_tiny.generate(pack, rt, patch, max_tokens=ANSWER)

families = {"qwen4": qwen4, "qwen 3.6 experts": lambda: hybrid(False, False), "qwen 3.8 dense": lambda: hybrid(True, True),
            "dense outside its lane": lambda: hybrid(True, False)}
if not engine.enabled():
    del families["qwen4"]  # its tiny pack brings a stand-in for a missing engine
out = {name: rounds(answer()) for name, answer in families.items()}
print("RESULT" + json.dumps({"served": [n for n in launch_cuts.CUTS if launch_cuts.requested(n)], "families": out}, default=str))
"""


@pytest.mark.skipif(not mx.metal.is_available(), reason="runs Metal kernels")
@pytest.mark.parametrize("arch,dtype,engine", [("applegpu_g13s", "float16", True), ("applegpu_g15s", "bfloat16", True), (None, "bfloat16", True),
                                               (None, "bfloat16", False)],
                         ids=["M1 Max FP16", "M3 Max BF16", "this Mac BF16", "no native engine"])
def test_with_every_kernel_refused_each_round_is_still_compiled(arch, dtype, engine):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MTPLX_")}
    env.update(MTPLX_QWEN4_LAUNCH_CUTS="0", PYTHONPATH=str(ROOT), **({} if engine else {"MTPLX_NATIVE_ENGINE": "0"}))
    if arch:
        env["MLX_METAL_GPU_ARCH"] = arch
    run = subprocess.run([sys.executable, "-c", CHILD, dtype], env=env, cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr[-3000:]
    out = json.loads(run.stdout.split("RESULT", 1)[1])
    if "ROUNDS_TO" in os.environ:
        with open(os.environ["ROUNDS_TO"], "a") as sink:
            sink.write(json.dumps({"arch": arch, "dtype": dtype, "engine": engine, **out}) + "\n")
    assert out["served"] == [] and len(out["families"]) == 3 + engine
    for name, bank in out["families"].items():
        assert bank["tokens"] >= 600 and bank["calls"] >= 100, (name, bank)
        assert bank["fallback_calls"] == 0, (name, bank["fallback_reasons"])
