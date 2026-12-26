"""The Qwen 3.5 4B and 9B on a Mac without tensor units get the compiled round, as on every other Mac.

From 20 Nov to 26 Dec 2026 their FP16 packs, the first offer on an M1 or M2, loaded without it, so Python drove every
round.
"""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx import nax_detect, runtime
from mtplx.backends import fences
from mtplx.graphbank import compiled_verify_mode
from mtplx.kernels import launch_cuts
from tests.a3b_tiny_synth import tiny_model, tiny_model_with_draft_head

HEADS = dict(num_attention_heads=16, num_key_value_heads=4, head_dim=256)  # as both packs


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16], ids=["FP16", "BF16"])
def test_the_pack_loads_with_the_compiled_round(tmp_path, monkeypatch, dtype):
    tiny_model_with_draft_head(tmp_path, dense=True, **HEADS)
    trunk = tiny_model(dense=True, **HEADS)
    trunk.set_dtype(dtype)
    monkeypatch.setattr(runtime, "_load_base_model", lambda path, config: (trunk, SimpleNamespace(eos_token_id=0)))
    monkeypatch.setattr(fences, "DENSE_VERIFY", SimpleNamespace(name="dense_verify", why_not=lambda geometry: None))
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    monkeypatch.delenv("MTPLX_COMPILED_VERIFY", raising=False)
    monkeypatch.setenv(launch_cuts.ENV, "a")
    rt = runtime.load(tmp_path, mtp=True)
    assert rt.dense_verify_default and compiled_verify_mode(rt) == "on"
