# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""One name, one step: a recorded step runs again whenever its name comes up, whoever asks for it.

Before the engine serves a step it compares the recording with the library, but in the next round of the same answer.
What tells two answers apart (the temperature, a JSON schema, the length of the chat) it cannot see there. Twice a name
forgot such a thing: a check read only as far as the chat it was recorded for, and a JSON answer at temperature 0 ran
the step of one at temperature 1. So here fresh servers write one kind of answer each, and a name that two of them
recorded has to hold the same launches.
"""

import json
from itertools import combinations

import mlx.core as mx
import pytest
from e2e_tiny import bind_runtime, generate, real_engine_available
from test_narrow_rounds_tiny import _Cycle, _lane, pack  # noqa: F401

from mtplx.engine.ir import ProgramIR
from mtplx.engine.site import compare_structure
from mtplx.sampling import SamplerConfig

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available() or not real_engine_available(), reason="records with the compiled executor on the GPU"
)

# With a read plan the check picks the likeliest words itself; for JSON, for penalties and without a top-k it does not.
SAMPLERS = {
    "temperature 1": SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
    "temperature 1, no read plan": SamplerConfig(temperature=1.0, top_p=1.0, top_k=0),
    "temperature 0": SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
    "temperature 0, no read plan": SamplerConfig(temperature=0.0, top_p=1.0, top_k=0, presence_penalty=0.01),
}
CHATS = {"a short chat": 40, "a longer chat": 200}


def _recorded(pack, monkeypatch, folder, sampler, tokens):  # noqa: F811
    """What a fresh server records while it writes one answer with checks of two, three and four rows."""

    with monkeypatch.context() as patch:
        patch.setenv("MTPLX_NATIVE_ENGINE_DUMP", str(folder))
        patch.setenv("MTPLX_NATIVE_ENGINE_DUMP_DATA", "1")
        rt, _site = bind_runtime(pack, patch, executor="native")
        ids = [3 + (7 * n) % 100 for n in range(tokens)]
        generate(pack, rt, patch, ids=ids, sampler=sampler, max_tokens=64, adaptive_policy=_Cycle())
    names = {path: json.loads(path.read_text()) for path in folder.glob("*.summary.json")}
    return {
        (said["site"], said["key"]): ProgramIR.from_obj(
            json.loads(path.with_name(path.name.replace(".summary.json", ".ir.json")).read_text())
        )
        for path, said in names.items()
    }


def test_a_name_means_the_same_launches_in_every_kind_of_answer(pack, monkeypatch, tmp_path):  # noqa: F811
    servers = {}
    for sampler_name, sampler in SAMPLERS.items():
        for chat, tokens in CHATS.items():
            folder = tmp_path / str(len(servers))
            folder.mkdir()
            servers[f"{sampler_name}, {chat}"] = _recorded(pack, monkeypatch, folder, sampler, tokens)

    shared, wrong = 0, []
    for (one, left), (two, right) in combinations(servers.items(), 2):
        for name in left.keys() & right.keys():
            shared += 1
            if why := compare_structure(left[name], right[name]):
                wrong.append(f"{one} | {two}: {name}: {why}")
    assert all(servers.values()) and shared, {name: len(steps) for name, steps in servers.items()}
    assert not wrong, "\n".join(wrong)
