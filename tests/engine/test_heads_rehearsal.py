"""Invented chats prove the rounds of real ones where the heads built into a Qwen4 draft: a tiny Flash-Next, the real loop.

After the trial of a size no check of a real chat that opens on it may leave the compiled engine."""

from __future__ import annotations

import os
from dataclasses import replace

import mlx.core as mx
import pytest
from e2e_tiny import bind_runtime, build_pack, generate, install_sampled_chain, native_report, real_engine_available

from mtplx import demotions, generation, graphbank, rehearsal

pytestmark = pytest.mark.skipif(
    not (mx.metal.is_available() and real_engine_available()), reason="needs the GPU and the compiled executor")


def _words(count: int) -> list[int]:
    """Words of the tiny model's 128, none of them its picture's."""

    return [3 + (7 * i + i // 11 + i // 97) % 100 for i in range(count)]


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    # The n-gram table in a file, as in the real packs: a round reads the rows of the words before it, on the host.
    smoke, model, rows, restore = build_pack(ngram="host", sidecar_dir=tmp_path_factory.mktemp("ngram"))
    yield smoke, model, rows, restore
    restore()


@pytest.fixture(params=[2048, 4096], ids=["M5", "M1 to M4"])
def lane(pack, monkeypatch, request):
    """The runtime. A round attends to selected rows from 2,048 tokens on M5, from 4,096 on M1 to M4."""

    for name in tuple(os.environ):
        if name.startswith(("MTPLX_QWEN4_", "MTPLX_NATIVE_ENGINE", "MTPLX_QSA_")):
            monkeypatch.delenv(name)
    for name, value in {
        "MTPLX_QSA_GATHER": "1", "MTPLX_QSA_GATHER_MIN_CONTEXT": str(request.param), "MTPLX_CONTEXT_COPY": "0",
        "MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET": "1024", "MTPLX_QWEN4_DRAFT_PROGRAM": "1", "MTPLX_QWEN4_MTP_ADVANCE": "1",
        "MTPLX_FAMILY_CAPTURE_COMMIT": "1",
        # Empty: the product's own waits. ``generate`` would shorten them, a number would lengthen a warmed family's too.
        "MTPLX_NATIVE_ENGINE_QUIET_TOKENS": "", "MTPLX_NATIVE_ENGINE_WARM_CALLS": "",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(graphbank, "_compiled_verify_bits_gate_ok", lambda _rt: True)
    monkeypatch.setattr(rehearsal, "invented_tokens", _words)
    demotions.reset()
    rt, _site = bind_runtime(pack, monkeypatch, executor="native")
    # Drafts read the model's own full head: the fixture's table is a stand-in the compiled draft step cannot run.
    chain = replace(install_sampled_chain(rt, monkeypatch), head=None)
    monkeypatch.setattr(generation._qwen4_sampled_chain, "claim", lambda _rt, _sampler: (chain, None))
    yield rt
    demotions.reset()


@pytest.mark.parametrize("tokens, rows", [(5000, 8192), (12_000, 16384)])
def test_a_chat_that_opens_long_finds_its_size_ready(pack, lane, monkeypatch, tokens, rows):
    with rehearsal.rehearsing(rows - max(rows // 8, 1400)) as invented:
        generate(pack, lane, monkeypatch, ids=_words(16), max_tokens=100_000)
    assert invented.walk.proved, invented.walk.unproved
    assert native_report(generate(pack, lane, monkeypatch, ids=_words(tokens), max_tokens=120))["fallback"] == {}
