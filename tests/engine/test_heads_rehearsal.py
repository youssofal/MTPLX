"""Invented chats prove the rounds of real ones where the heads built into a Qwen4 draft: a tiny Flash-Next, the real loop.

The plan is the server's own (``_BackgroundWarmup``): the sizes chats open on and the banks a short question's long answer
grows into. After it no real answer may leave the compiled engine, neither with a check nor with a draft."""

from __future__ import annotations

import os
from dataclasses import replace

import mlx.core as mx
import pytest
from e2e_tiny import (
    GRID,
    IMAGE_TOKENS,
    NATIVE,
    PAD,
    bind_runtime,
    build_pack,
    generate,
    image_prompt,
    install_sampled_chain,
    native_report,
    real_engine_available,
)

from mtplx import demotions, generation, graphbank, rehearsal, system_memory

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
    """(the runtime, the length from which a round attends to selected rows)"""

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
    # The suite reads no memory (conftest.py), and without a reading the engine refuses a first check that needs a copy: now
    # and then MLX puts one layer's new bank where another layer's was, and that step stayed unproved.
    gib = system_memory.GIB
    monkeypatch.setattr(system_memory, "_reader", lambda: system_memory.SystemMemory(
        available_bytes=32 * gib, total_bytes=64 * gib, level_percent=80, free_bytes=16 * gib, wired_bytes=8 * gib))
    monkeypatch.setattr(graphbank, "_compiled_verify_bits_gate_ok", lambda _rt: True)
    monkeypatch.setattr(rehearsal, "invented_tokens", _words)
    demotions.reset()
    rt, _site = bind_runtime(pack, monkeypatch, executor="native")
    # Drafts read the model's own full head: the fixture's table is a stand-in the compiled draft step cannot run.
    chain = replace(install_sampled_chain(rt, monkeypatch), head=None)
    monkeypatch.setattr(generation._qwen4_sampled_chain, "claim", lambda _rt, _sampler: (chain, None))
    yield rt, request.param
    demotions.reset()


def _rehearse(pack, rt, monkeypatch, rows, context, reserve=0, past=0, *, picture=False):
    turn = dict(zip(("ids", "table", "delta"), image_prompt(18))) if picture else {"ids": _words(16)}
    with rehearsal.rehearsing(context, reserve=reserve, past=past) as invented:
        generate(pack, rt, monkeypatch, max_tokens=100_000, **turn)
    made = generation.prewarm_qwen4_draft_programs(
        rt, sampler=NATIVE, depth=3, picture=picture,
        buckets={generation_rows(n) for n in range(max(1, rows - 9216), rows + 1, 256)})
    assert invented.walk.proved, (rows, context, reserve, past, invented.walk.unproved)
    assert made["ran"] and made["keys_live"] == made["keys_total"], made


def generation_rows(tokens: int) -> int:
    from mtplx.qwen4_mtp_advance import history_rows

    return history_rows(tokens)


def _outside(result) -> tuple[dict, int]:
    """(checks MLX served and why, drafts outside the engine) of one answer. All of these end at their limit, where the
    last rounds draft two words and one."""

    stats = result.stats
    return native_report(result)["fallback"], stats.draft_total_rounds - stats.draft_native_rounds


def test_a_long_answer_finds_every_bank_it_grows_into_ready(pack, lane, monkeypatch):
    """Its bank is full after 1,024 words and grows, to a size other chats open on. A little later the answer goes over
    to selected rows, in that bank."""

    rt, edge = lane
    for size in ((2048, 0), (3072, 3072 - 1400)) if edge == 2048 else ((4092, 4092 - 1400), (5120, 5120 - 1400)):
        _rehearse(pack, rt, monkeypatch, *size)
    for bank in generation._qwen4_fixed_m4_other_banks(rt):
        _rehearse(pack, rt, monkeypatch, *bank)
    answer = generate(pack, rt, monkeypatch, ids=_words(edge - 1096), max_tokens=1200, seed=5)
    assert len(answer.tokens) == 1200
    assert _outside(answer) == ({}, 0)


def test_a_small_limit_and_the_way_over_to_selected_rows_find_their_rounds_ready(pack, lane, monkeypatch):
    rt, edge = lane
    _rehearse(pack, rt, monkeypatch, edge + 1024, edge + 1024 - 1400)
    for bank in generation._qwen4_fixed_m4_other_banks(rt):
        if bank[0] in (1020, edge + 1024):
            _rehearse(pack, rt, monkeypatch, *bank)
    assert _outside(generate(pack, rt, monkeypatch, ids=_words(24), max_tokens=100)) == ({}, 0)
    assert _outside(generate(pack, rt, monkeypatch, ids=_words(edge - 40), max_tokens=100)) == ({}, 0)


@pytest.mark.parametrize("tokens, rows", [(5000, 8192), (12_000, 16384)])
def test_a_chat_that_opens_long_finds_its_size_ready(pack, lane, monkeypatch, tokens, rows):
    rt, _edge = lane
    _rehearse(pack, rt, monkeypatch, rows, rows - max(rows // 8, 1400))
    assert _outside(generate(pack, rt, monkeypatch, ids=_words(tokens), max_tokens=120)) == ({}, 0)


@pytest.mark.parametrize("bank, tail", [((1020, 0, 256), 30), ((8192, 8192 - 1400), 5000)], ids=["short", "long"])
def test_a_picture_has_programs_of_its_own(pack, lane, monkeypatch, bank, tail):
    from mtplx.vision.mrope import build_mrope_positions

    rt, _edge = lane
    _rehearse(pack, rt, monkeypatch, *bank, picture=True)
    ids = [*_words(6), *[PAD] * IMAGE_TOKENS, *_words(tail)]
    table, delta = build_mrope_positions(ids, image_token_id=PAD, image_grids=[GRID], spatial_merge_size=2)
    answer = generate(pack, rt, monkeypatch, ids=ids, table=mx.array(table), delta=int(delta), max_tokens=120)
    assert _outside(answer) == ({}, 0)
