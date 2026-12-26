"""A piece of a group prompt finds the table rows of its tokens fetched, whatever its width.

CPU only: the scheduler, the driver and the table on disk are the real ones, the model is a tiny one.
"""

from __future__ import annotations

import json
import threading

import mlx.core as mx
import numpy as np
import pytest

from mtplx import ple_prefill_lookahead as lookahead
from mtplx.batching.rows_ahead import PART_TOKENS, RowsAhead
from mtplx.commands.forge_qwen4_exp import NGRAM_FILE, NGRAM_KEY, write_ngram_sidecar
from mtplx.models.qwen4_exp import NGramEmbedding, TextArgs, TextModel
from test_shared_reads import LAYERS, Machine, prompt

HEADS = 16


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(17)
    tiny = TextModel(
        TextArgs(
            model_type="qwen4_exp_text", vocab_size=128, hidden_size=32, num_hidden_layers=LAYERS,
            layer_types=(["linear_attention"] * 3 + ["full_attention"]) * (LAYERS // 4),
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=32,
            num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, shared_expert_intermediate_size=16,
            linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
            linear_conv_kernel_dim=4, hc_count=2, hc_lowrank=8, indexer_n_heads=2, indexer_kv_heads=1,
            indexer_head_dim=8, indexer_budget=512, indexer_compress_ratio=4, tie_word_embeddings=False,
            ple_layer_ids=[2], ple_embed_dim=32 * HEADS, ngram_vocab_size_base=2000, ngram_sidecar=True,
        )
    )
    table = tiny.model.layers[1].ple.ple_embedding.ngram_embedding
    source = tmp_path_factory.mktemp("source")
    mx.save_safetensors(str(source / "model.safetensors"), {NGRAM_KEY.format(layer=1, index=0): mx.random.normal((table.rows, table.dim)).astype(mx.bfloat16)})
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {NGRAM_KEY.format(layer=1, index=0): "model.safetensors"}}))
    (source / "config.json").write_text(json.dumps({"model_type": "qwen4_exp", "text_config": {"ple_layer_ids": [2]}}))
    write_ngram_sidecar(source, source / "pack", bits=4, group=32)
    table.attach_sidecar(source / "pack" / NGRAM_FILE)
    mx.eval(tiny.parameters())
    yield tiny
    mx.set_default_device(before)


@pytest.fixture
def read(model, monkeypatch):
    """A prompt's answer, and how many of its forwards got their rows from the table themselves."""

    def answer(ids, *, ahead, writer=False, width=1024):
        monkeypatch.setattr(lookahead, "enabled", lambda: ahead)
        waited, take = [], NGramEmbedding._take_prefill_lookahead

        def taken(table, ids_np, flat):
            rows = take(table, ids_np, flat)
            if ids_np.shape[1] >= PART_TOKENS:
                waited.append(rows is None)
            return rows

        with monkeypatch.context() as patch:
            patch.setattr(NGramEmbedding, "_take_prefill_lookahead", taken)
            patch.setattr(NGramEmbedding, "start_stage_overlap", lambda *a, **k: None)
            machine = Machine(model, patch, width=width)
            machine.coordinator.will_read_from = machine.driver.will_read_from
            if writer:
                machine.writer()
            slot = machine.ask("reader", ids, out=6)
            machine.finish(slot)
        assert slot.error is None
        return list(slot.emitted_tokens), waited, machine.forwards

    return answer


@pytest.mark.parametrize("writer", [False, True])
def test_no_piece_waits_for_its_rows_and_the_answer_is_the_same(read, writer):
    ids = prompt(3, 5000)
    words, waited, _ = read(ids, ahead=True, writer=writer)
    assert len(waited) >= 3 and not any(waited)
    today, waited, _ = read(ids, ahead=False, writer=writer)
    assert len(waited) >= 3 and all(waited) and words == today


def test_the_writers_go_on_while_a_piece_waits_for_the_disk(model, monkeypatch):
    """The first piece of a prompt that was just let in has no rows yet. A chat beside it stood still for 76 ms more."""
    monkeypatch.setattr(lookahead, "enabled", lambda: True)
    monkeypatch.setattr(NGramEmbedding, "start_stage_overlap", lambda *a, **k: None)
    machine = Machine(model, monkeypatch, width=1024)
    machine.coordinator.will_read_from = machine.driver.will_read_from
    writer, disk, stood_still = machine.writer(), threading.Event(), []
    fetch = lookahead.prepare_sidecar_span_rows

    def slow(*a, **k):
        if not disk.wait(5):
            stood_still.append(a[2:4])
        return fetch(*a, **k)

    monkeypatch.setattr(lookahead, "prepare_sidecar_span_rows", slow)
    wrote, reader = writer.tokens_generated, machine.ask("reader", prompt(3, 2000), out=2)
    for _ in range(12):
        machine.sched.step()
    assert not stood_still and writer.tokens_generated >= wrote + 4 and not reader.prompt_tokens_done
    disk.set()
    machine.finish(reader)
    assert reader.error is None and len(reader.emitted_tokens) == 2


@pytest.mark.parametrize("prompts", [1, 3])
def test_a_request_that_ended_keeps_no_rows(model, monkeypatch, prompts):
    """The scheduler keeps the last few thousand of them. Three prompts are read together, and never use theirs."""
    monkeypatch.setattr(lookahead, "enabled", lambda: True)
    monkeypatch.setattr(NGramEmbedding, "start_stage_overlap", lambda *a, **k: None)
    machine = Machine(model, monkeypatch, width=2048)
    machine.coordinator.will_read_from = machine.driver.will_read_from
    slots = [machine.ask(f"a{i}", prompt(3 + i, 600), out=2) for i in range(prompts)]
    machine.finish(*slots)
    assert machine.forwards == [600 * prompts]
    assert all(slot.error is None and not slot.table_rows for slot in slots)


def test_text_that_repeats_itself_is_fetched_ahead_too(read, model, monkeypatch):
    """Half as many different rows as a part asks for, and the reader refuses it, because so few may be in a cache
    that only the model's own thread may use. Every other piece of his agents' prompts then waited 50 to 160 ms."""
    table = model.model.layers[1].ple.ple_embedding.ngram_embedding._sidecar
    monkeypatch.setattr(table, "_hot_cap_rows", 65_536)
    words, waited, _ = read(prompt(3, 40) * 125, ahead=True)
    assert len(waited) >= 3 and not any(waited)
    assert words == read(prompt(3, 40) * 125, ahead=False)[0]


def fetch(start, end):
    numbers = np.arange(start * HEADS, end * HEADS)
    return numbers, {"weight": np.stack([numbers, -numbers], 1), "scales": numbers[:, None] * 3}


def test_a_piece_does_not_wait_for_the_rows_of_other_prompts():
    """Five agents are let in together and the shortest reads first: its rows are the last in the line."""
    busy, go, waited, asked = threading.Event(), threading.Event(), [], []

    def slow(start, end):
        busy.set()
        if not go.wait(3):
            waited.append(start)
        return fetch(start, end)

    others, mine = RowsAhead(slow, 9_999), RowsAhead(lambda *a: (asked.append(a), fetch(*a))[1], 9_999)
    others.want_from(0)
    mine.want_from(700)
    assert busy.wait(3)
    with mine.reading(700, 4_000):
        numbers, matrices = mine.take(0)
    assert not waited and asked == [(700, 4_000)]
    assert numbers.tolist() == matrices["weight"][:, 0].tolist() == list(range(700 * HEADS, 4_000 * HEADS))
    others.close()  # Its client is gone. Nobody waits for the seven parts that were not begun.
    mine.want_from(4_000)
    go.set()
    with mine.reading(4_000, 5_000):
        assert mine.take(0)[0].tolist() == list(range(4_000 * HEADS, 5_000 * HEADS))
    assert not waited


@pytest.mark.parametrize("tokens", [513, 1024, 1300, 9_999])
def test_pieces_of_any_width_get_exactly_their_rows(tokens):
    rows, start, widths = RowsAhead(fetch, tokens), 0, [512, 64, 2048, 700, 1, 4096]
    with rows.reading(0, 1):  # not asked for before
        assert rows.take(0)[0].tolist() == list(range(HEADS))
    rows.want_from(0)
    while start < tokens:
        end = min(tokens, start + widths[start % len(widths)])
        with rows.reading(start, end):
            assert lookahead.active_lookahead() is rows
            numbers, matrices = rows.take(rows.span_index_of(None))
        assert numbers.tolist() == list(range(start * HEADS, end * HEADS))
        assert matrices["weight"][:, 1].tolist() == (-numbers).tolist() and matrices["scales"][:, 0].tolist() == (3 * numbers).tolist()
        rows.want_from(end)
        start = end
    assert not rows._parts and lookahead.active_lookahead() is None
