"""What a group round may cost: warm-up on a changed group size, page lookups per token, copies per join, and the dense tile."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.engine.site import ReplaySite
from mtplx.kernels import qsa_rows_attend, qwen4_qproduct
from mtplx.models import qwen4_exp as q4


def _plans(site: ReplaySite, monkeypatch) -> None:
    from mtplx.engine import runtime

    monkeypatch.setattr(runtime, "mode", lambda: "auto")
    monkeypatch.setattr(site, "_resolve_engine", lambda: SimpleNamespace())


def test_a_new_group_size_is_recorded_on_its_first_round(monkeypatch) -> None:
    site = ReplaySite("t.group", family_warm_calls=0)
    _plans(site, monkeypatch)
    family = (frozenset({"law"}), 1)
    # The step has never run here: its first size pays the warm calls.
    assert [site.plan(("B", 4), family=family) for _ in range(3)] == [False, False, True]
    site._note_live_family(family)
    # A stream ended or joined. Nothing is left to learn from an unrecorded round.
    assert site.plan(("B", 3), family=family) is True
    # Another step keeps its own warm calls.
    assert site.plan(("B", 3, "plain"), family=(frozenset({"law"}), 0)) is False


def test_other_sites_keep_their_one_warm_call(monkeypatch) -> None:
    site = ReplaySite("t.single")
    _plans(site, monkeypatch)
    site._note_live_family("f")
    assert [site.plan("bigger bank", family="f") for _ in range(2)] == [False, True]


def test_paged_value_read_looks_a_page_up_once_per_token() -> None:
    source, why = qsa_rows_attend._library_templates_paged()
    if source is None:
        pytest.skip(why)
    # Two loops over tokens, one lookup each, none inside a column loop.
    assert source.count("mtplx_page_table[mtplx_page]") == 2
    assert source.count("inter[tn] = mtplx_row[tn];") == 2
    for loop in source.split("for (int tn = 0; tn < TN; tn++) {")[1:]:
        assert "mtplx_page_table" not in loop.split("}")[0]


def _stream(rows: int, seed: int) -> q4.QSACache:
    cache = q4.QSACache(4)
    keys = mx.random.split(mx.random.key(seed), 4)
    cap = rows + 100  # a live bank has room behind its last row
    cache.kv.keys = mx.random.normal((1, 2, cap, 8), key=keys[0])
    cache.kv.values = mx.random.normal((1, 2, cap, 8), key=keys[1])
    cache.raw_keys = mx.random.normal((1, cap, 4), key=keys[2])
    cache.pooled = mx.random.normal((1, cap // 4, 4), key=keys[3])
    cache.kv.offset, cache.pooled_len = rows, rows // 4
    return cache


def _same_rows(got: q4.QSACache, want: q4.QSACache, rows: int) -> bool:
    return all(
        bool(mx.array_equal(a, b))
        for a, b in (
            (got.kv.keys[:, :, :rows], want.kv.keys[:, :, :rows]),
            (got.kv.values[:, :, :rows], want.kv.values[:, :, :rows]),
            (got.raw_keys[:, :rows], want.raw_keys[:, :rows]),
            (got.pooled[:, : rows // 4], want.pooled[:, : rows // 4]),
        )
    )


def test_a_context_joins_and_leaves_whole_even_in_scattered_pages() -> None:
    lengths = [16 * 5 + 3, 16 * 2, 16 * 7 + 1, 9]
    streams = [_stream(n, i) for i, n in enumerate(lengths)]
    group = q4.PagedBatchedQSACache.from_single_caches(streams, page_size=16)
    # Two streams end. The next one is longer than any hole they leave.
    group = group.drop_slots([1, 3])
    late = _stream(16 * 11 + 5, 9)
    group = group.append_single_caches([late], paged=True)
    pages = group._slot_pages[2]
    assert pages == sorted(pages) and len(q4._page_runs(pages)) > 1
    for slot, (stream, rows) in enumerate(((streams[1], 32), (streams[3], 9), (late, 181))):
        assert _same_rows(group.extract_slot(slot), stream, rows)


def test_a_long_context_is_a_few_copies_not_one_per_page(monkeypatch) -> None:
    written = []
    real = mx.array.__setitem__
    monkeypatch.setattr(mx.array, "__setitem__", lambda a, at, new: (written.append(at), real(a, at, new))[1])
    q4.PagedBatchedQSACache.from_single_caches([_stream(16 * 40 + 3, 1), _stream(16 * 50, 2)], page_size=16)
    assert len(written) <= 4 * (2 + 1)  # four banks, whole pages and a tail


def test_a_leaving_stream_keeps_room_for_its_tool_result():
    """An agent that comes back with a few thousand tokens writes them into the bank it left with."""

    with mx.stream(mx.cpu):
        n, new = 9_000, 200
        banks = []
        for seed in (1, 2):
            c = q4.QSACache(4)
            c.kv.keys = mx.random.normal((1, 2, n, 8), key=mx.random.key(seed))
            c.kv.values = c.kv.keys + 1
            c.raw_keys, c.pooled = c.kv.keys[:, 0], c.kv.keys[:, 0, : n // 4]
            c.kv.offset, c.pooled_len = n, n // 4
            banks.append([c])
        group = q4.merge_qwen4_caches(banks, paged=True)
        left = q4.extract_qwen4_slot_cache(group, 0)[0]
        rows = left.kv.keys.shape[2]
        assert n + new <= rows == q4.bank_rows(n) <= n * 17 // 16
        assert left.raw_keys.shape[1] == rows and left.pooled.shape[1] == rows // 4
        assert mx.array_equal(left.kv.keys[:, :, :n], banks[0][0].kv.keys)
        assert mx.array_equal(left.raw_keys[:, :n], banks[0][0].raw_keys)

        tail = mx.ones((1, 2, new, 8))
        with q4.qsa_rows_target(q4.bank_rows(n + new)):
            left.write_raw(tail[:, 0])
            keys, _ = left.kv.update_and_fetch(tail, tail)
        assert left.kv.keys.shape[2] == rows, "the bank grew although the tool result fits"
        assert mx.array_equal(keys, mx.concatenate([banks[0][0].kv.keys, tail], axis=2))


def test_only_a_shared_round_takes_the_matrix_unit_tile(monkeypatch) -> None:
    from mtplx.kernels import nax_q8_matmul

    monkeypatch.setattr(nax_q8_matmul, "smode_enabled", lambda: True)
    monkeypatch.setattr(nax_q8_matmul, "serves", lambda *a, **k: True)
    monkeypatch.setattr(nax_q8_matmul, "nax_q8_matmul", lambda *a, **k: "tile")
    shape = (2048, 4096, 64, mx.bfloat16)
    monkeypatch.setattr(qwen4_qproduct, "_GROUP_TILE", {(8, *shape), (16, *shape)})

    def tile(rows: int, bits: int = 8):
        side = mx.zeros((4096, 32), dtype=mx.bfloat16)
        return qwen4_qproduct._maybe_nax_tile(
            mx.zeros((rows, 2048), dtype=mx.bfloat16), mx.zeros((4096, 512), dtype=mx.uint32), side, side,
            rows=rows, k=2048, n=4096, bits=bits, group_size=64, mode="affine",
        )

    assert [tile(rows) for rows in (4, 8, 16, 24)] == [None] * 4  # one lossless stream keeps its kernels
    with qwen4_qproduct.group_round():
        assert [tile(rows) for rows in (4, 8, 16, 24)] == [None, "tile", "tile", None]
        assert tile(12) is None  # a size the proof at load did not pass
        assert tile(8, bits=4) is None
    assert tile(8) is None


def _quantized(k: int, n: int) -> SimpleNamespace:
    w, s, b = mx.quantize((mx.random.normal((n, k), key=mx.random.key(3)) * 0.02).astype(mx.bfloat16), group_size=64, bits=8)
    return SimpleNamespace(_qproduct_k=k, _qproduct_n=n, weight=w, scales=s, biases=b, group_size=64, bits=8)


def test_a_size_that_is_wrong_or_cannot_run_keeps_its_kernels(monkeypatch) -> None:
    from mtplx.kernels import nax_q8_matmul

    monkeypatch.setattr(nax_q8_matmul, "smode_enabled", lambda: True)
    monkeypatch.setattr(nax_q8_matmul, "serves", lambda *a, **k: True)
    monkeypatch.setattr(qwen4_qproduct, "_GROUP_TILE", set())

    def product(x, w, s, b, *, group_size):
        if w.shape[0] == 8192:
            raise RuntimeError("no such pipeline")
        y = mx.quantized_matmul(x.astype(mx.float32), w, s.astype(mx.float32), b.astype(mx.float32), group_size=group_size, bits=8)
        return y * (1.02 if x.shape[0] == 12 else 1.0)

    monkeypatch.setattr(nax_q8_matmul, "nax_q8_matmul", product)
    report = qwen4_qproduct.prove_group_tile([_quantized(2048, 4096), _quantized(2048, 8192)])
    assert {key[0] for key in qwen4_qproduct._GROUP_TILE} == {6, 8, 9, 10, 14, 15, 16}
    assert set(report["refused"]) == {"12 rows of 2048x4096", "2048x8192"}


def test_the_tile_is_close_to_the_exact_product_on_this_gpu(monkeypatch) -> None:
    from mtplx.kernels import nax_q8_matmul

    if mx.default_device() == mx.cpu or not nax_q8_matmul.smode_enabled():
        pytest.skip("needs a GPU with matrix units")
    monkeypatch.setattr(qwen4_qproduct, "_GROUP_TILE", set())
    report = qwen4_qproduct.prove_group_tile([_quantized(2048, 4096), _quantized(4096, 2048)])
    assert report["refused"] == {} and report["sizes"] == 2 * len(qwen4_qproduct.GROUP_TILE_ROWS)
    assert 0.0 < report["worst_error"] < qwen4_qproduct.GROUP_TILE_MAX_ERROR


def test_a_group_drafts_from_the_likely_words_and_names_them_in_the_whole_vocabulary(monkeypatch) -> None:
    from mlx import nn

    from mtplx.batching import qwen4_mtp_graph as graphs
    from mtplx.sampling import SamplerConfig

    mx.random.seed(3)
    whole, words = nn.QuantizedLinear(64, 512, bias=False, bits=4), mx.array(np.random.default_rng(0).permutation(512)[:128].astype(np.int32))
    short = nn.QuantizedLinear(64, 128, bias=False, bits=4)
    short.weight, short.scales, short.biases = whole.weight[words], whole.scales[words], whole.biases[words]
    monkeypatch.setattr(graphs, "_GraphCache", lambda banks, *_: SimpleNamespace(leaves=lambda: banks))
    lm = SimpleNamespace(
        args=SimpleNamespace(vocab_size=512),
        model=SimpleNamespace(args=SimpleNamespace(indexer_compress_ratio=4), embed_tokens=lambda ids: mx.random.normal((ids.shape[0], 1, 64), key=mx.random.key(9))),
        mtp=SimpleNamespace(fuse_and_run=lambda hidden, embed, _cache: hidden + embed, hyper_connection_mixer=lambda h: h), _head_logits=whole)
    law = [SamplerConfig(temperature=1.0, top_k=20, top_p=0.95), SamplerConfig(temperature=0.0), SamplerConfig(temperature=1.0, top_k=20, top_p=0.95)]
    hidden, draws = mx.random.normal((3, 1, 64), key=mx.random.key(1)), mx.random.uniform(shape=(3, 3, 3), key=mx.random.key(2))
    graph = graphs.RoundGraph(lm, 2, law, 0, 0, short_head=(short, words))
    ids, near, mass, *_ = graph.draft(mx.zeros((3, 4), dtype=mx.int32), hidden, draws)
    table = set(np.array(words).tolist())
    assert ids.shape == (3, 3) and set(np.array(ids[:, 1:]).ravel().tolist()) <= table
    assert set(np.array(near).ravel().tolist()) <= table and np.allclose(np.array(mass.sum(axis=-1)), 1.0, atol=1e-5)
    # The greedy stream takes the best of the likely words, scored by the whole head's own rows.
    scores = np.array(whole(hidden + lm.model.embed_tokens(mx.zeros((3, 1), dtype=mx.int32)))[1, 0])
    assert int(ids[1, 1]) == max(table, key=lambda t: scores[t])


def test_a_stream_in_another_script_takes_its_group_back_to_every_word(monkeypatch) -> None:
    from mtplx.batching.qwen4_mtp import _Runner

    head = SimpleNamespace(_host_ids=np.arange(100), _vocab_rows=1000, _ranked_digest="first hundred")
    runner = _Runner.__new__(_Runner)
    runner.lm, runner.short_head = SimpleNamespace(_mtplx_frspec_draft_head=head), ("projection", "ids")
    streams = [SimpleNamespace(extra={"committed_tokens": [t % 100 for t in range(80)]}) for _ in range(2)]
    sampled, greedy, open_ended = (False, 1.0, 20, 0.95, 0.0), (True, 0.0, 0, 1.0, 0.0), (False, 1.0, 0, 1.0, 0.0)
    assert runner._drafts_short(streams, (sampled, greedy))
    assert not runner._drafts_short(streams, (sampled, open_ended))  # its law needs every word
    streams[1].extra["committed_tokens"] += [500] * 8
    assert not runner._drafts_short(streams, (sampled, greedy))
    streams[1].extra["committed_tokens"] += [5] * 64
    assert runner._drafts_short(streams, (sampled, greedy))
    runner.short_head = None
    assert not runner._drafts_short(streams, (sampled, greedy))
