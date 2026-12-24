"""What a group round may cost: warm-up on a changed group size, page lookups per token, copies per join, and the dense tile."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.engine.site import ReplaySite
from mtplx.kernels import one_read_group, qsa_rows_attend, qwen4_qproduct
from mtplx.models import qwen4_exp as q4


@pytest.fixture(autouse=True)
def _only_the_kernels_under_test(monkeypatch):
    """``one_read_group`` is on by default and has tests of its own (``test_one_read_group.py``)."""
    monkeypatch.setattr(one_read_group, "available", lambda: False)


def _plans(site: ReplaySite, monkeypatch) -> None:
    from mtplx.engine import runtime

    monkeypatch.setattr(runtime, "mode", lambda: "auto")
    monkeypatch.setattr(site, "_resolve_engine", lambda: SimpleNamespace())


def test_a_new_group_step_is_recorded_on_its_first_round(monkeypatch) -> None:
    site = ReplaySite("t.group", family_spans_rows=True)
    _plans(site, monkeypatch)
    # A stream joined or ended, or the depth changed. Nothing is learnt from an unrecorded round.
    for rows, depth in ((4, 1), (3, 1), (3, 0)):
        assert site.plan(("B", rows, depth), family=(frozenset({"law"}), depth)) is True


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


def test_only_shared_rounds_multiply_with_the_packed_codes(monkeypatch) -> None:
    from mtplx.kernels import nax_codes

    dtype, seen = mx.bfloat16, []
    monkeypatch.setattr(nax_codes, "product", lambda x, w, s, b: seen.append(x.shape) or mx.zeros((x.shape[0], w.shape[0]), dtype=dtype))
    monkeypatch.setattr(nax_codes, "PROVEN", {dtype})

    def product(streams: int, rows: int, bits: int = 8, k: int = 2048):
        side = mx.zeros((4096, k // 64), dtype=dtype)
        return qwen4_qproduct.group_product(
            mx.zeros((streams, rows, k), dtype=dtype), mx.zeros((4096, k * bits // 32), dtype=mx.uint32), side, side, bits=bits, group_size=64)

    assert product(4, 4) is None  # one lossless stream keeps its kernels, whatever it checks
    with qwen4_qproduct.group_round():
        assert product(4, 4).shape == (4, 4, 4096) and product(2, 4).shape == (2, 4, 4096)
        assert product(3, 1) is None and product(5, 4) is None  # row counts the check at load does not cover
        assert product(2, 4, bits=4) is None and product(2, 4, k=2048 + 64) is None
        monkeypatch.setattr(nax_codes, "PROVEN", set())
        assert product(4, 4) is None  # the check did not pass on this Mac
    assert seen == [(16, 2048), (8, 2048)]


def test_only_a_shared_round_attends_on_the_matrix_units(monkeypatch) -> None:
    from mtplx.kernels import qsa_group_attend

    dtype = mx.bfloat16
    q, pages = mx.zeros((2, 16, 3, 256), dtype=dtype), mx.zeros((4, 2, 256, 256), dtype=dtype)
    table, listed, seen = mx.zeros((2, 16), dtype=mx.int32), mx.zeros((2, 3, 2052), dtype=mx.int32), mx.ones((2, 3, 2052), dtype=mx.bool_)
    monkeypatch.setattr(qsa_group_attend, "attention", lambda *a: "matrix units")
    monkeypatch.setattr(qsa_rows_attend, "paged_batched_scores", lambda *a, **k: mx.zeros((2, 2, 8, 3, 2052)))
    monkeypatch.setattr(qsa_rows_attend, "paged_batched_values", lambda *a, **k: "row by row")
    monkeypatch.setattr(qsa_group_attend, "PROVEN", {dtype})
    attend = lambda: qsa_rows_attend.paged_batched_attention(q, pages, pages, table, listed, seen, 0.0625)
    assert attend() == "row by row"  # one lossless stream
    with qwen4_qproduct.group_round():
        assert attend() == "matrix units"
        monkeypatch.setattr(qsa_group_attend, "PROVEN", set())
        assert attend() == "row by row"  # the check did not pass on this Mac


@pytest.mark.parametrize("products, attention, served", [
    (lambda *_: 0.002, lambda _: 0.002, {"group_products", "group_attention"}),
    (lambda rows, *_: 0.02 if rows == 12 else 0.002, lambda _: 0.002, {"group_attention"}),
    (lambda rows, *_: float("nan") if rows == 15 else 0.002, lambda _: float("nan"), set()),
    (lambda *_: 0.002, lambda _: 1 // 0, {"group_products"}),
])
def test_a_group_kernel_that_is_wrong_or_cannot_run_is_named_and_not_used(tmp_path, monkeypatch, products, attention, served) -> None:
    from mtplx.kernels import launch_cuts, nax_codes, qsa_group_attend
    from mtplx.kernels.first_use import ProofCache

    for kernel, error in ((nax_codes, products), (qsa_group_attend, attention)):
        monkeypatch.setattr(kernel, "available", lambda: True)
        monkeypatch.setattr(kernel, "PROVEN", set())
        monkeypatch.setattr(kernel, "error", error)
    monkeypatch.setattr(launch_cuts, "_DECLINED", {})
    monkeypatch.setenv(launch_cuts.ENV, "a,+group_products,+group_attention")
    proofs = ProofCache({"this": "Mac"}, tmp_path)
    report = qwen4_qproduct.install_group_kernels(mx.bfloat16, proofs)
    assert {cut for cut, verdict in report.items() if "refused" not in verdict} == served
    assert {k.CUT for k in (nax_codes, qsa_group_attend) if k.PROVEN == {mx.bfloat16}} == served
    assert set(launch_cuts._DECLINED) == {"group_products", "group_attention"} - served  # health names it
    assert proofs.checks == 2


@pytest.mark.parametrize("switch, served", [
    (None, set()), ("a,+moe_wide", set()), ("a,+group_products", {"group_products"}),
    ("a,+moe_wide,+group_products,+group_attention", {"group_products", "group_attention"}),
])
def test_a_group_kernel_serves_only_when_the_switch_has_its_name(tmp_path, monkeypatch, switch, served) -> None:
    """They round differently, so none is a default before the founder's go (``launch_cuts.ADMITTED_BEYOND_A``)."""
    from mtplx.kernels import launch_cuts, nax_codes, qsa_group_attend
    from mtplx.kernels.first_use import ProofCache

    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    if switch:
        monkeypatch.setenv(launch_cuts.ENV, switch)
    for kernel in (nax_codes, qsa_group_attend):
        monkeypatch.setattr(kernel, "available", lambda: True)
        monkeypatch.setattr(kernel, "check", lambda dtype: (0.002, None))
        monkeypatch.setattr(kernel, "PROVEN", set())
    assert set(qwen4_qproduct.install_group_kernels(mx.bfloat16, ProofCache({"this": "Mac"}, tmp_path))) == served


def test_a_group_kernel_is_checked_once_and_not_at_every_start(tmp_path, monkeypatch) -> None:
    from mtplx.kernels import launch_cuts, nax_codes, qsa_group_attend
    from mtplx.kernels.first_use import ProofCache

    monkeypatch.setenv(launch_cuts.ENV, "a,+group_products,+group_attention")
    checks = []
    for kernel in (nax_codes, qsa_group_attend):
        monkeypatch.setattr(kernel, "available", lambda: True)
        monkeypatch.setattr(kernel, "check", lambda dtype: checks.append(dtype) or (0.002, None))
    for _start in range(3):
        for kernel in (nax_codes, qsa_group_attend):
            monkeypatch.setattr(kernel, "PROVEN", set())
        report = qwen4_qproduct.install_group_kernels(mx.bfloat16, ProofCache({"this": "Mac"}, tmp_path))
        assert report == {"group_products": {"error": 0.002}, "group_attention": {"error": 0.002}}
        assert nax_codes.PROVEN == qsa_group_attend.PROVEN == {mx.bfloat16}
    assert len(checks) == 2


def test_the_group_kernels_are_close_to_exact_arithmetic_on_this_gpu() -> None:
    from mtplx.kernels import nax_codes, qsa_group_attend

    if not nax_codes.available():
        pytest.skip("needs a GPU with matrix units")
    for dtype in (mx.bfloat16, mx.float16):
        assert nax_codes.check(dtype)[1] is None and qsa_group_attend.check(dtype)[1] is None
    w, s, b = mx.quantize((mx.random.normal((2048, 4096), key=mx.random.key(3)) * 0.02).astype(mx.bfloat16), group_size=64, bits=8)
    x = mx.random.normal((12, 4096), key=mx.random.key(4)).astype(mx.bfloat16)
    exact = x.astype(mx.float32) @ mx.dequantize(w, s.astype(mx.float32), b.astype(mx.float32), group_size=64, bits=8).T
    got = nax_codes.product(x, w, s, b).astype(mx.float32)
    assert float((mx.linalg.norm(got - exact) / mx.linalg.norm(exact)).item()) < nax_codes.MAX_ERROR


def test_a_group_drafts_from_the_likely_words_and_names_them_in_the_whole_vocabulary(monkeypatch) -> None:
    from mlx import nn

    from mtplx.batching import qwen4_mtp_graph as graphs
    from mtplx.sampling import SamplerConfig

    mx.random.seed(3)
    whole, words = nn.QuantizedLinear(64, 512, bias=False, bits=4), mx.array(np.random.default_rng(0).permutation(512)[:128].astype(np.int32))
    short = nn.QuantizedLinear(64, 128, bias=False, bits=4)
    short.weight, short.scales, short.biases = whole.weight[words], whole.scales[words], whole.biases[words]
    monkeypatch.setattr(graphs, "_GraphCache", lambda banks, *_, **__: SimpleNamespace(leaves=lambda: banks))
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
    for stream in streams:
        stream.extra["committed_tokens"] += [500] * 12  # a fifth of the window: the rare names of ordinary code
    assert runner._drafts_short(streams, (sampled, greedy))
    streams[1].extra["committed_tokens"] += [500] * 40  # another script
    assert not runner._drafts_short(streams, (sampled, greedy))
    streams[1].extra["committed_tokens"] += [5] * 64
    assert runner._drafts_short(streams, (sampled, greedy))
    runner.short_head = None
    assert not runner._drafts_short(streams, (sampled, greedy))
