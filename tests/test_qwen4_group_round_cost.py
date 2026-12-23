"""What a group round may cost: warm-up on a changed group size, page lookups per token, and copies per join."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx.engine.site import ReplaySite
from mtplx.kernels import qsa_rows_attend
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
