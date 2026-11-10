"""The selection-overlap diagnostic: its arithmetic, and that it is inert unset."""

from __future__ import annotations

import json

import mlx.core as mx
import numpy as np
import pytest

from mtplx.kernels import prefill_select_stats as pss

ENV = "MTPLX_QWEN4_PREFILL_SELECT_STATS"


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv(ENV + "_CALLS", raising=False)
    monkeypatch.setattr(pss, "_STATE", {"calls": 0})


def test_rows_that_agree_have_a_union_of_one_row():
    ids = np.tile(np.arange(512, dtype=np.int32) * 3, (128, 1))
    stats = pss.union_stats(ids, np.ones_like(ids, dtype=bool))
    assert stats["valid_per_row_mean"] == 512
    assert stats["adjacent_rows_shared_blocks_mean"] == 512
    for group in ("2", "16", "64"):
        assert stats["groups"][group]["union_max"] == 512
        assert stats["groups"][group]["union_over_one_row"] == 1.0


def test_disjoint_rows_have_a_union_of_the_group():
    ids = np.arange(64 * 512, dtype=np.int32).reshape(64, 512)
    stats = pss.union_stats(ids, np.ones_like(ids, dtype=bool))
    assert stats["adjacent_rows_shared_blocks_mean"] == 0
    assert stats["groups"]["16"]["union_mean"] == 16 * 512
    assert stats["groups"]["16"]["union_over_one_row"] == 16.0
    assert stats["groups"]["64"]["union_max"] == 64 * 512


def test_invalid_slots_do_not_count():
    ids = np.zeros((8, 512), dtype=np.int32)
    ids[:, :100] = np.arange(100)
    valid = np.zeros((8, 512), dtype=bool)
    valid[:, :100] = True
    stats = pss.union_stats(ids, valid)
    assert stats["valid_per_row_mean"] == 100
    assert stats["groups"]["8"]["union_mean"] == 100
    assert "16" not in stats["groups"]  # no full group of 16 in 8 rows


def test_unset_it_writes_nothing_and_counts_nothing(tmp_path):
    pss.note(mx.zeros((4, 512), dtype=mx.int32), mx.ones((4, 512), dtype=mx.bool_), pos_start=0, total_tokens=4)
    assert pss.path() == ""
    assert pss._STATE["calls"] == 0
    assert list(tmp_path.iterdir()) == []


def test_set_it_appends_one_line_per_call_up_to_the_limit(tmp_path, monkeypatch):
    target = tmp_path / "select.jsonl"
    monkeypatch.setenv(ENV, str(target))
    monkeypatch.setenv(ENV + "_CALLS", "2")
    ids = mx.array(np.tile(np.arange(512, dtype=np.int32), (32, 1)))
    valid = mx.ones((32, 512), dtype=mx.bool_)
    for _ in range(3):
        pss.note(ids, valid, pos_start=4096, total_tokens=4128)
    rows = [json.loads(line) for line in target.read_text().splitlines()]
    assert [row["call"] for row in rows] == [1, 2]
    assert rows[0]["rows"] == 32 and rows[0]["pos_start"] == 4096 and rows[0]["total_tokens"] == 4128
    assert rows[0]["groups"]["16"]["union_over_one_row"] == 1.0


def test_a_selection_it_cannot_read_is_said_in_the_file_not_raised(tmp_path, monkeypatch):
    target = tmp_path / "select.jsonl"
    monkeypatch.setenv(ENV, str(target))
    pss.note(object(), object(), pos_start=0, total_tokens=8)
    (row,) = [json.loads(line) for line in target.read_text().splitlines()]
    assert "skipped" in row and row["call"] == 1
