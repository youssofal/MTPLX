"""Keeping a chat asks each of its checkpoints for its size several times: it is added up once."""

from __future__ import annotations

import mlx.core as mx

from mtplx.cache_state import CacheSnapshot


def test_a_checkpoint_is_weighed_once_and_rows_in_a_page_pool_each_time():
    class Rows:  # a layer in the page pool of a group: it can still move
        nbytes = 100

    row = mx.zeros((2, 8), dtype=mx.float32)
    fixed = CacheSnapshot(states=(None, [row, row]), meta_states=(None, ("a", 1)))
    assert fixed.nbytes == 2 * row.nbytes == fixed.__dict__["_nbytes"]
    moving = CacheSnapshot(states=([row], Rows()), meta_states=())
    assert moving.nbytes == row.nbytes + 100
    Rows.nbytes = 40
    assert moving.nbytes == row.nbytes + 40
