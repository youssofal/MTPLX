"""The diagnostic that writes a sparse prefill attention call's inputs
(mtplx.kernels.qsa_prefill_dump): off unless its switch names a directory,
one forward, three of its calls, the last 512 rows, values exact."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mtplx.kernels import qsa_prefill_dump as dump

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs MLX arrays on this Mac")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(dump.ENV, raising=False)
    monkeypatch.setattr(dump, "_STATE", {"position": None, "calls": 0, "written": 0, "indexer": None})


def _call(rows, total, seed=0):
    mx.random.seed(seed)
    q = (mx.random.normal((1, 24, rows, 16)) * 0.5).astype(mx.bfloat16)
    keys = (mx.random.normal((1, 2, total + 7, 16)) * 0.5).astype(mx.bfloat16)
    values = mx.random.normal((1, 2, total + 7, 16)).astype(mx.bfloat16)
    ids = mx.arange(rows * 8, dtype=mx.int32).reshape(rows, 8)
    valid = mx.ones((rows, 8), dtype=mx.bool_)
    index_q = mx.random.normal((1, rows, 4, 8)).astype(mx.float32)
    pooled = mx.random.normal((1, total // 4, 8)).astype(mx.bfloat16)
    return q, keys, values, ids, valid, index_q, pooled


def test_nothing_is_written_unless_the_switch_names_a_directory(tmp_path):
    q, keys, values, ids, valid, index_q, pooled = _call(600, 12288 + 600)
    assert not dump.armed()
    dump.note_indexer(index_q, pooled, pos_start=12288, total_tokens=12888)
    assert dump.write(q, keys, values, ids, valid, pos_start=12288, total_tokens=12888, scale=0.0625) is None
    assert dump._STATE == {"position": None, "calls": 0, "written": 0, "indexer": None}
    assert list(tmp_path.iterdir()) == []


def test_three_calls_of_the_first_long_history_forward_are_written(tmp_path, monkeypatch):
    monkeypatch.setenv(dump.ENV, str(tmp_path))
    rows, pos = 600, 12288
    total = pos + rows
    q, keys, values, ids, valid, index_q, pooled = _call(rows, total)
    # A forward with too little history is skipped.
    assert dump.write(q, keys, values, ids, valid, pos_start=8192, total_tokens=8192 + rows, scale=0.0625) is None
    written = []
    for _call_index in range(12):
        dump.note_indexer(index_q, pooled, pos_start=pos, total_tokens=total)
        written.append(dump.write(q, keys, values, ids, valid, pos_start=pos, total_tokens=total, scale=0.0625))
    # A later forward writes nothing.
    assert dump.write(q, keys, values, ids, valid, pos_start=pos + rows, total_tokens=total + rows, scale=0.0625) is None
    assert [i for i, path in enumerate(written) if path] == list(dump.CALLS)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        f"sparse-attention-pos{pos}-call{i:02d}.npz" for i in dump.CALLS
    ]
    data = np.load(written[0])
    first = rows - dump.ROWS
    assert int(data["pos_start"]) == pos + first and int(data["total_tokens"]) == total
    assert int(data["forward_rows"]) == rows and float(data["scale"]) == 0.0625
    assert str(data["q_dtype"]) == str(mx.bfloat16) and str(data["indexer_q_dtype"]) == str(mx.float32)
    # float32 holds the bfloat16 values exactly: casting back gives the bits.
    for name, source in (("q", q[:, :, first:]), ("keys", keys[:, :, :total]), ("values", values[:, :, :total])):
        back = mx.array(data[name]).astype(mx.bfloat16)
        assert np.array_equal(np.array(back.view(mx.uint16)), np.array(source.view(mx.uint16))), name
    assert np.array_equal(data["block_ids"], np.array(ids[first:]))
    assert data["block_valid"].shape == (dump.ROWS, 8)
    assert data["indexer_q"].shape == (1, dump.ROWS, 4, 8)
    assert data["indexer_pooled"].shape == (1, total // 4, 8)
