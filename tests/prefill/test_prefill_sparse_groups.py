"""Row-group block-sparse prefill attention: same attention as one row at a time.

These tests pin what the lane computes: every row attends exactly its own
valid, complete selected blocks plus its causal tail, whatever its neighbours
selected; that it declines where it should; and that the model's entry is
inert unless the switch names a group size and the forward is a prefill.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mtplx.kernels import prefill_sparse_groups as psg


def _case(rows, total, dim=16, seed=0, change=3, holes=False):
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)
    q = mx.random.normal((1, 24, rows, dim)).astype(mx.float32)
    k = mx.random.normal((1, 2, total, dim)).astype(mx.float32)
    v = mx.random.normal((1, 2, total, dim)).astype(mx.float32)
    pos = total - rows
    slots = 24
    ids = np.empty((rows, slots), dtype=np.int32)
    cur = rng.choice((pos + 1) // 4, slots, replace=False)
    for r in range(rows):
        if r:
            cur = cur.copy()
            cur[rng.choice(slots, change, replace=False)] = rng.choice((pos + r + 1) // 4 + 2, change)
        ids[r] = cur
    valid = np.ones((rows, slots), dtype=bool)
    if holes:
        valid[rng.random((rows, slots)) < 0.2] = False
    return q, k, v, ids, valid, pos


def _one_row_at_a_time(q, k, v, ids, valid, pos, total, scale):
    """The definition: each row against its own distinct valid complete blocks and tail."""

    qn, kn, vn = (np.array(a, dtype=np.float64) for a in (q, k, v))
    rows = qn.shape[2]
    out = np.zeros_like(qn)
    for r in range(rows):
        p = pos + r
        complete = (p + 1) // 4
        blocks = sorted({int(b) for b, ok in zip(ids[r], valid[r]) if ok and 0 <= b < complete})
        tokens = [4 * b + j for b in blocks for j in range(4)] + list(range(4 * complete, p + 1))
        for h in range(24):
            scores = kn[0, h // 12, tokens] @ qn[0, h, r] * scale
            w = np.exp(scores - scores.max())
            out[0, h, r] = (w / w.sum()) @ vn[0, h // 12, tokens]
    return out


@pytest.fixture
def on_cpu():
    """The definition is checked on the CPU backend: this Mac's GPU matrix
    product is only good to about 3e-3 in float32 (measured: the same plain
    ops give 1.7e-7 against float64 on the CPU), which would hide a row that
    was handed one block too many."""

    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(before)


@pytest.mark.parametrize("total,group,holes", [(256, 8, False), (259, 16, False), (322, 16, True), (201, 32, True)])
def test_every_row_attends_its_own_blocks_and_tail(total, group, holes, on_cpu):
    q, k, v, ids, valid, pos = _case(64, total, seed=total, holes=holes)
    got = psg.sparse_groups(
        q, k, v, mx.array(ids), mx.array(valid),
        pos_start=pos, total_tokens=total, scale=0.25, group=group, max_union_blocks=4096, slice_rows=32,
    )
    assert got is not None
    want = _one_row_at_a_time(q, k, v, ids, valid, pos, total, 0.25)
    # float32 against float64; a row given a block it did not select (even
    # with a small weight) or a wrong tail is off by 1e-3 and more.
    assert np.abs(np.array(got, dtype=np.float64) - want).max() < 2e-5


def test_it_declines_what_it_does_not_serve():
    q, k, v, ids, valid, pos = _case(64, 256)
    kw = dict(pos_start=pos, total_tokens=256, scale=0.25)
    ids_mx, valid_mx = mx.array(ids), mx.array(valid)
    assert psg.sparse_groups(q, k, v, ids_mx, valid_mx, group=24, **kw) is None  # rows not a multiple
    assert psg.sparse_groups(q, k, v, ids_mx, valid_mx, group=16, max_union_blocks=8, **kw) is None  # union too wide
    assert psg.sparse_groups(q[:, :12], k, v, ids_mx, valid_mx, group=16, **kw) is None  # not twelve heads a KV head


def test_union_sizes_count_distinct_valid_complete_blocks():
    ids = mx.array(np.array([[0, 1, 2, 900], [1, 2, 3, 3]] * 2, dtype=np.int32))
    valid = mx.array(np.array([[True, True, False, True], [True, True, True, True]] * 2))
    _, sizes, _ = psg.union_blocks(ids, valid, pos_start=40, group=2)
    # block 900 is past what row 40 can see; slot 2 of the first row is a hole
    assert sizes.tolist() == [4, 4]


def test_close_to_the_per_row_kernel_at_the_real_geometry():
    flash = pytest.importorskip("mtplx.kernels.qsa_prefill_flash")
    rows, total = 1024, 12288
    rng = np.random.default_rng(3)
    mx.random.seed(3)
    q = (mx.random.normal((1, 24, rows, 256)) * 0.5).astype(mx.bfloat16)
    k = (mx.random.normal((1, 2, total, 256)) * 0.5).astype(mx.bfloat16)
    v = (mx.random.normal((1, 2, total, 256)) * 0.5).astype(mx.bfloat16)
    pos = total - rows
    cur = rng.choice((pos + 1) // 4, 512, replace=False)
    ids = np.empty((rows, 512), dtype=np.int32)
    for r in range(rows):
        if r:
            # the indexer's top-k names distinct blocks; keep each row distinct
            fresh = np.setdiff1d(rng.choice((pos + r + 1) // 4, 64, replace=False), cur)[:8]
            cur = cur.copy()
            cur[rng.choice(512, len(fresh), replace=False)] = fresh
        ids[r] = np.sort(cur)
    ids_mx, valid = mx.array(ids), mx.ones((rows, 512), dtype=mx.bool_)
    kw = dict(pos_start=pos, total_tokens=total, scale=256 ** -0.5)
    if not flash.qsa_prefill_flash_supported(q, k, v, ids_mx, valid, **kw):
        pytest.skip("the per-row tensor-unit kernel does not serve this Mac")
    want = np.array(flash.qsa_prefill_flash(q, k, v, ids_mx, valid, **kw).astype(mx.float32))
    got = psg.sparse_groups(q, k, v, ids_mx, valid, group=16, max_union_blocks=4096, **kw)
    assert got is not None
    got = np.array(got.astype(mx.float32))
    rms = np.sqrt(((got - want) ** 2).mean()) / np.sqrt((want ** 2).mean())
    assert rms < 0.01, rms


def test_the_entry_is_inert_unset_and_outside_prefill(monkeypatch):
    from mtplx.attention_context import attention_phase

    q, k, v, ids, valid, pos = _case(64, 256)
    args = (q, k, v, mx.array(ids), mx.array(valid))
    kw = dict(pos_start=pos, total_tokens=256, scale=0.25)
    monkeypatch.setattr(psg, "_STATS", {"served": 0, "declined": 0})
    monkeypatch.delenv("MTPLX_QWEN4_PREFILL_SPARSE_GROUPS", raising=False)
    with attention_phase("prefill"):
        assert psg.attend(*args, **kw) is None
    assert psg.stats() == {"served": 0, "declined": 0}
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_SPARSE_GROUPS", "16")
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_SPARSE_GROUPS_MAX_UNION", "4096")
    assert psg.attend(*args, **kw) is None  # no phase
    with attention_phase("decode_verify"):
        assert psg.attend(*args, **kw) is None
    with attention_phase("prefill"):
        out = psg.attend(*args, **kw)
        direct = psg.sparse_groups(*args, group=16, max_union_blocks=4096, **kw)
    assert out is not None and mx.array_equal(out, direct).item()
    assert psg.stats() == {"served": 1, "declined": 2}
