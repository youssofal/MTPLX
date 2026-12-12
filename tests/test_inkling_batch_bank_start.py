"""Verify the actual bank addresses bound at the Metal launch boundary, on CPU."""

import mlx.core as mx
import pytest
from mlx_lm.models.cache import BatchKVCache, KVCache

from mtplx.models.inkling.cache import commit_fast_batch_kv, ensure_fast_batch_kv, merge_inkling_caches
from mtplx.models.inkling.fast import attend_nax, batch_kernels as bk
from tests.test_inkling_w8_batch_dflash2_cpu import _make_tiny_inkling_model, _make_tree


@pytest.mark.parametrize("lengths", [(2, 7), (123, 125, 122), (18, 1211, 1210, 1), tuple(range(1, 9))])
def test_merged_global_bank_reads_only_real_history(monkeypatch, lengths):
    with mx.stream(mx.cpu):
        batch = len(lengths)
        kvs = []
        for n in lengths:
            kv = KVCache()
            tokens = (1 + mx.arange(n)).astype(mx.float16).reshape(1, 1, n, 1)
            kv.update_and_fetch(mx.repeat(tokens, 128, axis=3), mx.repeat(-tokens, 128, axis=3))
            kvs.append(kv)
        bank = BatchKVCache.merge(kvs)
        q = mx.zeros((batch, 2, 1, 128), mx.float16)
        kr = mx.zeros((batch, 1, 2, 128), mx.float16)
        sink = mx.zeros((batch, 2, 1), mx.float16)
        prof = mx.zeros((batch, 2, 1, 16), mx.float16)
        depths = mx.zeros((batch, 2), mx.int32)

        def launch(*, inputs, template, **_):
            assert dict(template)["HAS_BANK_START"]
            starts, counts = inputs[-1].tolist(), inputs[-4][:, 1].tolist()
            for b, (s, n) in enumerate(zip(starts, counts)):
                assert s == max(lengths) - lengths[b]
                assert inputs[1][b, 0, s:s+n, 0].tolist() == list(range(1, n+1))
                assert inputs[2][b, 0, s:s+n, 0].tolist() == list(range(-1, -n-1, -1))
            return (q.reshape(batch, 2, 128),)

        monkeypatch.setattr(attend_nax, "available", lambda: True)
        monkeypatch.setattr(attend_nax, "_attend_nax_direct_kernel", lambda: launch)
        if batch == 8:
            monkeypatch.delenv(attend_nax.ENV_SWITCH, raising=False)
            assert not bk._attend_nax_multi_slot_ready(8, 4, gpu=True)
            monkeypatch.setenv(attend_nax.ENV_SWITCH, "force")
            assert bk._attend_nax_multi_slot_ready(8, 4, gpu=True)
            assert not bk._attend_nax_multi_slot_ready(8, 5, gpu=True)
            assert not bk._attend_nax_multi_slot_ready(8, 1, gpu=True)
        for packed in (False, True):
            starts, counts, _ = ensure_fast_batch_kv(bank, batch, 1, 128, q.dtype)
            params = mx.array([[n, n, 0, 0] for n in counts], mx.uint32) if packed else None
            out = bk._try_attend_nax_multi_slot(
                q, bank.keys, bank.values, kr, kr, prof, sink, q.reshape(batch, 2, 128),
                mx.array(starts), mx.array(counts), depths.astype(mx.uint32), depths,
                window=0, nsplits=1, gpu=True, nax_params=params,
            )
            assert out is not None
            if not packed:
                append = mx.array([n + 1 for n in lengths], q.dtype).reshape(batch, 1, 1, 1)
                append = mx.repeat(append, 128, axis=3)
                commit_fast_batch_kv(bank, append, -append, [b % 2 for b in range(batch)])


def test_repeated_ragged_shapes_use_contiguous_counts_outside_nax():
    with mx.stream(mx.cpu):
        model, _ = _make_tiny_inkling_model()
        cache = merge_inkling_caches([model.make_cache(), model.make_cache()])
        seen = {}
        for w in (1, 2, 16, 17, 16, 2, 1):
            trees = [_make_tree(list(range(n)), [-1] + [0] * (n - 1)) for n in (1, w)]
            state = bk.prepare_batch_tree_verify_inputs(model, trees, cache, pack_nax=True)
            counts = state.flat_inputs[6]
            if 2 <= w <= 16:
                assert counts.shape == (state.n_visits, 2, 4)
            else:
                assert counts.shape == (state.n_visits, 2) and counts.dtype == mx.int32
            assert seen.setdefault(w, state.geometry) == state.geometry
