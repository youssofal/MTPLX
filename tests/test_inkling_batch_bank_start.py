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


def test_a_groups_bank_grows_like_one_chats_or_by_less_where_memory_is_short():
    from mtplx.models.inkling.batch_generation import _prepare_decode_round_memory

    with mx.stream(mx.cpu):
        def grow(limit, *, batch=6, remaining=2048, reason="ok"):
            kv = BatchKVCache([0] * batch)
            kv.keys = kv.values = mx.zeros((batch, 1, 2129, 1), mx.bfloat16)
            kv._idx = 2129
            ensure_fast_batch_kv(kv, batch, 1, 1, mx.bfloat16)
            asked = []

            def check(size):
                capacity, rest = divmod(size, 2 * batch * 2)
                assert not rest and kv.keys.shape[2] == 2129
                asked.append(capacity)
                if reason == "pressure_abort":
                    return False, {"reason": reason}
                return capacity <= limit, {"reason": reason if capacity <= limit else "engine_limit"}

            _prepare_decode_round_memory([kv], 4, max_remaining_tokens=remaining, decode_growth_check=check)
            assert kv._mtplx_bank_end == [2129] * batch
            return kv.keys.shape[2], asked

        for batch, remaining in (6, 2048), (6, 100), (2, 2048):  # one size, whoever writes and however much
            assert grow(4096, batch=batch, remaining=remaining) == (4096, [4096])
        assert grow(3072) == (3072, [4096, 3072])
        assert grow(2560) == (2560, [4096, 3072, 2560])
        with pytest.raises(MemoryError, match="KV bank growth"):
            grow(2559)
        with pytest.raises(MemoryError, match="pressure_abort"):
            grow(4096, reason="pressure_abort")
        assert grow(4096, reason="allocator_reading_unavailable")[0] == 3072  # whole steps only on a real reading


def test_a_chat_that_leaves_gives_its_rows_back_in_whole_steps():
    from mtplx.models.inkling.cache import filter_inkling_batch_cache

    with mx.stream(mx.cpu):
        def left(keep, *, starts=(0, 7000, 9100), ends=(9200, 9210, 9190), cap=12288):
            kv = BatchKVCache([0] * 3)
            kv.keys = mx.arange(3 * cap).reshape(3, 1, cap, 1)
            kv.values = -kv.keys
            kv._mtplx_bank_start, kv._mtplx_bank_end = list(starts), list(ends)
            kv._mtplx_offset_list = [e - s for s, e in zip(starts, ends)]
            rows = [kv.keys[i, 0, starts[i]:ends[i], 0].tolist() for i in keep]
            filter_inkling_batch_cache([kv], keep)
            for i, (want, s, e) in enumerate(zip(rows, kv._mtplx_bank_start, kv._mtplx_bank_end, strict=True)):
                assert kv.keys[i, 0, s:e, 0].tolist() == want == (-kv.values[i, 0, s:e, 0]).tolist()
            assert kv._idx == max(kv._mtplx_bank_end) and kv.left_padding.tolist() == kv._mtplx_bank_start
            return kv.keys.shape[2], kv._mtplx_bank_start

        assert left([0, 1]) == (12288, [0, 7000])
        assert left([1, 2]) == (8192, [2904, 5004])  # the longest left: one whole step of padding with it
        assert left([2]) == (4096, [908])
        assert left([0, 1], starts=(0, 0, 0), ends=(900, 5000, 12000)) == (8192, [0, 0])  # it joined later: rows after the others'
        assert left([0], starts=(100, 0, 0), ends=(900, 2000, 2000), cap=2560) == (2560, [100])  # a Mac short of memory
