"""Request-local KV storage, growth and restore across independent verify widths."""

import pytest

from mtplx.batching.cohort_cache import CohortKV, KVLayout


@pytest.mark.parametrize("mode", ["plain", "q4", "q8"])
def test_each_paged_member_keeps_its_own_position_and_bytes_after_restore(mode):
    import mlx.core as mx
    from tests.test_promoted_paged_capacity_526 import _promoted, _window

    members = [_promoted(mode, rows=7 + i, seed=31 + i) for i in range(4)]
    members = [entry if i % 2 else entry.demote() for i, entry in enumerate(members)]
    cohort = CohortKV(members, geometry=None)
    for i, key_bank in enumerate(cohort.rows):
        layout = KVLayout.of(key_bank)
        shadow = layout.shadow(key_bank.cache, mx.array(-2 * i, mx.int32))
        inputs = _window(4, seed=90 + i)
        reference = _promoted(mode, rows=7 + i, seed=31 + i)
        shadow.update_without_fetch(*inputs)
        reference.update_without_fetch(*inputs)
        # The row accepts i proposals and reuses its rejected suffix on the next round.
        shadow.offset = reference.offset = 8 + 2 * i
        inputs = _window(1, seed=80 + i)
        shadow.update_without_fetch(*inputs)
        reference.update_without_fetch(*inputs)
        restored = CohortKV([shadow.demote()], geometry=None).rows[0]
        assert int(shadow.rope_delta.item()) == -2 * i
        assert type(restored) is type(reference)
        assert restored.capacity == reference.capacity and int(restored.offset) == 9 + 2 * i
        assert all(mx.array_equal(a, b).item() for a, b in zip(restored.cache, reference.cache, strict=True))
        assert int(members[i].offset) == 7+i


@pytest.mark.parametrize("mode", ["plain", "q4"])
def test_paged_members_use_their_own_solo_attention_reduction_ceiling(mode):
    from mtplx.batching.cohort_cache import reserve_member_cache
    from mtplx.graphbank import CompiledVerifyBank, VERIFY_SPEC_KIND_FULL_ATTN
    from types import SimpleNamespace
    from tests.test_promoted_paged_capacity_526 import _promoted

    for offset, expected in ((31, 1024), (701, 2048)):
        member = CohortKV([_promoted(mode, rows=offset, blocks=256)], geometry=None)
        row = member.rows[0]
        solo = SimpleNamespace(_spec=[(0, VERIFY_SPEC_KIND_FULL_ATTN, len(row.cache))])
        assert CompiledVerifyBank._resolve_bucket(solo, [row], 4) == expected
        reserve_member_cache([member], 4, verify=True)
        layout = KVLayout.of(row)
        assert layout.static_max_offset == expected
        assert layout.shadow(row.cache, None)._static_attention_max_offset() == expected


def test_growing_dense_members_keep_the_solo_verify_bank_capacity():
    """A member's bank has the rows a chat alone has: whole steps from its first round on. With the prompt's own rows, any
    multiple of 256, a group met a new size with nearly every chat, and learned its steps for it inside their answers."""

    import mlx.core as mx
    from mlx_lm.models.cache import KVCache
    from mtplx.batching.cohort_cache import reserve_member_cache
    from mtplx.graphbank import DENSE_CAPACITY_STEP, promote_kv_cache_offsets, stepped_size

    for offset in (12, 249, 4089, 4095, 4123, 8192):
        src = KVCache()
        src.update_and_fetch(*(mx.full((1, 2, offset, 8), value, mx.float16) for value in (2, 3)))
        alone = [KVCache()]
        alone[0].state = src.state
        promote_kv_cache_offsets(
            alone, reserve_tokens=4, initial_reserve_tokens=4, dense_capacity_step=DENSE_CAPACITY_STEP, whole_steps=True)
        solo, cohort = alone[0], CohortKV([src], geometry=None)
        reserve_member_cache([cohort], 4, initial_dense_grant=512, dense_capacity_step=DENSE_CAPACITY_STEP)
        row = cohort.rows[0]
        assert row.keys.shape == solo.keys.shape and int(row.offset) == int(solo.offset) == offset
        assert row.keys.shape[2] == stepped_size(offset + 4, False)[0]
        assert mx.array_equal(row.keys[..., :offset, :], solo.keys[..., :offset, :]).item()
        assert mx.array_equal(row.values[..., :offset, :], solo.values[..., :offset, :]).item()
        edge = row.keys.shape[2] - 2
        cohort.bounds[0] = edge
        row.offset = solo.offset = edge
        reserve_member_cache([cohort], 4)
        solo.ensure_capacity(edge + 4)
        assert row.keys.shape == solo.keys.shape and row.keys.shape[2] % DENSE_CAPACITY_STEP == 0


def test_a_members_draft_history_meets_the_few_sizes_a_chat_alone_meets():
    """Each size of the history is a draft step of its own. With the prompt's own rows a group met a new one every 256 words
    of each chat, and learned it inside everybody's answers."""

    import mlx.core as mx
    from mlx_lm.models.cache import KVCache
    from mtplx.batching.cohort_cache import reserve_member_cache
    from mtplx.graphbank import DENSE_CAPACITY_STEP
    from mtplx.kernels.draft_step import _draft_extent

    src = KVCache()
    src.update_and_fetch(*(mx.zeros((1, 1, 300, 4), mx.float16) for _ in range(2)))
    member = CohortKV([src], geometry=None)
    sizes = set()
    for written in range(300, 3 * DENSE_CAPACITY_STEP - 3, 3):
        member.bounds[0] = written
        reserve_member_cache([member], 3, dense_capacity_step=DENSE_CAPACITY_STEP)
        rows = member.rows[0].keys.shape[2]
        sizes.update((rows, _draft_extent(written + word, rows)) for word in (1, 2, 3))
    assert {rows for rows, _ in sizes} == {DENSE_CAPACITY_STEP * n for n in (1, 2, 3)}
    assert len(sizes) <= 6, sizes


def test_mixed_growth_prices_every_replacement_before_either_bank_changes(monkeypatch):
    import mlx.core as mx
    from mtplx import cache_state
    from mtplx.batching.cohort_cache import reserve_member_cache
    from mtplx.graphbank import TensorOffsetKVCache
    from tests.test_promoted_paged_capacity_526 import _promoted

    monkeypatch.setenv("MTPLX_DYNAMIC_PAGED_KV", "1")
    planes = [mx.zeros((1, 2, 32, 8), dtype=mx.float16) for _ in range(2)]
    dense = CohortKV([TensorOffsetKVCache(*planes, 31, step=16)], geometry=None)
    paged = CohortKV([_promoted("q4", rows=31)], geometry=None)
    row = paged.rows[0]
    paged_bytes, paged_tail = row._growth_bytes(row._growth_blocks(35))
    dense_per_row = sum(x.nbytes for x in planes) // 32
    expected = 48 * dense_per_row + paged_bytes + max(16 * dense_per_row, paged_tail)

    def refuse(cost, *, detail, layout, error_type):
        assert cost == expected and detail == "2 member layers" and layout == "mixed"
        raise error_type("combined request exceeds the floor")

    monkeypatch.setattr(cache_state, "admit_kv_growth", refuse)
    with pytest.raises(MemoryError, match="combined request"):
        reserve_member_cache([dense, paged], 4)
    assert dense.rows[0].keys.shape[2] == row.capacity == 32
    assert dense.bounds == paged.bounds == [31]
