"""CPU unit tests for CacheState paired boundary snapshot layer validation.

Ensures ``restore_cache``, ``rollback_after_verify``, and
``restore_untrimmable_cache_masked`` reject empty, truncated, unpaired, or
missing-recurrent-layer snapshots BEFORE mutating any layer — preventing a
partial restore that moves KV layers back to token 40 while leaving recurrent
layers stranded at token 50.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from mtplx.cache_state import (
    CacheSnapshot,
    OwnedRecurrentStateCache,
    TailOwnedKVCache,
    restore_cache,
    restore_untrimmable_cache_masked,
    rollback_after_verify,
    snapshot_cache,
    snapshot_untrimmable_cache,
    validate_cache_snapshot_for_restore,
)


@pytest.fixture(autouse=True)
def _force_cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _live_two_layer_hybrid_cache(tokens: int, *, fill: float) -> list:
    kv = TailOwnedKVCache()
    k = mx.full((1, 2, tokens, 4), fill, dtype=mx.float32)
    v = mx.full((1, 2, tokens, 4), fill + 1.0, dtype=mx.float32)
    kv.update_and_fetch(k, v)
    rec = OwnedRecurrentStateCache(
        size=2,
        initial=[
            mx.full((1, 3, 4), fill, dtype=mx.float32),
            mx.full((1, 2, 4, 4), fill + 2.0, dtype=mx.float32),
        ],
    )
    mx.eval(kv.keys, kv.values, rec.state[0], rec.state[1])
    return [kv, rec]


def test_empty_paired_boundary_snapshot_rejected_before_mutating_two_layer_cache():
    """Reproduces the exact bug: empty paired boundary snapshot CacheSnapshot((), ())
    at token 40 vs a 2-layer live cache at token 50 must raise ValueError BEFORE
    mutating any layer instead of silently restoring 0 recurrent layers."""
    cache = _live_two_layer_hybrid_cache(50, fill=50.0)
    kv, rec = cache
    empty_paired = CacheSnapshot(states=(), meta_states=())

    with pytest.raises(ValueError, match="layer count mismatch"):
        restore_cache(cache, empty_paired)

    # Neither KV nor recurrent layer was touched.
    assert kv.offset == 50
    assert float(rec.state[0][0, 0, 0].item()) == 50.0
    assert float(rec.state[1][0, 0, 0, 0].item()) == 52.0

    # rollback_after_verify must ALSO reject BEFORE trimming KV from 50 to 40!
    with pytest.raises(ValueError, match="layer count mismatch"):
        rollback_after_verify(cache, empty_paired, verified_tokens=10)

    assert kv.offset == 50
    assert float(rec.state[0][0, 0, 0].item()) == 50.0

    # Masked restore must reject too.
    with pytest.raises(ValueError, match="layer count mismatch"):
        restore_untrimmable_cache_masked(cache, empty_paired, mx.array([True]))


def test_missing_recurrent_layer_snapshot_rejected_before_mutating_kv_layer():
    """An equal-length (2-element) snapshot that carries KV at token 40 (or None)
    but None for the non-trimmable recurrent layer MUST fail BEFORE mutating KV,
    never leaving KV at 40 and recurrent at 50."""
    cache_40 = _live_two_layer_hybrid_cache(40, fill=40.0)
    snap_40 = snapshot_cache(cache_40)

    cache_50 = _live_two_layer_hybrid_cache(50, fill=50.0)
    kv_50, rec_50 = cache_50

    # 1) Equal-length snapshot with KV@40 and missing recurrent (None).
    missing_rec_with_kv40 = CacheSnapshot(
        states=(snap_40.states[0], None),
        meta_states=(snap_40.meta_states[0], None),
    )
    with pytest.raises(ValueError, match="missing state for non-trimmable recurrent"):
        restore_cache(cache_50, missing_rec_with_kv40)

    # Atomic rejection: layer 0 KV MUST still be at 50 with token-50 data!
    assert kv_50.offset == 50
    assert float(kv_50.keys[0, 0, 0, 0].item()) == 50.0
    assert float(rec_50.state[0][0, 0, 0].item()) == 50.0

    # 2) Equal-length all-None boundary snapshot against a cache with recurrent layers.
    all_none = CacheSnapshot(states=(None, None), meta_states=(None, None))
    with pytest.raises(ValueError, match="missing state for non-trimmable recurrent"):
        restore_cache(cache_50, all_none)
    with pytest.raises(ValueError, match="missing state for non-trimmable recurrent"):
        rollback_after_verify(cache_50, all_none, verified_tokens=10)
    assert kv_50.offset == 50
    assert float(rec_50.state[0][0, 0, 0].item()) == 50.0

    # 3) Truncated (1-layer) and unpaired (len(states) != len(meta_states)) snapshots.
    truncated = CacheSnapshot(states=(snap_40.states[0],), meta_states=(snap_40.meta_states[0],))
    with pytest.raises(ValueError, match="layer count mismatch"):
        restore_cache(cache_50, truncated)
    assert kv_50.offset == 50

    unpaired = CacheSnapshot(states=(snap_40.states[0], snap_40.states[1]), meta_states=(snap_40.meta_states[0],))
    with pytest.raises(ValueError, match="states/meta_states length mismatch"):
        restore_cache(cache_50, unpaired)
    assert kv_50.offset == 50


def test_valid_boundary_full_and_trimmable_only_snapshots_restore_cleanly():
    """Valid snapshots (untrimmable boundary, full hybrid, trimmable-only, and
    empty-cache/empty-snapshot) continue to pass validation and restore cleanly."""
    cache_40 = _live_two_layer_hybrid_cache(40, fill=40.0)
    boundary_40 = snapshot_untrimmable_cache(cache_40)

    cache_50 = _live_two_layer_hybrid_cache(50, fill=50.0)
    rollback_after_verify(cache_50, boundary_40, verified_tokens=10)
    assert cache_50[0].offset == 40
    assert float(cache_50[1].state[0][0, 0, 0].item()) == 40.0
    assert float(cache_50[1].state[1][0, 0, 0, 0].item()) == 42.0

    # Trimmable-only cache with (None,) untrimmable snapshot is valid.
    kv_only = [TailOwnedKVCache()]
    kv_only[0].update_and_fetch(mx.zeros((1, 2, 10, 4)), mx.zeros((1, 2, 10, 4)))
    validate_cache_snapshot_for_restore(kv_only, snapshot_untrimmable_cache(kv_only))

    # 0-layer cache + 0-layer empty snapshot is valid.
    restore_cache([], CacheSnapshot(states=(), meta_states=()))


def test_kv_only_layer_count_mismatch_rejected_before_mutating_any_layer():
    """A 1-layer snapshot into a 2-layer KV-only cache must raise ValueError
    BEFORE mutating layer 0, never leaving offsets [40, 50]."""
    kv0_40 = TailOwnedKVCache()
    kv0_40.update_and_fetch(
        mx.full((1, 2, 40, 4), 40.0, dtype=mx.float32),
        mx.full((1, 2, 40, 4), 41.0, dtype=mx.float32),
    )
    snap_1layer = snapshot_cache([kv0_40])

    kv0_50 = TailOwnedKVCache()
    kv0_50.update_and_fetch(
        mx.full((1, 2, 50, 4), 50.0, dtype=mx.float32),
        mx.full((1, 2, 50, 4), 51.0, dtype=mx.float32),
    )
    kv1_50 = TailOwnedKVCache()
    kv1_50.update_and_fetch(
        mx.full((1, 2, 50, 4), 50.0, dtype=mx.float32),
        mx.full((1, 2, 50, 4), 51.0, dtype=mx.float32),
    )
    kv_only_2layer = [kv0_50, kv1_50]

    with pytest.raises(ValueError, match="layer count mismatch"):
        restore_cache(kv_only_2layer, snap_1layer)

    # Atomic rejection: neither layer mutated (must stay [50, 50], NOT [40, 50]).
    assert [c.offset for c in kv_only_2layer] == [50, 50]
    assert float(kv0_50.keys[0, 0, 0, 0].item()) == 50.0

    # Empty paired snapshot against non-empty KV-only cache is also rejected.
    with pytest.raises(ValueError, match="layer count mismatch"):
        restore_cache(kv_only_2layer, CacheSnapshot(states=(), meta_states=()))
    assert [c.offset for c in kv_only_2layer] == [50, 50]


def test_hybrid_ssd_trunk_with_none_recurrent_and_paired_boundary_restores_cleanly():
    """Prefix-decoded hybrid SSD trunk snapshots deliberately put None in the
    recurrent slot and supply the recurrent state in a paired boundary snapshot.
    Validating both together succeeds on valid pairs and rejects invalid pairs
    atomically before mutating KV."""
    cache_40 = _live_two_layer_hybrid_cache(40, fill=40.0)
    full_40 = snapshot_cache(cache_40)
    boundary_40 = snapshot_untrimmable_cache(cache_40)

    # Trunk snapshot as produced by mtplx/cache_bank/codec.py:865 (None recurrent slot).
    ssd_trunk_40 = CacheSnapshot(
        states=(full_40.states[0], None),
        meta_states=(None, None),
    )

    # 1) Valid trunk + paired boundary restores BOTH KV and recurrent to 40.
    live = _live_two_layer_hybrid_cache(50, fill=50.0)
    restore_cache(live, ssd_trunk_40, paired_boundary_snapshot=boundary_40)
    restore_cache(live, boundary_40)
    assert live[0].offset == 40
    assert float(live[0].keys[0, 0, 0, 0].item()) == 40.0
    assert float(live[1].state[0][0, 0, 0].item()) == 40.0
    assert float(live[1].state[1][0, 0, 0, 0].item()) == 42.0

    # 2) Trunk + invalid boundary (missing recurrent) fails BEFORE mutating KV!
    live2 = _live_two_layer_hybrid_cache(50, fill=50.0)
    bad_boundary = CacheSnapshot(states=(None, None), meta_states=(None, None))
    with pytest.raises(ValueError, match="paired boundary snapshot is missing state"):
        restore_cache(live2, ssd_trunk_40, paired_boundary_snapshot=bad_boundary)
    assert live2[0].offset == 50
    assert float(live2[0].keys[0, 0, 0, 0].item()) == 50.0
    assert float(live2[1].state[0][0, 0, 0].item()) == 50.0
