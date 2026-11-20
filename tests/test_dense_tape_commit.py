import mlx.core as mx
import pytest

from mtplx.gdn_capture import _linear_gated_delta_from_conv_tape_replay
from mtplx.kernels import dense_tape_commit, launch_cuts
from mtplx.kernels.expert_block.products import same


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_kept_state_and_strided_convolution_tail_match_parent(dtype, monkeypatch):
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    meta = dict(conv_dim=512, key_dim=128, head_k_dim=128, head_v_dim=128, num_k_heads=1, num_v_heads=2)

    def normal(shape, seed, element_type):
        return mx.random.normal(shape, key=mx.random.key(seed)).astype(element_type)

    capture = dict(
        tape=normal((1, 4, 2, 128), 1, mx.float32),
        conv_out=normal((1, 4, 1024), 2, dtype)[:, :, ::2],
        g=mx.sigmoid(normal((1, 4, 2), 3, mx.float32)),
        state_in=normal((1, 2, 128, 128), 4, mx.float32),
        gdn_meta=meta,
    )
    windows = normal((1, 4, 3, 1024), 5, dtype)[:, :, :, 1::2]
    for keep in (1, 2, 3):
        window = windows[:, keep - 1]
        stock = _linear_gated_delta_from_conv_tape_replay(
            capture["tape"],
            capture["conv_out"],
            capture["g"],
            capture["state_in"],
            meta,
            steps=keep,
        )
        for _ in range(2):
            state, tail = dense_tape_commit.commit(capture, window, keep)
            assert same(state, stock) and same(tail, window)
    monkeypatch.setenv(launch_cuts.ENV, "a,-dense_tape_commit")
    assert dense_tape_commit.commit(capture, windows[:, 0], 1) is None


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_batched_kv_trim_keeps_each_layers_offset_and_excludes_saved_rollback(dtype, monkeypatch):
    from mtplx.graphbank import TensorOffsetKVCache
    from mtplx.kernels import dense_kv_trim

    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    keys = mx.zeros((1, 1, 32, 2), dtype=dtype)
    caches = [
        TensorOffsetKVCache(keys, keys, mx.array([i]) if i % 2 else mx.array(i), rope_delta=5)
        for i in range(19)
    ]
    caches[3].rollback_state = [mx.array(0), keys[:, :, :3, :], keys[:, :, :3, :]]
    kept = dense_kv_trim.trimmed_offsets(caches, {0: {}}, 3)
    assert set(kept) == set(range(1, len(caches))) - {3}
    for i, value in kept.items():
        entry = caches[i]
        assert entry.offset.item() == i
        entry.trim(3)
        assert same(value, entry.offset)
    assert caches[3].rollback_state[0].item() == 0
    monkeypatch.setenv(launch_cuts.ENV, "a,-dense_kv_trim")
    assert dense_kv_trim.trimmed_offsets(caches, {}, 3) == {}
