from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from mtplx.compile_state import compiled_step_body
from mtplx.graphbank import TensorOffsetKVCache
from mtplx.kernels import launch_cuts, verify_head
from mtplx.kernels.first_use import ProofCache


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_verify_head_preserves_independent_offsets_rollback_and_image_origin(monkeypatch, dtype):
    monkeypatch.setenv(launch_cuts.ENV, "a,+verify_head_offsets")
    if not mx.metal.is_available():
        pytest.skip("Metal vocabulary projection")
    head = nn.QuantizedLinear.from_linear(nn.Linear(256, 512, bias=False), group_size=64, bits=4)
    head.set_dtype(dtype)
    text = SimpleNamespace(lm_head=head, args=SimpleNamespace(tie_word_embeddings=False))
    monkeypatch.setattr(verify_head, "gpu_minima", lambda *args, **kw: (200, 100))
    verify_head.install(text, [object(), object()], ProofCache(None, None))
    rows = 4
    x = mx.random.normal((1, rows, 256), key=mx.random.key(18)).astype(dtype)
    history = mx.random.normal((1, 1, 64, 128), key=mx.random.key(91)).astype(dtype)
    delta = mx.array(-13, mx.int32)

    def call(grouped, normalized, bank, first, second):
        with compiled_step_body():
            entries = [TensorOffsetKVCache(bank, bank, pos, rope_delta=delta) for pos in (first, second)]
            origins = verify_head.origins(text, entries, rows) if grouped else None
            for entry in entries:
                entry.update_and_fetch(bank[:, :, :rows], -bank[:, :, :rows])
            projected = verify_head.output(origins, normalized) if grouped else head(normalized)
            assert projected is not None
            return (projected, *(leaf for e in entries for leaf in (*e.cache, *e.rollback_state)))

    stock = mx.compile(lambda *args: call(False, *args))
    folded = mx.compile(lambda *args: call(True, *args))
    for pos in ((3, 51), (23, 16)):
        args = [x, history, *(mx.array(i, mx.int32) for i in pos)]
        after = folded(*args)
        assert all(launch_cuts.bits_equal(a, b) for a, b in zip(stock(*args), after, strict=True))
        for i, before in enumerate(pos):
            k, v, offset, old, saved_k, saved_v = after[1 + 6*i:7 + 6*i]
            cache = TensorOffsetKVCache(k, v, offset, rope_delta=delta)
            cache.rollback_state[:] = [old, saved_k, saved_v]
            assert cache.trim(rows) == rows
            assert cache.offset.item() == before and cache.rope_offset.item() == before - 13
            assert launch_cuts.bits_equal(cache.keys, history)
            assert launch_cuts.bits_equal(cache.values, history)
    with compiled_step_body():
        untouched = [TensorOffsetKVCache(history, history, 3), TensorOffsetKVCache(history, history, 21)]
        origins = verify_head.origins(text, untouched, rows)
        assert verify_head.output(origins, x) is None
        assert [int(e.offset.item()) for e in untouched] == [3, 21]
