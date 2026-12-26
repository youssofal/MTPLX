import mlx.core as mx
import numpy as np

from mtplx.models.inkling.dflash2 import batch_replay
from mtplx.models.inkling.precision import AffineWeight
from tests.test_inkling_dflash2_batch_replay import _tiny


def test_replay_scores_only_reachable_positions_and_preserves_lattice():
    with mx.stream(mx.cpu):
        rt = _tiny()
        bridge, model = rt.dflash2, rt.model
        contexts = [bridge.make_context() for _ in range(3)]
        for i, ctx in enumerate(contexts):
            taps = [mx.random.normal((1, 4 + i, 64), key=mx.random.key(11*i + j))
                    for j in bridge.capture_ids]
            bridge.observe_committed(taps, ctx, record_undo=False)
        args = bridge.drafter, model.embed_tokens, model.unembed
        for batch in (3, 6, 7, 8):
            chats = list(range(4, 4 + batch)), [contexts[i % 3] for i in range(batch)]
            full = batch_replay.replay_draft_batch(*args, *chats, edge_weight=1., use_metal=False)
            for n in (3, 1, 5, 3):
                trimmed = batch_replay.replay_draft_batch(*args, *chats, max_positions=n, edge_weight=1., use_metal=False)
                for actual, reference in zip(trimmed, full, strict=True):
                    np.testing.assert_array_equal(actual.candidates, reference.candidates[:n])
                    np.testing.assert_array_equal(actual.unary, reference.unary[:n])
                    np.testing.assert_array_equal(actual.scores0, reference.scores0)
                    np.testing.assert_array_equal(actual.scores_edges, reference.scores_edges[:n-1])


def test_the_head_is_shortened_only_where_our_kernel_serves_the_whole_block(monkeypatch):
    """On M1 to M4 the library serves it, and for 15 rows it picks another kernel than for 21: other last bits."""
    row = mx.zeros((64, 1), dtype=mx.bfloat16)
    head = AffineWeight(mx.zeros((64, 8), dtype=mx.uint32), row, row, 4, 64)
    asked = lambda batch, needed, weight=head: batch_replay._head_positions(
        mx.zeros((batch, 7, 64), dtype=mx.bfloat16), weight, needed)
    monkeypatch.setattr(batch_replay.own_head, "available", lambda: True)
    # Never fewer than nine rows in all, and past 48 (seven chats) the library serves the whole block here too.
    assert [asked(2, 7), asked(3, 5), asked(3, 1), asked(5, 3), asked(6, 3), asked(7, 3)] == [7, 5, 3, 3, 3, 7]
    assert asked(3, 5, mx.zeros((64, 64), dtype=mx.bfloat16)) == 7  # a dense head: the library's product
    monkeypatch.setattr(batch_replay.own_head, "available", lambda: False)
    assert {asked(batch, 3) for batch in range(2, 9)} == {7}
