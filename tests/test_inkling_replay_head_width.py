import mlx.core as mx
import numpy as np

from mtplx.models.inkling.dflash2.batch_replay import replay_draft_batch
from tests.test_inkling_dflash2_batch_replay import _tiny


def test_replay_projects_only_reachable_positions_and_preserves_lattice(monkeypatch):
    with mx.stream(mx.cpu):
        rt = _tiny()
        bridge, model = rt.dflash2, rt.model
        contexts = [bridge.make_context() for _ in range(3)]
        for i, ctx in enumerate(contexts):
            taps = [mx.random.normal((1, 4 + i, 64), key=mx.random.key(11*i + j))
                    for j in bridge.capture_ids]
            bridge.observe_committed(taps, ctx, record_undo=False)
        drafter = bridge.drafter
        calls = []
        original = drafter.draft_logits

        def observe(hidden, head):
            calls.append(hidden.shape[1])
            return original(hidden, head)

        monkeypatch.setattr(drafter, "draft_logits", observe)
        args = drafter, model.embed_tokens, model.unembed, [4, 5, 6], contexts
        full = replay_draft_batch(*args, edge_weight=1., use_metal=False)
        for n in (3, 1, 5, 3):
            trimmed = replay_draft_batch(*args, max_positions=n, edge_weight=1., use_metal=False)
            for actual, reference in zip(trimmed, full, strict=True):
                np.testing.assert_array_equal(actual.candidates, reference.candidates[:n])
                np.testing.assert_array_equal(actual.unary, reference.unary[:n])
                np.testing.assert_array_equal(actual.scores0, reference.scores0)
                np.testing.assert_array_equal(actual.scores_edges, reference.scores_edges[:n-1])
        # The one-position case still needs the minimum nine-row matrix.
        assert calls == [7, 3, 3, 5, 3]
        for batch in (6, 7, 8):
            result = replay_draft_batch(
                drafter, model.embed_tokens, model.unembed, list(range(batch)),
                [contexts[i % 3] for i in range(batch)], max_positions=3, edge_weight=1., use_metal=False,
            )
            assert all(x.num_positions == 3 for x in result)
        assert calls[-3:] == [3, 7, 7]
