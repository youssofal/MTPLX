import mlx.core as mx
import pytest

from mtplx.models.inkling.dflash2 import bridge
from tests.test_inkling_dflash2_batch_replay import _tiny
from tests.test_inkling_w8_batch_dflash2_cpu import _make_tree


@pytest.mark.parametrize("limit", [0, 1, 2])
def test_cut_keeps_anchor_and_complete_sibling_decisions(monkeypatch, limit):
    with mx.stream(mx.cpu):
        rt = _tiny()
        owner = rt.dflash2
        ctx = owner.make_context()
        tree = _make_tree([0, 1, 2, 3, 4], [-1, 0, 0, 2, 2])
        monkeypatch.setattr(bridge, "build_draft_tree", lambda *a, **kw: tree)
        monkeypatch.setattr(owner.budget, "choose_width", lambda *a, **kw: tree.width)
        commits, attempts = [], []
        monkeypatch.setattr(owner.calib, "observe", lambda q, d, ok, **kw: attempts.append((d, ok)))

        def target(t):
            scores = mx.zeros((t.width, 8))
            scores[0, 2] = scores[2, 4] = 1.
            taps = [mx.zeros((1, t.width, 64)) for _ in owner.capture_ids]
            return scores, taps, commits.append

        out = owner.step(
            target_verify_fn=target, embed_fn=rt.model.embed_tokens, target_unembed=rt.model.unembed,
            anchor_id=0, ctx=ctx, context_len=0, stop_token_ids={4}, remaining=8,
            commit_limit=lambda tokens: limit, use_metal=False,
        )
        path = [0, 2][:max(limit, 1)]
        assert commits == [path] and ctx.logical_len == len(path)
        assert out.emitted_tokens == [2, 4][:limit]
        assert out.stopped == (limit != 1)
        assert attempts == [(1, False), (1, True), (2, False), (2, True)][:2*limit]
