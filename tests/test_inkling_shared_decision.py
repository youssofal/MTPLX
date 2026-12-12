"""Shared unfiltered decisions must consume exactly the original per-stream draws."""

import mlx.core as mx
import numpy as np
import pytest

from mtplx.models.inkling import batch_generation as batch
from mtplx.models.inkling.dflash2.batch_decision import verify_unfiltered_batch
from mtplx.models.inkling.dflash2.bridge import GPU_VERIFY_ENV
from mtplx.models.inkling.dflash2.model import DRAFT_REPLAY_ENV
from mtplx.models.inkling.dflash2.tree import CandidateLattice, build_draft_tree, splice_copy_chain, verify_tree
from mtplx.sampling import SamplerConfig
from tests.test_inkling_dflash2_batch_replay import _tiny


@pytest.fixture(autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def _case(width, seed):
    rng = np.random.default_rng(seed)
    trees = []
    for i in range(width):
        candidates = np.stack([rng.choice(32, 8, replace=False) for _ in range(5)])
        lat = CandidateLattice(candidates, rng.normal(size=(5, 8)), rng.normal(size=8),
                               rng.normal(size=(4, 8, 8)), anchor_id=i)
        tree = build_draft_tree(lat, max_width=1 if i == 2 else 4, max_children=3, temperature=1., rng=rng)
        if i % 2 == 0:
            tree = splice_copy_chain(tree, [40, 41, 42], max_width=7)
        trees.append(tree)
    logits = rng.normal(size=(width, 7, 67)).astype(np.float32)
    for i, tree in enumerate(trees):
        if seed % 4 == 0:
            for row in range(1, tree.width):
                logits[i, tree.parents[row], tree.tokens[row]] = 9.
    return trees, mx.array(logits)


@pytest.mark.parametrize("width", [2, 3, 4, 8])
def test_exact_walk_mixed_copy_rejections_stop_and_rng_continuation(width):
    for seed in range(12):
        trees, logits = _case(width, seed)
        stops = [{41} if i % 2 == 0 else set() for i in range(width)]
        budgets = [1 + (i + seed) % 7 for i in range(width)]
        before = [np.random.default_rng(seed + i) for i in range(width)]
        after = [np.random.default_rng(seed + i) for i in range(width)]
        expected = [
            verify_tree(tree, logits[i, :tree.width], temperature=1., top_p=1., top_k=0,
                        rng=before[i], stop_token_ids=stops[i], remaining=budgets[i])
            for i, tree in enumerate(trees)
        ]
        got = verify_unfiltered_batch(trees, logits, rngs=after, stop_token_ids=stops, remainings=budgets)
        assert got == expected
        assert [g.bit_generator.state for g in before] == [g.bit_generator.state for g in after]


def test_nonfinite_panel_refuses_before_any_draw():
    trees, logits = _case(3, 4)
    logits[1, 0, 3] = -mx.inf
    rngs = [np.random.default_rng(i) for i in range(3)]
    before = [g.bit_generator.state for g in rngs]
    assert verify_unfiltered_batch(trees, logits, rngs=rngs, stop_token_ids=[set()]*3, remainings=[9]*3) is None
    assert [g.bit_generator.state for g in rngs] == before


def test_live_native_sampler_with_staggered_drain(monkeypatch):
    rt = _tiny()
    reqs = [
        batch.InklingBatchRequest(
            str(i), tuple(range(i + 1, 9 + i)), 4 + 2 * i, SamplerConfig(temperature=1., top_p=1., top_k=0),
            seed=53 + i, stop_token_ids=frozenset(),
        )
        for i in range(3)
    ]
    monkeypatch.setenv("MTPLX_INKLING_RECEIPT_TOKEN_HASH", "1")
    monkeypatch.setenv(GPU_VERIFY_ENV, "off")
    ref = batch.generate_batch(rt, reqs)
    monkeypatch.setenv(GPU_VERIFY_ENV, "force")
    actual = batch.generate_batch(rt, reqs)
    for result, prior in zip(actual, ref, strict=True):
        assert result.tokens == prior.tokens
        assert result.stats.inkling_output_ids_sha256
        assert result.stats.inkling_output_ids_sha256 == prior.stats.inkling_output_ids_sha256
        assert result.stats.inkling_draft_sampling["decisions"]["shared_unfiltered"] > 0


def test_qualified_dispatch_keeps_per_slot_filters_and_independent_opt_outs(monkeypatch):
    rt = _tiny()
    reqs = [
        batch.InklingBatchRequest(
            str(i), (1, 2, 3 + i), n, SamplerConfig(temperature=1., top_p=p, top_k=0),
            seed=53 + i, stop_token_ids=frozenset(),
        )
        for i, (n, p) in enumerate(((4, .95), (9, 1.)))
    ]
    # Keep the real CPU forwards and decline accounting. Substitute only launch qualification.
    ref = batch.generate_batch(rt, reqs)
    monkeypatch.setattr(batch, "qualified_batch_default", lambda *a, **kw: True)
    for switch in (None, DRAFT_REPLAY_ENV, GPU_VERIFY_ENV, "MTPLX_INKLING_BATCH_NATIVE_REPLAY"):
        with monkeypatch.context() as patch:
            if switch:
                patch.setenv(switch, "off")
            filtered, plain = batch.generate_batch(rt, reqs)
        assert [filtered.tokens, plain.tokens] == [r.tokens for r in ref]
        assert set(filtered.stats.inkling_draft_sampling["decisions"]) == {"per_slot"}
        route = "shared_unfiltered" if switch in (None, DRAFT_REPLAY_ENV) else "per_slot"
        assert set(plain.stats.inkling_draft_sampling["decisions"]) == {route}
        declines = filtered.stats.decline_counters
        assert bool(declines.get("dflash2_draft_cpu_or_metal_off")) == (switch in (None, GPU_VERIFY_ENV))
        assert filtered.stats.draft_native_rounds == 0
