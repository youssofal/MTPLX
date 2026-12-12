"""Exercise the production draft dispatch and all dynamic operands without Metal."""

import mlx.core as mx
import numpy as np
import pytest

from mtplx.models.inkling import batch_generation as batch
from mtplx.models.inkling.dflash2 import DFlash2Bridge
from mtplx.models.inkling.dflash2.model import DRAFT_REPLAY_ENV
from tests.test_inkling_w8_batch_dflash2_cpu import (
    _TinyInklingRuntime, _make_tiny_dflash2_drafter, _make_tiny_inkling_model,
)
from mtplx.sampling import SamplerConfig


@pytest.fixture(autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def _tiny():
    model, cfg = _make_tiny_inkling_model()
    drafter = _make_tiny_dflash2_drafter(cfg["text_config"], block_size=8, sliding_window=10)
    return _TinyInklingRuntime(model, DFlash2Bridge(drafter, max_tree_width=8, nax=False))


def test_live_batch_draft_preserves_lattices_on_wrap_join_and_reorder(monkeypatch):
    rt = _tiny()
    model, bridge = rt.model, rt.dflash2
    ctxs = []
    for length in (0, 4, 10, 17, 9, 6, 13, 19):
        ctx = bridge.make_context()
        for size in (min(length, 10), max(0, length - 10)):
            if size:
                features = [mx.random.normal((1, size, 64), key=mx.random.key(length + i))
                            for i in bridge.capture_ids]
                bridge.observe_committed(features, ctx, record_undo=False)
        ctxs.append(ctx)
    for width in (2, 3, 4, 8, 4, 2):
        ctxs.reverse()
        active = ctxs[:width]
        before = [(c.stored, c.logical_len, c.write_idx) for c in active]
        anchors = [c.logical_len + i + 1 for i, c in enumerate(active)]
        args = bridge, model.embed_tokens, model.unembed, anchors, active
        monkeypatch.setenv(DRAFT_REPLAY_ENV, "off")
        oracle = batch._draft_lattices_batch(*args, use_metal=False)
        monkeypatch.setenv(DRAFT_REPLAY_ENV, "force")
        actual = batch._draft_lattices_batch(*args, use_metal=False)
        for got, want in zip(actual, oracle, strict=True):
            for name in ("candidates", "unary", "scores0", "scores_edges"):
                np.testing.assert_array_equal(getattr(got, name), getattr(want, name))
        assert before == [(c.stored, c.logical_len, c.write_idx) for c in active]
    stats = bridge.drafter.draft_replay_stats()
    assert stats["native_rounds"] == 0
    assert stats["eager_rounds"] == stats["mlx_rounds"] == 6


@pytest.mark.parametrize("temperature", [0., 1.])
def test_live_shared_draft_keeps_ids_and_honest_cpu_counters(monkeypatch, temperature):
    rt = _tiny()
    reqs = [
        batch.InklingBatchRequest(
            str(i), tuple(range(i + 1, 4 + 2*i)), 5+i, SamplerConfig(temperature=temperature, top_p=.95, top_k=20),
            seed=91+i, stop_token_ids=frozenset(),
        )
        for i in range(3)
    ]
    monkeypatch.setenv(DRAFT_REPLAY_ENV, "off")
    ref = batch.generate_batch(rt, reqs)
    monkeypatch.setenv(DRAFT_REPLAY_ENV, "force")
    got = batch.generate_batch(rt, reqs)
    for out, want in zip(got, ref, strict=True):
        assert out.tokens == want.tokens
        stages = out.stats.inkling_draft_sampling
        assert stages["widths"][3] > 0
        assert stages["native_draft_widths"] == {}
        assert out.stats.draft_native_rounds == 0
        assert out.stats.decline_counters["dflash2_draft_cpu_or_metal_off"] > 0
