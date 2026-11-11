"""The n-gram layer's commit builds only the statements that write its cache.

A round that rejects a draft commits the rows it keeps.  The layer that
carries the n-gram rows replays a layer forward over them for what that
leaves in its cache; the layer's output is not read.  ``DecoderLayer.replay_state``
is that forward up to the recurrent block: the second hyper-connection read,
the expert block and the residual write are no longer built at every commit.

What is tested: every slot of every layer's cache after a commit holds the
bits the whole-layer replay leaves, at 1, 2 and 3 kept rows, on the eager
and the compiled recurrent lane; the commit calls no expert block; the next
forward gives the same logits.  CPU only, like the capture-commit suite.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from mtplx.cache_state import snapshot_untrimmable_cache_lazy
from mtplx.models import qwen4_exp
from mtplx.models.qwen4_exp import DecoderLayer, TextArgs, TextModel, verify_capture_scope

PREFILL = 12
WINDOW = 4


def _tiny_args() -> TextArgs:
    return TextArgs(
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=128,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        hc_count=2,
        hc_lowrank=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=2,
        ple_layer_ids=[2],
        ngram_vocab_size_base=512,
        heads_per_ngram=2,
        ple_embed_dim=64,
    )


@pytest.fixture()
def tm():
    import mlx_lm.models.cache as cache_module

    previous_device = mx.default_device()
    previous_arrays_cache = qwen4_exp.ArraysCache
    qwen4_exp.ArraysCache = cache_module.ArraysCache
    mx.set_default_device(mx.cpu)
    mx.random.seed(0)
    model = TextModel(_tiny_args())
    mx.eval(model.parameters())
    yield model
    qwen4_exp.ArraysCache = previous_arrays_cache
    mx.set_default_device(previous_device)


def _ids(tokens: int, seed: int) -> mx.array:
    mx.random.seed(seed)
    return mx.random.randint(0, 128, (1, tokens))


def _committed(tm, keep: int, seed: int):
    """(cache after the commit, logits of the next forward)."""

    cache = tm.make_cache()
    tm.model(_ids(PREFILL, seed), cache)
    snap = snapshot_untrimmable_cache_lazy(cache)
    with verify_capture_scope():
        tm.model(_ids(WINDOW, seed + 1), cache)
    assert tm.model.commit_verified_window(cache, snap.states, keep_tokens=keep, verified_tokens=WINDOW)
    leaves = []
    for entry in cache:
        slots = list(getattr(entry, "cache", None) or getattr(entry, "state", None) or [])
        mx.eval(*[leaf for leaf in slots if isinstance(leaf, mx.array)])
        leaves.append(slots)
    out = tm.model(_ids(3, seed + 2), cache)
    mx.eval(out)
    return leaves, out


def _whole_layer(self, hidden, *, input_ids, ssm_mask, cache) -> None:
    """The replay as it was: the whole layer forward, its output dropped."""

    DecoderLayer.__call__(self, hidden, input_ids=input_ids, ssm_mask=ssm_mask, cache=cache)


def _same_bits(left, right) -> bool:
    if left is None or right is None:
        return left is None and right is None
    if not isinstance(left, mx.array):
        return left == right
    if left.dtype != right.dtype or tuple(left.shape) != tuple(right.shape):
        return False
    return bool(mx.array_equal(left, right, equal_nan=True).item())


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled_recurrent_lane"])
@pytest.mark.parametrize("keep", [1, 2, 3])
def test_every_cache_slot_holds_the_whole_layer_replays_bits(tm, monkeypatch, keep, compiled):
    tm.model._gdn_compiled_env = compiled
    ple_layers = [i for i, layer in enumerate(tm.model.layers) if getattr(layer, "ple", None) is not None]
    assert len(ple_layers) == 1 and tm.model.layers[ple_layers[0]].is_linear

    got_leaves, got_out = _committed(tm, keep, seed=20 + keep)
    monkeypatch.setattr(DecoderLayer, "replay_state", _whole_layer)
    want_leaves, want_out = _committed(tm, keep, seed=20 + keep)

    assert len(got_leaves) == len(want_leaves) == len(tm.model.layers)
    compared = 0
    for index, (got, want) in enumerate(zip(got_leaves, want_leaves)):
        assert len(got) == len(want), f"layer {index}"
        for slot, (left, right) in enumerate(zip(got, want)):
            assert _same_bits(left, right), f"layer {index} slot {slot}"
            compared += isinstance(left, mx.array)
    assert compared >= 2 * len(ple_layers)
    assert _same_bits(got_out, want_out)


def test_the_commit_builds_no_expert_block(tm, monkeypatch):
    ple_index = next(i for i, layer in enumerate(tm.model.layers) if getattr(layer, "ple", None) is not None)
    block = tm.model.layers[ple_index].mlp
    calls = {"expert": 0, "state": 0}
    real_block = type(block).__call__
    real_state = DecoderLayer.replay_state

    def counted_block(self, *args, **kwargs):
        calls["expert"] += self is block
        return real_block(self, *args, **kwargs)

    def counted_state(self, *args, **kwargs):
        calls["state"] += 1
        return real_state(self, *args, **kwargs)

    cache = tm.make_cache()
    tm.model(_ids(PREFILL, 31), cache)
    snap = snapshot_untrimmable_cache_lazy(cache)
    with verify_capture_scope():
        tm.model(_ids(WINDOW, 32), cache)
    monkeypatch.setattr(type(block), "__call__", counted_block)
    monkeypatch.setattr(DecoderLayer, "replay_state", counted_state)
    assert tm.model.commit_verified_window(cache, snap.states, keep_tokens=2, verified_tokens=WINDOW)
    assert calls == {"expert": 0, "state": 1}


def test_a_full_accept_replays_nothing(tm, monkeypatch):
    calls = []
    monkeypatch.setattr(DecoderLayer, "replay_state", lambda self, *a, **k: calls.append(self))
    cache = tm.make_cache()
    tm.model(_ids(PREFILL, 41), cache)
    snap = snapshot_untrimmable_cache_lazy(cache)
    with verify_capture_scope():
        tm.model(_ids(WINDOW, 42), cache)
    assert tm.model.commit_verified_window(cache, snap.states, keep_tokens=WINDOW, verified_tokens=WINDOW)
    assert calls == []
