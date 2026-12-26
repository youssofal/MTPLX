"""A short read in a long chat attends only to what its rows see: every bit of MLX's attention over the whole chat."""

import mlx.core as mx
import pytest

from mtplx import nax_detect
from mtplx.attention_context import attention_phase
from mtplx.kernels import launch_cuts, prompt_seen

m5 = pytest.mark.skipif(not (nax_detect.nax_available() and launch_cuts.on_gpu() and prompt_seen._kernels()), reason="needs the M5's matrix units")


@pytest.fixture(autouse=True)
def _as_found(monkeypatch):
    for name in ("CUTS", "_PROBES", "_REPLAY_MARKERS", "_VERDICT", "_DECLINED", "_AT_INSTALL", "_ENGAGED"):
        monkeypatch.setattr(launch_cuts, name, type(getattr(launch_cuts, name))(getattr(launch_cuts, name)))
    monkeypatch.setattr(prompt_seen, "_PROVEN", {})
    launch_cuts.CUTS.pop(prompt_seen.CUT, None)  # as in a process that has read no prompt yet


def _drawn(heads, rows, keys, dtype, shared=2, room=0):
    """Numbers of very different size: only then do the sums round, and only then does their order show."""
    parts = mx.random.split(mx.random.key(rows + keys), 5)
    size = 2.0 ** mx.random.randint(-3, 3, (256,), key=parts[3]).astype(mx.float32)
    draw = lambda count, length, key: (mx.random.normal((1, count, length, 256), key=key) * size).astype(dtype)  # noqa: E731
    k, v = draw(shared, keys + room, parts[1]), draw(shared, keys + room, parts[2])
    return draw(heads, rows, parts[0]), k[:, :, :keys], v[:, :, :keys]  # with room behind them, as a chat's bank has


def _want(q, k, v, mask, scale=0.0625):
    """MLX's answer. A row's is its own, so a tall piece is asked 256 rows at a time: its table of scores would take gigabytes.
    (The last part takes the rest: up to 8 rows MLX has another kernel.)"""
    outs, parts = [], max(1, q.shape[2] // 256)
    for part in range(parts):
        at, to = 256 * part, q.shape[2] if part == parts - 1 else 256 * (part + 1)
        outs.append(mx.fast.scaled_dot_product_attention(q[:, :, at:to], k, v, scale=scale, mask=mask[:, :, at:to]))
        mx.eval(outs)
    return mx.concatenate(outs, axis=2)


@m5
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("heads", [16, 24], ids=["35B", "flash_next"])
@pytest.mark.parametrize("rows, keys", [(32, 4097), (113, 5003), (300, 8192), (512, 12290), (1025, 16385), (77, 32768), (2047, 34814)])
def test_every_bit_is_mlx_s(rows, keys, heads, dtype):
    q, k, v = _drawn(heads, rows, keys, dtype, room=700)
    mask = prompt_seen.chosen(rows, keys, mx.random.key(keys))
    assert prompt_seen.fits(q, k, v, mask) and int(mask.sum(axis=-1).max().item()) <= 4 * 513
    got, want = prompt_seen.attend(q, k, v, scale=0.0625, mask=mask, most_blocks=513), _want(q, k, v, mask)
    assert got.shape == want.shape and int((got.view(mx.uint16) != want.view(mx.uint16)).sum().item()) == 0


@m5
@pytest.mark.parametrize("rows, keys", [(40, 4500), (64, 9001)])
def test_rows_that_see_little(rows, keys):
    """Only itself, only the start, a few single words that leave a block or a step half seen."""
    q, k, v = _drawn(16, rows, keys, mx.bfloat16)
    at, now = mx.arange(keys)[None], mx.arange(rows)[:, None] + keys - rows
    for name, mask in {"itself": at == now, "the start": at < 7, "single words": (mx.random.uniform(shape=(rows, keys), key=mx.random.key(1)) < 0.01) & (at <= now) | (at == now)}.items():
        mask = mx.broadcast_to(mask, (rows, keys))[None, None]
        assert launch_cuts.bits_equal(prompt_seen.attend(q, k, v, scale=0.0625, mask=mask, most_blocks=513), _want(q, k, v, mask)), name


@m5
def test_only_a_prompt_takes_it_and_only_when_proven(monkeypatch):
    q, k, v = _drawn(16, 64, 5000, mx.bfloat16)
    mask, calls, real = prompt_seen.chosen(64, 5000, mx.random.key(3)), [], prompt_seen.attend
    monkeypatch.setattr(prompt_seen, "attend", lambda *a, **kw: calls.append(1) or real(*a, **kw))
    read = lambda: prompt_seen.prompt(q, k, v, scale=0.0625, mask=mask, most_blocks=513)  # noqa: E731
    assert launch_cuts.bits_equal(read(), _want(q, k, v, mask)) and len(calls) == 3  # two proofs and the piece
    monkeypatch.setenv(launch_cuts.ENV, "a,-prompt_seen")
    assert read() is None and len(calls) == 3
    monkeypatch.delenv(launch_cuts.ENV)
    monkeypatch.setattr(prompt_seen, "_PROVEN", {})
    monkeypatch.setattr(prompt_seen, "attend", lambda *a, **kw: real(*a, **kw) * 2)
    assert read() is None and "other bits than MLX" in launch_cuts.refused()[prompt_seen.CUT][0]


def test_what_it_leaves_to_mlx():
    q, k = mx.zeros((1, 16, 64, 256), dtype=mx.bfloat16), mx.zeros((1, 2, 5000, 256), dtype=mx.bfloat16)
    mask = mx.ones((1, 1, 64, 5000), dtype=mx.bool_)
    assert prompt_seen.fits(q, k, k, mask)
    assert not prompt_seen.fits(q, k, k, None) and not prompt_seen.fits(q, k, k, "causal")
    assert not prompt_seen.fits(q[:, :, :8], k, k, mask[:, :, :8])  # a check of a few rows
    assert not prompt_seen.fits(q, k[:, :, :4096], k[:, :, :4096], mask[..., :4096])  # MLX takes another softmax there
    assert not prompt_seen.fits(q[..., :128], k[..., :128], k[..., :128], mask)  # a head MLX has a kernel for


@m5
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
def test_the_attention_layer_takes_it_for_a_short_piece(dtype, monkeypatch):
    """The layer itself, its own selector and a chat's growing bank: the same bits with and without."""
    from mtplx.models import qwen4_exp

    layer = qwen4_exp.Attention(qwen4_exp.TextArgs(hidden_size=256, num_attention_heads=16, num_key_value_heads=2, head_dim=256))
    layer.set_dtype(dtype)
    words = mx.random.normal((1, 5300, 256), key=mx.random.key(1)).astype(dtype)
    calls, real = [], prompt_seen.attend

    def attend(q, k, v, *, mask, most_blocks, **more):
        calls.append(int(q.shape[2]))
        whole = mask[0, 0, :, : mask.shape[-1] // 4 * 4].reshape(mask.shape[2], -1, 4).any(axis=-1).sum(axis=-1) + mask[0, 0, :, mask.shape[-1] // 4 * 4 :].any(axis=-1)
        assert int(whole.max().item()) <= most_blocks == 513  # what the selector shows has room in the list
        return real(q, k, v, mask=mask, most_blocks=most_blocks, **more)

    monkeypatch.setattr(prompt_seen, "attend", attend)

    def read(switch):
        monkeypatch.setenv(launch_cuts.ENV, switch)
        cache, outs = qwen4_exp.QSACache(4), []
        for start, stop in ((0, 3000), (3000, 5000), (5000, 5201), (5201, 5300)):
            with attention_phase("prefill"):
                outs.append(layer(words[:, start:stop], cache))
            mx.eval(outs, [x for x in (cache.kv.keys, cache.kv.values) if x is not None])
        return outs

    got = read("a")
    assert calls[-2:] == [201, 99]
    calls.clear()
    want = read("a,-prompt_seen")
    assert not calls and all(launch_cuts.bits_equal(a, b) for a, b in zip(got, want))
