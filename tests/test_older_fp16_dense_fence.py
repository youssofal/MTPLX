"""The FP16 4B and 9B keep the shipped route on a Mac without tensor units (lead, 20 Nov).

On the older-family path the dense lane lost at 64K in two windows (restored
greedy 53.69 against 60.97 and 52.10 against 69.48 tok/s) in code native and
eager verify share, so these packs load without it, at every context.
"""

from types import SimpleNamespace

import mlx.core as mx

from mtplx import nax_detect, runtime
from mtplx.kernels import launch_cuts


def _text(dtype=mx.float16, heads=16, kv_heads=4, dim=256):
    norm = SimpleNamespace(weight=mx.ones((8,), dtype=dtype))
    args = SimpleNamespace(num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=dim)
    return SimpleNamespace(args=args, model=SimpleNamespace(norm=norm))


def test_an_fp16_dense_trunk_without_tensor_units_keeps_the_shipped_route(monkeypatch):
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    monkeypatch.setenv(launch_cuts.ENV, "a")
    reason = runtime._older_fp16_dense_refusal(_text())
    assert reason and "shipped route" in reason
    # The same pack with tensor units, a BF16 pack, or another geometry keeps the lane.
    assert runtime._older_fp16_dense_refusal(_text(mx.bfloat16)) is None
    assert runtime._older_fp16_dense_refusal(_text(heads=32)) is None
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    assert runtime._older_fp16_dense_refusal(_text()) is None
    # Naming the attention cut keeps the lane on such a Mac, for measurement.
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    monkeypatch.setenv(launch_cuts.ENV, "a,+dense_causal_attention")
    assert runtime._older_fp16_dense_refusal(_text()) is None
