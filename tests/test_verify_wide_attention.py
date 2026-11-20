from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx.attention_context import attention_phase
from mtplx.compile_state import compiled_step_body
from mtplx.graphbank import TensorOffsetKVCache
from mtplx.kernels import launch_cuts, wide_attention
from mtplx.kernels.first_use import ProofCache


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal verify attention")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("d", [128, 256])
def test_actual_bank_shape_proves_the_stock_reduction_and_switch(dtype, d, monkeypatch):
    from mtplx.engine import runtime as engine

    if not engine.available():
        pytest.skip("native recording supplies the stock key reduction")
    rows, n = 8, 256
    monkeypatch.setenv(launch_cuts.ENV, "a,+verify_wide_attention")
    attn = SimpleNamespace(num_attention_heads=16, num_key_value_heads=2, scale=d**-.5)
    rt = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)]))
    q = mx.random.normal((1, attn.num_attention_heads, rows, d), key=mx.random.key(88)).astype(dtype)
    k, v = [mx.random.normal((1, attn.num_key_value_heads, n, d), key=mx.random.key(seed)).astype(dtype) for seed in (77, 66)]
    mask = mx.arange(n)[None, :] <= mx.arange(n - rows, n)[:, None]
    wide_attention.install([attn], ProofCache(None, None))
    monkeypatch.setattr(wide_attention, "gpu_minima", lambda *args: (200, 100))
    wide_attention.prepare(rt, [TensorOffsetKVCache(k, v, 10)], rows)
    native = engine.engine()
    operands = [q, k, v, mask]
    mx.eval(operands)
    fn = mx.compile(lambda q, k, v, m: mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask=m))
    recorded, _ = native.record_function(fn, operands, name="stock wide attention")
    served_reduction = any("gemv_wide_" in s.kernel_name and
                           ("_kl16_" in s.kernel_name or "_kl32_" in s.kernel_name) for s in recorded.ir.steps)
    with attention_phase("decode_verify"):
        assert wide_attention.output(attn, q, k, v, mask) is None
    with compiled_step_body():
        actual = wide_attention.output(attn, q, k, v, mask)
        if not served_reduction:
            assert actual is None
            assert any("stock selected another" in why for why in launch_cuts.report()[wide_attention.CUT]["declined"])
            return
        assert actual is not None
        assert launch_cuts.bits_equal(actual, mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask=mask))
        assert wide_attention.output(attn, q, k, v, mask.astype(mx.float16)) is None
        monkeypatch.setenv(launch_cuts.ENV, "a,-verify_wide_attention")
        assert wide_attention.output(attn, q, k, v, mask) is None
