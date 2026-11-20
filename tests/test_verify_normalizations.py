import mlx.core as mx
import mlx.nn as nn
import pytest

from mtplx.attention_context import attention_phase
from mtplx.kernels import attention_verify, launch_cuts, residual_norm, verify_cut
from mtplx.kernels.first_use import ProofCache
from tests.a3b_tiny_synth import tiny_model

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal verify kernels")


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_verified_norms_keep_both_rows_and_the_image_rotary_offset(monkeypatch, dtype):
    from mtplx.attention_split import _full_attention_layers

    model = tiny_model(seed=17, head_dim=256, num_attention_heads=8, num_key_value_heads=1)
    model.set_dtype(dtype)
    layers = model.language_model.model.layers
    attn = list(_full_attention_layers(model))[0]
    norm = layers[-1].post_attention_layernorm
    assert type(norm) is nn.RMSNorm
    monkeypatch.setenv(launch_cuts.ENV, "a,+residual_norm,+verify_qk_norm,+verify_qk_rotary")
    # Deterministic admission in a correctness test. The real timer is exercised separately.
    monkeypatch.setattr(verify_cut, "gpu_minima", lambda *args, **kwargs: (200, 100))
    proofs = ProofCache(None, None)
    residual_norm.install(layers, proofs)
    attention_verify.install([attn], proofs)
    with attention_phase("decode_verify"):
        before = launch_cuts.report()[attention_verify.ROTARY]["engaged"]
        for width in (1, 4, 8):
            x, r = residual_norm._cases(norm, width)[2]
            q, k, _ = attention_verify._cases(attn, width)[0]
            # A restored image turn carries a tensor offset plus a nonzero rotary delta.
            pos = mx.array(131071, mx.int32) + mx.array(-37, mx.int32)
            for want, got in (
                (residual_norm._stock(norm, x, r), residual_norm.output(norm, x, r)),
                (attention_verify._stock(attn, q, k, pos), attention_verify.output(attn, q, k, pos)),
            ):
                assert got is not None and all(launch_cuts.bits_equal(a, b) for a, b in zip(want, got))
            for offset in (-53, -2, 0, 65535):
                source = mx.array(offset, mx.int32)
                wanted = attention_verify._stock(attn, q, k, source)
                actual = attention_verify.output(attn, q, k, source)
                assert all(launch_cuts.bits_equal(a, b) for a, b in zip(wanted, actual))
        assert launch_cuts.report()[attention_verify.ROTARY]["engaged"] > before
        monkeypatch.setenv(launch_cuts.ENV, "a,-residual_norm,-verify_qk_norm,-verify_qk_rotary")
        assert residual_norm.output(norm, x, r) is None
        assert attention_verify.output(attn, q, k, pos) is None


def test_rejected_width_is_counted_and_serves_the_parent(monkeypatch):
    norm = nn.RMSNorm(128)
    norm.set_dtype(mx.bfloat16)
    norm._mtplx_residual_norm_widths = frozenset()
    monkeypatch.setenv(launch_cuts.ENV, "a,+residual_norm")
    with attention_phase("decode_verify"):
        x = mx.ones((1, 4, 128), mx.bfloat16)
        before = sum(launch_cuts.report()[residual_norm.CUT]["declined"].values())
        assert residual_norm.output(norm, x, x) is None
        assert sum(launch_cuts.report()[residual_norm.CUT]["declined"].values()) == before + 1


def test_joined_attention_products_preserve_each_quantized_matrix(monkeypatch):
    from mtplx.attention_split import _full_attention_layers

    model = tiny_model(seed=13, hidden_size=512, head_dim=128, num_attention_heads=4, num_key_value_heads=1)
    attn = next(_full_attention_layers(model))
    monkeypatch.setenv(launch_cuts.ENV, "a,+verify_attention_projections")
    attention_verify.install_projections([attn], ProofCache(None, None))
    with attention_phase("decode_verify"):
        for rows in (4, 8):
            x = mx.random.normal((1, rows, 512), key=mx.random.key(rows)).astype(mx.bfloat16)
            actual = attention_verify.project(attn, x)
            expected = (attn.q_proj(x), attn.k_proj(x), attn.v_proj(x))
            assert actual is not None and all(launch_cuts.bits_equal(a, b) for a, b in zip(actual, expected))
        attn.v_proj = nn.Linear(512, attn.v_proj.weight.shape[0], bias=False)
        assert attention_verify.project(attn, x) is None


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_draft_input_rows_preserve_both_concat_orders_and_the_kill_switch(monkeypatch, dtype):
    from types import SimpleNamespace
    from mtplx.kernels import draft_input_norms

    mtp = SimpleNamespace(pre_fc_norm_embedding=nn.RMSNorm(256), pre_fc_norm_hidden=nn.RMSNorm(256))
    mtp.pre_fc_norm_embedding.weight = mx.full((256,), .25, dtype)
    mtp.pre_fc_norm_hidden.weight = mx.full((256,), 3, dtype)
    monkeypatch.setenv(launch_cuts.ENV, "a,+draft_input_norms")
    monkeypatch.setattr(draft_input_norms, "gpu_minima", lambda *args, **kwargs: (200, 100))
    draft_input_norms.install(mtp, ProofCache(None, None))
    e, h = [mx.random.normal((1, 1, 256), key=mx.random.key(i)).astype(dtype) for i in (31, 41)]
    for order in ("embedding_hidden", "hidden_embedding"):
        en, hn = mtp.pre_fc_norm_embedding(e), mtp.pre_fc_norm_hidden(h)
        expected = mx.concatenate([en, hn] if order == "embedding_hidden" else [hn, en], axis=-1)
        assert launch_cuts.bits_equal(expected, draft_input_norms.output(mtp, e, h, order))
        es, hs = (mx.concatenate([value * factor for factor in (1, -2, 3, .5)]) for value in (e, h))
        solo = mx.concatenate([draft_input_norms.output(mtp, es[i:i+1], hs[i:i+1], order) for i in range(4)])
        assert launch_cuts.bits_equal(solo, draft_input_norms.output(mtp, es, hs, order, streams=4))
    monkeypatch.setenv(launch_cuts.ENV, "a,-draft_input_norms")
    assert draft_input_norms.output(mtp, e, h, "embedding_hidden") is None
