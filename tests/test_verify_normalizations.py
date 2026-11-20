import mlx.core as mx
import mlx.nn as nn
import pytest

from mtplx.attention_context import attention_phase
from mtplx.kernels import attention_verify, launch_cuts, residual_norm
from mtplx.kernels.first_use import ProofCache
from tests.a3b_tiny_synth import tiny_model

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal verify kernels")


@pytest.fixture(scope="module", autouse=True)
def _observe_pipelines_before_proving_norms():
    from mtplx.engine import runtime
    if runtime.available():
        runtime.engine()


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
                (residual_norm.stock(norm, x, r), residual_norm.output(norm, x, r)),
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


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_four_stream_residuals_match_each_solo_row_and_count_the_forward_once(dtype, monkeypatch):
    from types import SimpleNamespace
    from mtplx.compile_state import compiled_step_body

    norms = [nn.RMSNorm(256) for _ in range(2)]
    for index, norm in enumerate(norms):
        norm.weight = mx.random.normal((256,), key=mx.random.key(index + 7)).astype(dtype)
    layers = [SimpleNamespace(post_attention_layernorm=norm) for norm in norms]
    monkeypatch.setenv(launch_cuts.ENV, "a,+residual_norm")
    proofs = ProofCache(None, None)
    residual_norm.install(layers, proofs, streams=4)
    x, r = residual_norm._cases(norms[0], 4, streams=4)[-1]
    with compiled_step_body():
        count = launch_cuts.report()[residual_norm.CUT]["engaged"]
        for norm in norms:
            assert residual_norm.output(norm, x[:2], r[:2], streams=2) is None
            actual = residual_norm.output(norm, x, r, streams=4)
            assert actual is not None
            expected = [residual_norm.stock(norm, x[i:i + 1], r[i:i + 1]) for i in range(4)]
            assert all(launch_cuts.bits_equal(a, mx.concatenate(solo, axis=0)) for a, solo in zip(actual, zip(*expected)))
        assert launch_cuts.report()[residual_norm.CUT]["engaged"] == count + 1


@pytest.mark.parametrize("width", [4, 8])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_partial_image_rope_records_the_same_launches_with_a_live_norm_view(monkeypatch, width, dtype):
    from mtplx.attention_split import _full_attention_layers
    from mtplx.dense_mrope import DenseMRopeAdapter, ROLE_TRUNK, dense_mrope_scope, mrope_axes
    from mtplx.engine import runtime
    from mtplx.engine.site import compare_outputs, compare_structure
    from mtplx.kernels import paired_norm
    from tests import dense_mrope_synth as images

    if not runtime.available():
        pytest.skip(runtime.unavailable())
    engine = runtime.Engine()
    model = tiny_model(head_dim=256, num_attention_heads=8, num_key_value_heads=1)
    model.set_dtype(dtype)
    attn = next(_full_attention_layers(model))
    axes = mrope_axes((11, 11, 10), True, 32)
    attn.rope = DenseMRopeAdapter(nn.RoPE(64, traditional=False), axes, ROLE_TRUNK)
    q, k, _ = attention_verify._cases(attn, width)[0]
    weights = [attn.q_norm.weight, attn.k_norm.weight]
    mx.eval(q, k, weights)
    engine.pin(weights)
    state = images.position_state()
    pos = len(images.PROMPT) + 23
    held = []
    join = paired_norm.join
    with dense_mrope_scope(state):
        record = lambda q, k: attention_verify.rotate(attn, q, k, pos)
        first, before = engine.record_function(record, [q, k], name="partial image rotation")
        def hold(*args, **kwargs):
            joined = join(*args, **kwargs)
            held.append(joined)
            return joined
        monkeypatch.setattr(paired_norm, "join", hold)
        second, after = engine.record_function(record, [q, k], name="partial image rotation")
        reference = attention_verify._stock(attn, q, k, pos)
        assert compare_outputs(before, reference) is None
        assert compare_outputs(after, reference) is None
        assert [s.kernel_name for s in first.ir.steps] == [s.kernel_name for s in second.ir.steps]
        assert compare_structure(first.ir, second.ir) is None
        # The rows inside the image carry separate axes and take the model's adapter.
        inside = state.plan(2, width)
        assert inside[0] != "shift"
        assert compare_outputs(attention_verify.rotate(attn, q, k, 2),
                               attention_verify._stock(attn, q, k, 2)) is None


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

    monkeypatch.setenv(launch_cuts.ENV, "a,+draft_input_norms")

    mtp = SimpleNamespace(pre_fc_norm_embedding=nn.RMSNorm(256), pre_fc_norm_hidden=nn.RMSNorm(256))
    mtp.pre_fc_norm_embedding.weight = mx.full((256,), .25, dtype)
    mtp.pre_fc_norm_hidden.weight = mx.full((256,), 3, dtype)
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
