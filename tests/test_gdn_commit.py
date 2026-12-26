"""Launch cut ``gdn_commit``: a GDN layer's commit after a verify round in one launch, bit for bit."""

import mlx.core as mx
import pytest

if not mx.metal.is_available():  # pragma: no cover - the kernels are Metal kernels
    pytest.skip("Metal is required", allow_module_level=True)

from mtplx.attention_context import attention_phase
from mtplx.kernels import gdn_commit, gdn_rows_fused, launch_cuts
from mtplx.models.qwen4_exp import verify_capture_scope

from tests.test_gdn_rows_fused import _Cache, _layer, state_layouts


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    launch_cuts.reset_for_tests()
    gdn_commit.reset_for_tests()
    gdn_rows_fused.reset_for_tests()
    yield
    launch_cuts.reset_for_tests()
    gdn_commit.reset_for_tests()
    gdn_rows_fused.reset_for_tests()


def test_the_cut_is_proven_on_this_gpu():
    assert launch_cuts.serves(gdn_commit.CUT), launch_cuts.report()[gdn_commit.CUT]["off_reason"]
    assert gdn_commit.CUT in launch_cuts.DEFAULT_ON


@pytest.mark.parametrize("a_log_in_element_type", [False, True])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows,keep", [(2, 1), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3), (6, 5), (8, 1), (8, 7), (9, 8), (25, 24)])
def test_one_launch_equals_the_stock_replay(rows, keep, dtype, a_log_in_element_type):
    gdn_rows_fused.beta_table(dtype)
    case = gdn_commit._captured_case(rows, dtype, 40 * rows + keep, dtype if a_log_in_element_type else mx.float32)
    assert gdn_commit.check_case(*case, keep) is None


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [24, 104, 128])
def test_a_round_of_many_rows_may_break_anywhere(rows, dtype):
    """The state after a break equals the library's replay of the kept rows, at every place of the round."""

    gdn_rows_fused.beta_table(dtype)
    qkv, q, k, v, a, b, conv_pre, delta_pre, A_log, dt_bias = gdn_commit._captured_case(rows, dtype, rows, mx.float32)
    history = mx.concatenate([conv_pre, qkv], axis=1)
    state = delta_pre
    for keep in range(1, rows):
        _, state = gdn_commit.stock_replay(  # one row more than the last time
            *(t[:, keep - 1 : keep] for t in (qkv, q, k, v, a, b)), conv_pre, A_log, dt_bias, state, 1)
        conv, got = gdn_commit.replay_step(
            qkv.squeeze(0), k.reshape(rows, 2048), v.reshape(rows, 6144), a.squeeze(0), b.squeeze(0), conv_pre, A_log, dt_bias, delta_pre, keep)
        mx.eval(state, conv, got)
        assert launch_cuts.bits_equal(state.reshape(got.shape), got), keep
        assert launch_cuts.bits_equal(history[0, keep : keep + 3], conv), keep


@pytest.mark.parametrize("threads", [256, 512, 1024])
def test_every_thread_layout_gives_the_same_bits(threads):
    gdn_rows_fused.beta_table(mx.bfloat16)
    case = gdn_commit._captured_case(4, mx.bfloat16, 61, mx.bfloat16)
    assert gdn_commit.check_case(*case, 2, threads=threads) is None


def test_rows_past_the_kept_ones_are_not_read():
    gdn_rows_fused.beta_table(mx.bfloat16)
    qkv, q, k, v, a, b, conv_pre, delta_pre, A_log, dt_bias = gdn_commit._captured_case(4, mx.bfloat16, 9, mx.bfloat16)

    def run(qkv_in, k_in, v_in, a_in, b_in):
        out = gdn_commit.replay_step(
            qkv_in.squeeze(0), k_in.reshape(-1, 2048), v_in.reshape(-1, 6144), a_in.squeeze(0), b_in.squeeze(0),
            conv_pre, A_log, dt_bias, delta_pre, 2,
        )
        mx.eval(*out)
        return out

    four = run(qkv, k, v, a, b)
    two = run(qkv[:, :2], k[:, :2], v[:, :2], a[:, :2], b[:, :2])
    for left, right in zip(four, two):
        assert launch_cuts.bits_equal(left, right)


def _replay_on(case, conv_in, delta_in, keep=2):
    qkv, _q, k, v, a, b, _conv, _delta, A_log, dt_bias = case
    return gdn_commit.replay_step(
        qkv.squeeze(0), k.reshape(-1, 2048), v.reshape(-1, 6144), a.squeeze(0), b.squeeze(0),
        conv_in, A_log, dt_bias, delta_in, keep,
    )


@pytest.mark.parametrize("layout", ["slack", "offset", "stepped"])
def test_states_in_any_layout_give_the_same_bits(layout):
    gdn_rows_fused.beta_table(mx.bfloat16)
    case = gdn_commit._captured_case(4, mx.bfloat16, 71, mx.bfloat16)
    layouts = state_layouts(case[6], case[7])
    want = _replay_on(case, *layouts["tight"])
    got = _replay_on(case, *layouts[layout])
    mx.eval(*want, *got)
    for left, right in zip(want, got):
        assert launch_cuts.bits_equal(left, right)


def _captured(layer, rows=4, seed=2):
    """A verify forward of ``rows`` rows through the layer: its captured rows and the states before it."""

    x = (mx.random.normal((1, rows, 2560), key=mx.random.key(seed)) * 0.5).astype(mx.bfloat16)
    conv_pre = mx.random.normal((1, 3, 10240), key=mx.random.key(seed + 1)).astype(mx.bfloat16)
    delta_pre = mx.random.normal((1, 48, 128, 128), key=mx.random.key(seed + 2)) * 0.3
    cache = _Cache()
    cache[0], cache[1] = conv_pre, delta_pre
    with attention_phase("decode_verify"), verify_capture_scope():
        out = layer(x, cache=cache)
    mx.eval(out, cache[0], cache[1])
    return cache._mtplx_verify_rows, conv_pre, delta_pre


@pytest.mark.parametrize("a_log_dtype", [mx.float32, mx.bfloat16])
def test_a_bound_layer_replays_its_own_capture_in_one_launch(monkeypatch, a_log_dtype):
    monkeypatch.setenv("MTPLX_FUSED_CONVNORM_VERIFY", "1")
    layer = _layer(a_log_dtype=a_log_dtype)

    class _Model:
        def named_modules(self):
            return [("layer", layer)]

    (qkv, q, k, v, a, b), conv_pre, delta_pre = _captured(layer)
    assert gdn_commit.replay(layer, qkv, k, v, a, b, conv_pre, delta_pre, 2) is None  # not bound yet

    report = gdn_commit.install(_Model())
    assert report["bound"] == 1, report
    for keep in (1, 2, 3):
        before = launch_cuts.report()[gdn_commit.CUT]["engaged"]
        got = gdn_commit.replay(layer, qkv, k, v, a, b, conv_pre, delta_pre, keep)
        assert got is not None
        assert launch_cuts.report()[gdn_commit.CUT]["engaged"] == before + 1
        want = gdn_commit.stock_replay(qkv, q, k, v, a, b, conv_pre, layer.A_log, layer.dt_bias, delta_pre, keep)
        mx.eval(*got, *want)
        assert tuple(got[0].shape) == tuple(want[0].shape) == (1, 3, 10240)
        assert tuple(got[1].shape) == tuple(want[1].shape) == (1, 48, 128, 128)
        for left, right in zip(want, got):
            assert launch_cuts.bits_equal(left, right)

    # The rows the one-launch verify forward captured are the same rows.
    rows_report = gdn_rows_fused.install(_Model())
    assert rows_report["bound"] == 1, rows_report
    (qkv2, q2, k2, v2, a2, b2), _conv, _delta = _captured(layer)
    got = gdn_commit.replay(layer, qkv2, k2, v2, a2, b2, conv_pre, delta_pre, 3)
    want = gdn_commit.stock_replay(qkv, q, k, v, a, b, conv_pre, layer.A_log, layer.dt_bias, delta_pre, 3)
    mx.eval(*got, *want)
    for left, right in zip(want, got):
        assert launch_cuts.bits_equal(left, right)

    # What the kernel does not serve goes back to the six launches, counted.
    assert gdn_commit.replay(layer, qkv, k, v, a, b, conv_pre, delta_pre, gdn_commit.MAX_KEEP + 1) is None
    assert gdn_commit.replay(layer, qkv, k, v, a, b, conv_pre, delta_pre.astype(mx.bfloat16), 2) is None
    declined = launch_cuts.report()[gdn_commit.CUT]["declined"]
    assert "more kept rows than the kernel replays" in declined
    assert "the delta state is not one float32 state" in declined

    # The switch turns it off again.
    monkeypatch.setenv(launch_cuts.ENV, f"a,-{gdn_commit.CUT}")
    assert gdn_commit.replay(layer, qkv, k, v, a, b, conv_pre, delta_pre, 2) is None


def test_one_kernel_serves_every_wider_break_and_is_checked_once(monkeypatch):
    monkeypatch.setenv("MTPLX_FUSED_CONVNORM_VERIFY", "1")
    layer = _layer(a_log_dtype=mx.bfloat16)

    class _Model:
        def named_modules(self):
            return [("layer", layer)]

    assert gdn_commit.install(_Model())["bound"] == 1
    (qkv, q, k, v, a, b), conv_pre, delta_pre = _captured(layer, rows=6, seed=12)
    assert not [key for key in gdn_commit._VERDICTS if key[2] > 3]
    assert gdn_commit.prove_any(_Model())
    proofs = dict(gdn_commit._VERDICTS)
    assert gdn_commit.replay(layer, qkv, k, v, a, b, conv_pre, delta_pre, 4) is not None
    got = gdn_commit.replay(layer, qkv, k, v, a, b, conv_pre, delta_pre, 5)
    assert gdn_commit._VERDICTS == proofs and set(proofs.values()) == {""}
    want = gdn_commit.stock_replay(qkv, q, k, v, a, b, conv_pre, layer.A_log, layer.dt_bias, delta_pre, 5)
    mx.eval(*got, *want)
    for left, right in zip(want, got):
        assert launch_cuts.bits_equal(left, right)


def test_a_layer_of_another_geometry_is_not_bound(monkeypatch):
    monkeypatch.setenv("MTPLX_FUSED_CONVNORM_VERIFY", "1")
    layer = _layer(a_log_dtype=mx.float16)  # neither float32 nor the layer's bfloat16

    class _Model:
        def named_modules(self):
            return [("layer", layer)]

    report = gdn_commit.install(_Model())
    assert report["bound"] == 0
    assert "the layer's gate parameters are not in the proven element types" in report["reasons"]
    assert getattr(layer, "_mtplx_gdn_commit", None) is None
