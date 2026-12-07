"""Launch cut ``gdn_rows``: a GDN layer's verify rows in one launch, bit for bit.

The kernel must equal the six-launch chain it replaces (rows kernel, beta
sigmoid, decay chain, delta recurrence, RMS norm, sigmoid output gate) at
every width it serves, in both element types, in a compiled step and in the
eager verify forward, on the layer itself with the capture rows on.  It must
not serve what it was not proven for, and it must keep nothing alive.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from mtplx.kernels import gdn_rows_fused as rows_fused
from mtplx.kernels import launch_cuts
from mtplx.kernels.launch_cuts import COMPILED, EAGER_VERIFY
from mtplx.models.qwen4_exp import GatedDeltaNet, SigmoidRMSNormGated, TextArgs

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")

ROWS = (2, 3, 4, 5, 6)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv(launch_cuts.ENV, f"a,+{rows_fused.CUT}")
    launch_cuts.reset_for_tests()
    yield
    launch_cuts.reset_for_tests()


def _norm(dtype) -> SigmoidRMSNormGated:
    norm = SigmoidRMSNormGated(128)
    norm.weight = (1.0 + 0.2 * mx.random.normal((128,), key=mx.random.key(11))).astype(dtype)
    return norm


def _both(rows, dtype, context, seed, *, threads=None, a_log_in_element_type=False):
    rows_fused._build_tables(dtype)
    wide, conv_state, conv_w, A_log, dt_bias, delta = rows_fused._random_case(
        rows, dtype, seed, seed * 977, dtype if a_log_in_element_type else mx.float32
    )
    norm = _norm(dtype)

    def chain(wide_in, conv_in, delta_in):
        return rows_fused.stock_rows(*rows_fused._split(wide_in), conv_in, conv_w, A_log, dt_bias, delta_in, norm)

    def fused(wide_in, conv_in, delta_in):
        return rows_fused.rows_step(
            *rows_fused._split(wide_in), conv_in, conv_w, A_log, dt_bias, delta_in, norm.weight,
            eps=float(norm.eps), context=context, threads=threads,
        )

    want = rows_fused._in_context(context, chain, wide, conv_state, delta)
    got = rows_fused._in_context(context, fused, wide, conv_state, delta)
    return want, got


def test_the_cut_is_proven_on_this_gpu():
    assert launch_cuts.serves(rows_fused.CUT), launch_cuts.report()[rows_fused.CUT]["off_reason"]


@pytest.mark.parametrize("context", [COMPILED, EAGER_VERIFY])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", ROWS)
def test_one_launch_equals_the_six_launch_chain(rows, dtype, context):
    want, got = _both(rows, dtype, context, 100 + rows)
    assert rows_fused._first_difference(want, got) is None


@pytest.mark.parametrize("context", [COMPILED, EAGER_VERIFY])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", ROWS)
def test_one_launch_equals_the_chain_with_a_log_in_the_element_type(rows, dtype, context):
    # The Flash-Next packs store A_log in bfloat16; the chain widens it to float32 first.
    want, got = _both(rows, dtype, context, 300 + rows, a_log_in_element_type=True)
    assert rows_fused._first_difference(want, got) is None


@pytest.mark.parametrize("threads", [256, 512, 1024])
def test_every_thread_layout_gives_the_same_bits(threads):
    want, got = _both(4, mx.bfloat16, COMPILED, 31, threads=threads)
    assert rows_fused._first_difference(want, got) is None


@pytest.mark.parametrize("a_log_in_element_type", [False, True])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_decay_equals_the_compiled_chain_at_every_input(dtype, a_log_in_element_type):
    A_log = (mx.random.normal((48,), key=mx.random.key(5)) * 2.0).astype(dtype if a_log_in_element_type else mx.float32)
    dt_bias = (mx.random.normal((48,), key=mx.random.key(6)) * 2.0).astype(dtype)
    assert rows_fused.decay_check(A_log, dt_bias) is None


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_gate_tables_are_the_live_lowerings_at_every_input(dtype):
    values = rows_fused._all_inputs(dtype)
    ones = mx.ones((1 << 16,), dtype=dtype)
    finite = mx.abs(values.astype(mx.float32)) < float("inf")
    for context in (COMPILED, EAGER_VERIFY):
        table = rows_fused.gate_table(dtype, context)
        norm = SigmoidRMSNormGated(1)
        # SigmoidRMSNormGated's own gate lines on a value of one.
        def gate(z, x):
            return (mx.sigmoid(z.astype(mx.float32)) * x.astype(mx.float32)).astype(dtype)

        want = rows_fused._in_context(context, gate, values, ones)
        got = table.astype(dtype)
        same = mx.logical_or(mx.logical_not(finite), mx.view(want, mx.uint16) == mx.view(got, mx.uint16))
        assert bool(mx.all(same).item()), context
        del norm


def test_rows_do_not_depend_on_later_rows():
    # A row's output is a function of the rows before it: the first two rows of a
    # four-row window equal a two-row window on the same state.
    dtype = mx.bfloat16
    rows_fused._build_tables(dtype)
    wide, conv_state, conv_w, A_log, dt_bias, delta = rows_fused._random_case(4, dtype, 77, 0)
    norm = _norm(dtype)

    def run(wide_in):
        return rows_fused.rows_step(
            *rows_fused._split(wide_in), conv_state, conv_w, A_log, dt_bias, delta, norm.weight,
            eps=float(norm.eps), context=COMPILED,
        )

    four = run(wide)
    two = run(mx.contiguous(wide[:2]))
    mx.eval(*four, *two)
    assert launch_cuts.bits_equal(four[0][:2], two[0])
    for index in (3, 4, 5):
        assert launch_cuts.bits_equal(four[index][:2], two[index])


def state_layouts(conv_state, delta):
    """The same two states in the layouts a live cache can hand the kernels, by name.

    ``tight``: buffers of their own size.  ``slack``: the front of buffers
    larger than they are, as MLX's buffer cache hands a state a recycled
    buffer (20 KB more for a 16-bit conv state: ``mx.contiguous`` copied that
    one, round to round differently, and the native engine's recordings of a
    verify step disagreed).  ``offset``: the back of larger buffers.
    ``stepped``: every other element of a buffer twice their size (MLX keeps
    the flat reshape a view with a step of two).
    """

    def slack(x):
        return mx.concatenate([x, x[:1]], axis=0)[: x.shape[0]]

    def offset(x):
        return mx.concatenate([x[:1], x], axis=0)[1:]

    def stepped(x):
        return mx.stack([x, -x], axis=-1)[..., 0]

    layouts = {"tight": (conv_state, delta)}
    for name, make in (("slack", slack), ("offset", offset), ("stepped", stepped)):
        layouts[name] = (make(conv_state), make(delta))
    mx.eval(*[array for pair in layouts.values() for array in pair])
    return layouts


def _rows_step_on(wide, conv_w, A_log, dt_bias, norm, conv_in, delta_in):
    return rows_fused.rows_step(
        *rows_fused._split(wide), conv_in, conv_w, A_log, dt_bias, delta_in, norm.weight,
        eps=float(norm.eps), context=EAGER_VERIFY,
    )


@pytest.mark.parametrize("layout", ["slack", "offset", "stepped"])
def test_states_in_any_layout_give_the_same_bits(layout):
    dtype = mx.bfloat16
    rows_fused._build_tables(dtype)
    wide, conv_state, conv_w, A_log, dt_bias, delta = rows_fused._random_case(4, dtype, 91, 0)
    norm = _norm(dtype)
    layouts = state_layouts(conv_state, delta)
    want = _rows_step_on(wide, conv_w, A_log, dt_bias, norm, *layouts["tight"])
    got = _rows_step_on(wide, conv_w, A_log, dt_bias, norm, *layouts[layout])
    mx.eval(*want, *got)
    assert rows_fused._first_difference(want, got) is None


def test_a_broadcast_state_is_read_as_its_value():
    dtype = mx.bfloat16
    rows_fused._build_tables(dtype)
    wide, _conv, conv_w, A_log, dt_bias, _delta = rows_fused._random_case(4, dtype, 92, 0)
    norm = _norm(dtype)
    conv_shape, delta_shape = (3, rows_fused._C), (rows_fused._HV, rows_fused._HD, rows_fused._HD)
    want = _rows_step_on(
        wide, conv_w, A_log, dt_bias, norm, mx.full(conv_shape, 0.375, dtype=dtype), mx.full(delta_shape, 0.125)
    )
    got = _rows_step_on(
        wide, conv_w, A_log, dt_bias, norm,
        mx.broadcast_to(mx.array(0.375, dtype=dtype), conv_shape),
        mx.broadcast_to(mx.array(0.125), delta_shape),
    )
    mx.eval(*want, *got)
    assert rows_fused._first_difference(want, got) is None


class _Cache:
    lengths = None

    def __init__(self):
        self._slots = [None, None]

    def __getitem__(self, index):
        return self._slots[index]

    def __setitem__(self, index, value):
        self._slots[index] = value

    def advance(self, rows):
        return None


def _layer(dtype=mx.bfloat16, a_log_dtype=mx.float32):
    """A GDN layer of the family geometry with a fused input projection, as a pack has.

    ``a_log_dtype``: float32 (the small test model) or the element type (the Flash-Next packs).
    """

    from mlx.utils import tree_map

    from mtplx.models.qwen4_exp import _FusedGDNInProj

    mx.random.seed(41)
    layer = GatedDeltaNet(TextArgs())
    layer.eval()
    layer.conv1d.weight = mx.random.normal(layer.conv1d.weight.shape) * 0.3
    layer.A_log = mx.random.normal(layer.A_log.shape)
    layer.dt_bias = mx.random.normal(layer.dt_bias.shape)
    layer.norm.weight = 1.0 + 0.2 * mx.random.normal(layer.norm.weight.shape)
    layer.update(tree_map(lambda p: p.astype(dtype), layer.parameters()))
    layer.A_log = layer.A_log.astype(a_log_dtype)
    weight = mx.concatenate(
        [getattr(layer, name).weight for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")], axis=0
    ).astype(mx.float32)
    packed, scales, biases = mx.quantize(weight, group_size=32, bits=4)
    layer.in_proj_fused = _FusedGDNInProj(packed, scales.astype(dtype), biases.astype(dtype), 32, 4, "affine", [10240, 16384, 16432])
    mx.eval(layer.parameters())
    return layer


def test_a_layer_takes_the_launch_only_after_install_binds_it(monkeypatch):
    monkeypatch.setenv("MTPLX_FUSED_CONVNORM_VERIFY", "1")
    layer = _layer()
    x = (mx.random.normal((1, 4, 2560), key=mx.random.key(2)) * 0.5).astype(mx.bfloat16)

    def run():
        cache = _Cache()
        out = layer(x, cache=cache)
        mx.eval(out, cache[0], cache[1])
        return out, cache[0], cache[1]

    from mtplx.attention_context import attention_phase

    with attention_phase("decode_verify"):
        unbound = run()
    assert launch_cuts.report()[rows_fused.CUT]["engaged"] == 0

    class _Model:
        def named_modules(self):
            return [("layer", layer)]

    report = rows_fused.install(_Model())
    assert report["bound"] == 1, report
    assert set(report["contexts"]) == {COMPILED, EAGER_VERIFY}
    before = launch_cuts.report()[rows_fused.CUT]["engaged"]
    with attention_phase("decode_verify"):
        bound = run()
    assert launch_cuts.report()[rows_fused.CUT]["engaged"] == before + 1
    for left, right in zip(unbound, bound):
        assert launch_cuts.bits_equal(left, right)

    # Outside a decode context (a short prefill tail) the chain serves.
    with attention_phase("prefill"):
        prefill = run()
    assert launch_cuts.report()[rows_fused.CUT]["engaged"] == before + 1
    for left, right in zip(unbound, prefill):
        assert launch_cuts.bits_equal(left, right)

    # Seventeen rows exceed the 2..16 verify band.
    seventeen = (mx.random.normal((1, 17, 2560), key=mx.random.key(3)) * 0.5).astype(mx.bfloat16)
    with attention_phase("decode_verify"):
        mx.eval(layer(seventeen, cache=_Cache()))
    assert launch_cuts.report()[rows_fused.CUT]["engaged"] == before + 1

    # The switch turns it off again.
    monkeypatch.setenv(launch_cuts.ENV, f"a,-{rows_fused.CUT}")
    with attention_phase("decode_verify"):
        off = run()
    assert launch_cuts.report()[rows_fused.CUT]["engaged"] == before + 1
    for left, right in zip(unbound, off):
        assert launch_cuts.bits_equal(left, right)


def test_a_layer_with_a_log_in_the_element_type_is_bound(monkeypatch):
    """The Flash-Next packs store ``A_log`` in bfloat16: all 36 of their GDN layers kept six launches until this was served."""

    monkeypatch.setenv("MTPLX_FUSED_CONVNORM_VERIFY", "1")
    layer = _layer(a_log_dtype=mx.bfloat16)
    assert layer.A_log.dtype == mx.bfloat16
    x = (mx.random.normal((1, 4, 2560), key=mx.random.key(2)) * 0.5).astype(mx.bfloat16)

    def run():
        cache = _Cache()
        out = layer(x, cache=cache)
        mx.eval(out, cache[0], cache[1])
        return out, cache[0], cache[1]

    from mtplx.attention_context import attention_phase

    with attention_phase("decode_verify"):
        unbound = run()

    class _Model:
        def named_modules(self):
            return [("layer", layer)]

    report = rows_fused.install(_Model())
    assert report["bound"] == 1, report
    assert set(report["contexts"]) == {COMPILED, EAGER_VERIFY}
    before = launch_cuts.report()[rows_fused.CUT]["engaged"]
    with attention_phase("decode_verify"):
        bound = run()
    assert launch_cuts.report()[rows_fused.CUT]["engaged"] == before + 1
    for left, right in zip(unbound, bound):
        assert launch_cuts.bits_equal(left, right)


def test_a_layer_with_a_log_in_another_type_is_not_bound(monkeypatch):
    monkeypatch.setenv("MTPLX_FUSED_CONVNORM_VERIFY", "1")
    layer = _layer(a_log_dtype=mx.float16)  # neither float32 nor the layer's bfloat16

    class _Model:
        def named_modules(self):
            return [("layer", layer)]

    report = rows_fused.install(_Model())
    assert report["bound"] == 0
    assert "the layer's gate or norm parameters are not in the proven element types" in report["reasons"]


def test_a_layer_of_another_geometry_is_not_bound(monkeypatch):
    monkeypatch.setenv("MTPLX_FUSED_CONVNORM_VERIFY", "1")
    layer = _layer()
    layer.in_proj_fused = None

    class _Model:
        def named_modules(self):
            return [("layer", layer)]

    report = rows_fused.install(_Model())
    assert report["bound"] == 0
    assert "the layer has no fused input projection" in report["reasons"]
    assert getattr(layer, "_mtplx_gdn_rows", None) is None


def test_the_launch_keeps_nothing_alive():
    dtype = mx.bfloat16
    rows_fused._build_tables(dtype)
    _wide, conv_state, conv_w, A_log, dt_bias, delta = rows_fused._random_case(4, dtype, 5, 0)
    norm = _norm(dtype)

    def step(wide_in, conv_in, delta_in):
        with launch_cuts.traced_body():
            return rows_fused.rows_step(
                *rows_fused._split(wide_in), conv_in, conv_w, A_log, dt_bias, delta_in, norm.weight,
                eps=float(norm.eps), context=COMPILED,
            )[:3]

    compiled = mx.compile(step)

    def rounds(count):
        conv, state = conv_state, delta
        for index in range(count):
            wide = (mx.random.normal((4, 16480), key=mx.random.key(index)) * 1.7).astype(dtype)
            y, conv, state = compiled(wide, conv, state)
            mx.eval(y, conv, state)
        return conv, state

    held = rounds(20)
    mx.synchronize()
    mx.clear_cache()
    start = int(mx.get_active_memory())
    held = rounds(200)
    mx.synchronize()
    mx.clear_cache()
    grown = int(mx.get_active_memory()) - start
    # One round's rows are 132 KB; 200 rounds kept alive would be 26 MB.
    assert grown < 1_000_000, grown
    del held
