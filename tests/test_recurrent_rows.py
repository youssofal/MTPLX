"""The recurrent rows launch against the nine launches it replaces.

Layers of the model library's own class at a reduced size (four value heads
on two key heads of 128, 1,024 convolution channels), with random weights:
every width from one to eight rows, eager and traced, every output and every
capture row bit for bit; the install, the hook in the verify forward, the
counters, the switch, the fallbacks.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

pytest.importorskip("mlx_lm.models.qwen3_5_moe")

from mtplx import gdn_capture  # noqa: E402
from mtplx.attention_context import attention_phase  # noqa: E402
from mtplx.compile_state import compiled_step_body  # noqa: E402
from mtplx.kernels import launch_cuts, recurrent_rows  # noqa: E402
from mtplx.kernels.launch_cuts import COMPILED, EAGER_VERIFY  # noqa: E402
from tests.a3b_tiny_synth import tiny_model  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="the kernel is a Metal kernel")

#: Heads of 128 (what the kernel is written for), two value heads a key head as on the 35B.
HEADS = dict(linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=128, linear_value_head_dim=128)
SWITCH_ON = f"a,+{recurrent_rows.CUT}"


@pytest.fixture(autouse=True)
def _switch(monkeypatch):
    monkeypatch.setenv(launch_cuts.ENV, SWITCH_ON)
    for name in recurrent_rows._OTHER_LANES:
        monkeypatch.delenv(name, raising=False)
    launch_cuts.reset_for_tests()
    recurrent_rows.reset_state()
    yield
    launch_cuts.reset_for_tests()
    recurrent_rows.reset_state()


@pytest.fixture(scope="module")
def model():
    return tiny_model(seed=3, **HEADS)


def _layers(model):
    return [layer.linear_attn for layer in model.language_model.model.layers if getattr(layer, "linear_attn", None) is not None]


def _same(a, b) -> bool:
    return recurrent_rows._same(a, b)


def test_sizes_are_read_from_the_layer(model):
    gdn = _layers(model)[0]
    sizes = recurrent_rows.of_module(gdn)
    assert (sizes.conv_dim, sizes.key_dim, sizes.heads_v, sizes.heads_k, sizes.keep) == (1024, 256, 4, 2, 3)
    assert sizes.dtype == mx.bfloat16 and sizes.a_log in (mx.float32, mx.bfloat16)
    assert sizes.describe().startswith("1024 convolution channels, 4 value heads on 2 key heads of 128")
    small = _layers(tiny_model(seed=1))[0]  # heads of 64
    with pytest.raises(recurrent_rows.Unfit, match="heads of 64 keys"):
        recurrent_rows.of_module(small)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_wide_dense_rows_keep_the_convolution_norm_state_and_tape_bits(model, dtype):
    gdn = type(_layers(model)[0])(model.language_model.args)
    gdn.set_dtype(dtype)
    sizes = recurrent_rows.of_module(gdn)
    for width in (7, 8):
        for context in recurrent_rows.CONTEXTS:
            plan, why = recurrent_rows.prove(gdn, sizes, width, context, 127,
                                             candidates=recurrent_rows.layouts(width, dense=True))
            assert plan is not None, why
            assert plan[0] == "wide512" and recurrent_rows.launches(plan[0]) == 1


def test_the_decay_is_the_compiled_chain_at_every_input(model):
    for gdn in _layers(model):
        assert recurrent_rows.decay_check(gdn) is None


@pytest.fixture(scope="module", params=(mx.bfloat16, mx.float16))
def arithmetic_model(request):
    value = tiny_model(seed=3, **HEADS)
    value.set_dtype(request.param)
    return value


@pytest.mark.parametrize("kind", ["rows", "head", "prepare"])
@pytest.mark.parametrize("context", recurrent_rows.CONTEXTS)
def test_every_width_gives_the_layers_own_bits(arithmetic_model, context, kind):
    gdn = _layers(arithmetic_model)[1]
    sizes = recurrent_rows.of_module(gdn)
    for rows in recurrent_rows.WIDTHS:
        candidates = [layout for layout in recurrent_rows.layouts(rows) if layout.startswith(kind)]
        plan, why = recurrent_rows.prove(gdn, sizes, rows, context, 40 + rows, candidates=candidates)
        assert plan is not None, (rows, context, why)
        layout, form = plan
        assert layout.startswith(kind) and recurrent_rows.launches(layout) == {"head": 1, "rows": 2, "prepare": 3}[kind]
        for seed in (1, 2, 3):
            ops = recurrent_rows._operands(sizes, rows, seed, 3.0)
            want = recurrent_rows._run(context, lambda *a: recurrent_rows.chain(gdn, sizes, *a, final_conv=True), *ops)
            got = recurrent_rows._run(context, lambda *a: recurrent_rows.launch(gdn, sizes, context, layout, form, *a, final_conv=True), *ops)
            for name, left, right in zip(recurrent_rows._NAMES, want, got, strict=True):
                assert _same(left, right), (rows, context, seed, name)


def test_dense_widths_offer_only_their_qualified_partitions(monkeypatch):
    assert recurrent_rows.layouts(8, dense=True) == ("wide512", "head512")
    monkeypatch.setenv(recurrent_rows.LAYOUT_ENV, "head")
    assert recurrent_rows.layouts(8, dense=True) == ("head512",)
    assert recurrent_rows.layouts(4, dense=True) == ("head512", "head256", "head1024")
    monkeypatch.setenv(recurrent_rows.LAYOUT_ENV, "nothing of that name")
    assert recurrent_rows.layouts(8, dense=True) == ("wide512", "head512")


def test_the_fastest_proven_layout_can_win_even_when_checked_last(model, monkeypatch):
    from mtplx.kernels.first_use import GpuRace, ProofCache

    assert recurrent_rows.layouts(4)[0] == "head768"
    gdn = _layers(model)[0]
    proofs = ProofCache(None, None)
    decide = proofs.decide
    def priced(name, shape, prove, **kwargs):
        last = shape[-1] == "head256"
        sample = GpuRace((1000,) * 9, ((220 if last else 185),) * 9, 2,
                         (100,) * 9, ((5 if last else 150),) * 9)
        return decide(name, shape, prove, race=lambda _: sample)
    monkeypatch.setattr(proofs, "decide", priced)
    candidate, why = recurrent_rows._select_layout(gdn, gdn, recurrent_rows.of_module(gdn), 4,
                                                    "compiled", 41, proofs)
    assert candidate is not None and candidate[0] == "head256", why


class _Cache(list):
    def advance(self, rows):
        self.rows = getattr(self, "rows", 0) + int(rows)


def _forward(gdn, x, conv_state, state, compiled: bool):
    """The layer's verify forward as the generation loop calls it: the output and what the tape lane captures."""

    def body(inputs, conv_in, state_in):
        cache = _Cache([conv_in, state_in])
        out, capture = gdn_capture.gdn_forward_with_capture(
            gdn, inputs, cache=cache, capture_backend="linear_gdn_from_conv_tape"
        )
        return out, capture["conv_states"], capture["conv_out"], capture["g"], capture["tape"], cache[0], cache[1]

    with attention_phase("decode_verify"):
        if not compiled:
            outs = body(x, conv_state, state)
            mx.eval(*outs)
            return outs
        with compiled_step_body():
            outs = mx.compile(body)(x, conv_state, state)
            mx.eval(*outs)
    return outs


def _inputs(gdn, sizes, rows: int, seed: int):
    keys = mx.random.split(mx.random.key(seed), 3)
    x = (mx.random.normal((1, rows, int(gdn.hidden_size)), key=keys[0]) * 2.0).astype(sizes.dtype)
    conv_state = mx.random.normal((1, sizes.keep, sizes.conv_dim), key=keys[1]).astype(sizes.dtype)
    state = mx.random.normal((1, sizes.heads_v, 128, 128), key=keys[2]) * 0.25
    return x, conv_state, state


def test_install_binds_the_layers_and_the_verify_forward_serves_them(model, monkeypatch):
    report = recurrent_rows.install(model)
    assert report["layers"] == 3 and report["declined"] == {} and report["fenced"] == {}
    assert len(report["served"]) == len(recurrent_rows.WIDTHS) * 2 and report["proof_seconds"] > 0
    gdn = _layers(model)[2]
    sizes = recurrent_rows.of_module(gdn)
    for rows in (1, 2, 4, 6):
        for compiled in (True, False):
            ops = _inputs(gdn, sizes, rows, 20 + rows)
            got = _forward(gdn, *ops, compiled)
            monkeypatch.setenv(launch_cuts.ENV, f"a,-{recurrent_rows.CUT}")
            want = _forward(gdn, *ops, compiled)
            monkeypatch.setenv(launch_cuts.ENV, SWITCH_ON)
            assert all(_same(left, right) for left, right in zip(want, got)), (rows, compiled)
    counted = launch_cuts.report()[recurrent_rows.CUT]
    assert counted["proven"] is True and counted["engaged"] == 8 and counted["declined"] == {}
    assert len(recurrent_rows.engagement()["engaged"]) == 8
    # A prefill chunk is not a verify width: the layer's own launches, nothing counted.
    ops = _inputs(gdn, sizes, 9, 5)
    _forward(gdn, *ops, False)
    assert launch_cuts.report()[recurrent_rows.CUT]["engaged"] == 8
    assert launch_cuts.report()[recurrent_rows.CUT]["declined"] == {}
    # A switch that picks another lane for part of the chain: the operator's choice stands, counted once a forward.
    monkeypatch.setenv("MTPLX_FUSE_GDN_NORM_GATE", "1")
    first = _layers(model)[0]
    _forward(first, *_inputs(first, sizes, 2, 6), False)
    assert launch_cuts.report()[recurrent_rows.CUT]["declined"] == {"2 rows: a switch picks another lane for this chain": 1}


def test_the_switch_off_and_unfit_layers_keep_the_layers_own_launches(monkeypatch):
    small = tiny_model(seed=2)  # heads of 64: not this kernel's
    report = recurrent_rows.install(small)
    assert report["layers"] == 0 and list(report["declined"]) == ["3 layer(s)"]
    assert "heads of 64 keys" in report["declined"]["3 layer(s)"]
    fits = tiny_model(seed=4, **HEADS)
    monkeypatch.setenv(launch_cuts.ENV, f"a,-{recurrent_rows.CUT}")
    assert recurrent_rows.install(fits)["declined"] == {"all": "switch off"}
    assert all(getattr(gdn, "_mtplx_recurrent_rows", None) is None for gdn in _layers(fits))


def test_the_registered_cut_is_class_a_and_named_during_product_qualification():
    launch_cuts.load_all()
    assert launch_cuts.CUTS[recurrent_rows.CUT][0] == "A"
    assert recurrent_rows.CUT not in launch_cuts.DEFAULT_ON
    assert "mtplx.kernels.recurrent_rows" in launch_cuts.HOMES
    assert set(recurrent_rows.CONTEXTS) == {COMPILED, EAGER_VERIFY}


@pytest.mark.parametrize("layout", [*recurrent_rows.LAYOUTS, "prepare"])
def test_four_stream_grid_preserves_every_single_stream_capture(model, layout):
    gdn = _layers(model)[0]
    sizes = recurrent_rows.of_module(gdn)
    width = 4
    operands = [recurrent_rows._operands(sizes, width, 31 + stream, 2.0) for stream in range(4)]
    # The convolution arithmetic is held fixed here. The layer's separate
    # construction proof selects the form on the user's pack and GPU.
    form = "fused"
    parts = [recurrent_rows.launch(gdn, sizes, "compiled", layout, form, *op, final_conv=True) for op in operands]
    group = [mx.concatenate(items, axis=0) for items in zip(*operands, strict=True)]
    outputs = recurrent_rows.launch(gdn, sizes, "compiled", layout, form, *group, final_conv=True, streams=4)
    assert all(_same(output, mx.concatenate(want, axis=0)) for output, want in zip(outputs, zip(*parts), strict=True))
