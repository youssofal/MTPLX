from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from mtplx.kernels import recurrent_projections as projections
from mtplx.kernels.expert_block import products, tables
from mtplx.kernels.expert_block.geometry import dense_product


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [1, 4, 7, 8])
@pytest.mark.parametrize("context", ["compiled", "eager"])
def test_one_dispatch_writes_each_projections_original_rows(rows, context, dtype):
    matrices = tuple(
        nn.QuantizedLinear.from_linear(nn.Linear(512, size, bias=False), group_size=64, bits=4)
        for size in (256, 128, 32, 32)
    )
    for layer in matrices:
        layer.scales = layer.scales.astype(dtype)
        layer.biases = layer.biases.astype(dtype)
    shapes = tuple(dense_product(layer, name) for layer, name in zip(matrices, projections.NAMES))
    forms, reason = projections._prove(matrices, shapes, rows, context)
    assert reason is None
    assert forms is not None
    x = mx.random.normal((1, rows, 512), key=mx.random.key(147)).astype(dtype)
    expected = tables.run(context, lambda value: tuple(layer(value) for layer in matrices), x)
    actual = tables.run(context, lambda value: projections._launch(matrices, shapes, forms, value), x)
    assert all(products.same(old, new) for old, new in zip(expected, actual))


def test_reinstall_uses_the_dense_endpoint_proofs_and_discards_an_ineligible_binding(tmp_path, monkeypatch):
    from mtplx.kernels import launch_cuts
    from mtplx.kernels.first_use import ProofCache

    monkeypatch.setenv(launch_cuts.ENV, "a,-decode_widths")
    rec = SimpleNamespace(conv_width=256, value_width=128, value_heads=32)
    geometry = SimpleNamespace(width=512, mlp_width=768, recurrent_layers=(0, 1), recurrent=rec)
    layers = []
    for _ in geometry.recurrent_layers:
        gdn = SimpleNamespace()
        for name, outputs, bits in zip(projections.NAMES, (256, 128, 32, 32), (4, 6, 8, 5)):
            linear = nn.Linear(geometry.width, outputs, bias=False)
            linear.weight = linear.weight.astype(mx.bfloat16)
            matrix = nn.QuantizedLinear.from_linear(linear, group_size=64, bits=bits)
            setattr(gdn, "in_proj_" + name, matrix)
        layers.append(SimpleNamespace(is_linear=True, linear_attn=gdn))
    model = SimpleNamespace(layers=layers)
    for checks, hits in ((2, 0), (0, 2)):
        cache = ProofCache("fixture weights", tmp_path)
        report = projections.install(model, geometry, cache)
        assert report["layers"] == 2 and not report["declined"]
        assert (cache.checks, cache.hits) == (checks, hits)
    layers[0].linear_attn.in_proj_a = nn.Linear(512, 32, bias=False)
    report = projections.install(model, geometry, cache)
    assert "recurrent layer 0" in report["declined"]
    assert layers[0].linear_attn._mtplx_recurrent_inputs is None


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_four_members_keep_the_proved_width_for_mixed_input_projections(dtype):
    matrices = tuple(
        nn.QuantizedLinear.from_linear(nn.Linear(512, size, bias=False), group_size=64, bits=bits)
        for size, bits in ((256, 6), (128, 4), (32, 8), (32, 6))
    )
    for matrix in matrices:
        matrix.set_dtype(dtype)
    shapes = tuple(dense_product(m, name) for m, name in zip(matrices, projections.NAMES, strict=True))
    forms, reason = projections._prove(matrices, shapes, 4, "compiled")
    assert reason is None
    x = mx.random.normal((1, 16, 512), key=mx.random.key(149)).astype(dtype)
    solo = mx.compile(lambda rows: tuple(matrix(rows) for matrix in matrices))
    expected = [mx.concatenate(cols, axis=1) for cols in zip(*(solo(chunk) for chunk in mx.split(x, 4, axis=1)))]
    actual = projections._launch(matrices, shapes, forms, x, rows_per_stream=4)
    assert all(products.same(a, b) for a, b in zip(actual, expected, strict=True))


@pytest.mark.parametrize("dual", [False, True])
def test_three_saved_encodes_are_structural_on_both_die_layouts(monkeypatch, dual):
    from mtplx import nax_detect
    from mtplx.kernels.first_use import ProofCache

    matrices = {
        "in_proj_" + name: nn.QuantizedLinear.from_linear(nn.Linear(512, size, bias=False), bits=4)
        for name, size in zip(projections.NAMES, (256, 128, 32, 32))
    }
    for matrix in matrices.values():
        matrix.set_dtype(mx.float16)
    layer = SimpleNamespace(is_linear=True, linear_attn=SimpleNamespace(**matrices))
    heads = SimpleNamespace(conv_width=256, value_width=128, value_heads=32)
    geometry = SimpleNamespace(width=512, recurrent_layers=(0,), recurrent=heads)
    monkeypatch.setattr(nax_detect, "dual_die_gpu", lambda: dual)
    monkeypatch.setattr(projections, "WIDTHS", (4,))
    from mtplx.kernels import first_use
    monkeypatch.setattr(first_use, "gpu_minima", lambda *args: pytest.fail("unexpected GPU-only price"))
    proofs = ProofCache(None, None)
    report = projections.install(SimpleNamespace(layers=[layer]), geometry, proofs)
    assert report["layers"] == 1, report
    assert proofs.race_report(projections.CUT) == []


def test_dense_fp16_declines_a_slower_join_at_the_measured_width(monkeypatch):
    from mtplx.kernels import first_use, launch_cuts

    matrices = {}
    for name, size in zip(projections.NAMES, (256, 128, 32, 32)):
        linear = nn.Linear(512, size, bias=False)
        linear.set_dtype(mx.float16)
        matrices["in_proj_" + name] = nn.QuantizedLinear.from_linear(linear, bits=6, group_size=64)
    gdn = SimpleNamespace(**matrices)
    layer = SimpleNamespace(is_linear=True, linear_attn=gdn)
    geometry = SimpleNamespace(width=512, mlp_width=768, recurrent_layers=(0,),
                               recurrent=SimpleNamespace(conv_width=256, value_width=128, value_heads=32))
    monkeypatch.setenv(launch_cuts.ENV, "a,-decode_widths")
    monkeypatch.setattr(first_use, "gpu_minima", lambda *args, **kwargs: (100, 120))
    proofs = first_use.ProofCache(None, None)
    report = projections.install(SimpleNamespace(layers=[layer]), geometry, proofs)
    assert report["layers"] == 0 and gdn._mtplx_recurrent_inputs is None
    assert report["gate_pairs"] == []
    assert "loss" in report["declined"]["4 rows, compiled"]
    assert len(proofs.race_report(projections.CUT)) == 2


@pytest.mark.parametrize("only_gates", [False, True])
def test_one_changed_projection_and_one_unserved_layer_leave_the_other_binding_live(monkeypatch, only_gates):
    from mtplx.attention_context import attention_phase
    from mtplx.kernels import launch_cuts
    from mtplx.kernels.first_use import Mismatch, ProofCache

    sizes = (256, 128, 32, 32)

    def lane():
        return SimpleNamespace(**{
            "in_proj_" + name: nn.QuantizedLinear.from_linear(nn.Linear(512, size, bias=False), bits=4)
            for name, size in zip(projections.NAMES, sizes)
        })

    first, custom = lane(), lane()
    for owner in (first, custom):
        for matrix in projections.modules(owner):
            matrix.set_dtype(mx.float16)
    custom.in_proj_a = nn.Linear(512, 32)
    heads = SimpleNamespace(conv_width=256, value_width=128, value_heads=32)
    geometry = SimpleNamespace(width=512, recurrent_layers=(0, 1), recurrent=heads)
    layers = [SimpleNamespace(is_linear=True, linear_attn=layer) for layer in (first, custom)]
    monkeypatch.setattr(projections, "WIDTHS", (8,))
    if only_gates:
        check = projections._select
        def refuse_large(layers, shapes, rows, context, proofs):
            if len(shapes) == 4:
                return None, Mismatch("the large tiled product differs")
            return check(layers, shapes, rows, context, proofs)
        monkeypatch.setattr(projections, "_select", refuse_large)
    report = projections.install(SimpleNamespace(layers=layers), geometry, ProofCache(None, None))
    assert report["layers"] == 1 and "custom forward" in report["declined"]["recurrent layer 1"]
    bound = first._mtplx_recurrent_inputs
    x = mx.ones((1, 8, 512), mx.float16)
    with attention_phase("decode_verify"):
        got = projections.project(bound, x, layer=first)
        assert all(products.same(matrix(x), y) for matrix, y in zip(projections.modules(first), got))
        assert bool(report["gate_pairs"]) == only_gates
        if only_gates:
            assert launch_cuts.report()[projections.CUT]["declined"]["four-product form unavailable, grouped the two gates"]
        first.in_proj_b = custom.in_proj_b
        assert projections.project(bound, x, layer=first) is None
    assert launch_cuts.report()[projections.CUT]["declined"]["a recurrent projection changed after its bit check"] >= 1


def test_shared_projection_proof_retries_a_metal_allocation_failure_on_next_boot(monkeypatch, tmp_path):
    from mtplx.kernels import parallel_projections as shared
    from mtplx.kernels.first_use import ProofCache

    mats = tuple(nn.QuantizedLinear.from_linear(nn.Linear(512, size, bias=False), bits=4)
                 for size in (256, 128, 32, 32))
    for matrix in mats:
        matrix.set_dtype(mx.float16)
    shapes = tuple(dense_product(m, name) for m, name in zip(mats, projections.NAMES))

    def select():
        return shared.select(mats, mats, shapes, 4, "eager", ProofCache("test GPU", tmp_path),
                             cut=projections.CUT, names=projections.NAMES, kind="recurrent_inputs")

    with monkeypatch.context() as patch:
        def unavailable(*args, **kwargs):
            raise RuntimeError("metal::malloc")
        patch.setattr(shared, "launch", unavailable)
        forms, reason = select()
    assert forms is None and "metal::malloc" in reason
    forms, reason = select()
    assert reason is None and len(forms) == len(mats)


def test_the_eighth_row_uses_the_same_checked_products_and_kill_switch(monkeypatch):
    from types import SimpleNamespace
    from mtplx.attention_context import attention_phase
    from mtplx.gdn_capture import _gdn_input_projections
    from mtplx.kernels import launch_cuts
    from mtplx.kernels.first_use import ProofCache

    monkeypatch.setenv(launch_cuts.ENV, "a,+recurrent_projections")
    gdn = SimpleNamespace()
    for name, size in zip(projections.NAMES, (256, 128, 32, 32)):
        layer = nn.QuantizedLinear.from_linear(nn.Linear(512, size, bias=False), group_size=64, bits=4)
        layer.set_dtype(mx.bfloat16)
        setattr(gdn, "in_proj_" + name, layer)
    model = SimpleNamespace(layers=[SimpleNamespace(is_linear=True, linear_attn=gdn)])
    geometry = SimpleNamespace(width=512, recurrent_layers=(0,),
                               recurrent=SimpleNamespace(conv_width=256, value_width=128, value_heads=32))
    proofs = ProofCache(None, None)
    assert projections.install(model, geometry, proofs)["layers"] == 1
    assert proofs.race_report(projections.CUT) == []
    x = mx.random.normal((1, 8, 512), key=mx.random.key(507)).astype(mx.bfloat16)
    with attention_phase("decode_verify"):
        chosen = _gdn_input_projections(gdn, x)
        assert all(products.same(a, b(x)) for a, b in zip(chosen, projections.modules(gdn), strict=True))
        monkeypatch.setenv(launch_cuts.ENV, "a,-recurrent_projections")
        assert projections.project(gdn._mtplx_recurrent_inputs, x) is None


@pytest.mark.parametrize("only_gates", [False, True])
def test_replaced_products_and_an_ineligible_layer_cannot_reuse_old_bindings(monkeypatch, only_gates):
    from types import SimpleNamespace
    from mtplx.attention_context import attention_phase
    from mtplx.gdn_capture import _gdn_input_projections
    from mtplx.kernels import launch_cuts
    from mtplx.kernels.first_use import Mismatch, ProofCache

    def layer():
        owner = SimpleNamespace()
        for name, size in zip(projections.NAMES, (256, 128, 32, 32)):
            matrix = nn.QuantizedLinear(512, size, bias=False, bits=4)
            matrix.set_dtype(mx.float16)
            setattr(owner, "in_proj_" + name, matrix)
        return SimpleNamespace(is_linear=True, linear_attn=owner)

    first, other = layer(), layer()
    model = SimpleNamespace(layers=(first, other))
    geometry = SimpleNamespace(width=512, recurrent_layers=(0, 1),
                               recurrent=SimpleNamespace(conv_width=256, value_width=128, value_heads=32))
    monkeypatch.setenv(launch_cuts.ENV, "a,+recurrent_projections")
    monkeypatch.setattr(projections, "WIDTHS", (8,))
    if only_gates:
        original = projections._select
        def refuse_large(group, shapes, rows, context, proofs):
            if len(shapes) == len(projections.NAMES):
                return None, Mismatch("the large tiled product differs")
            return original(group, shapes, rows, context, proofs)
        monkeypatch.setattr(projections, "_select", refuse_large)
    proofs = ProofCache(None, None)
    report = projections.install(model, geometry, proofs)
    assert report["layers"] == 2 and bool(report["gate_pairs"]) == only_gates
    other.linear_attn.in_proj_b = nn.Linear(512, 32, bias=False)
    other.linear_attn.in_proj_b.set_dtype(mx.float16)
    with attention_phase("decode_verify"):
        x = mx.ones((1, 8, 512), mx.float16)
        actual = _gdn_input_projections(first.linear_attn, x)
        assert all(products.same(a, m(x)) for a, m in zip(actual, projections.modules(first.linear_attn)))
        if only_gates:
            assert launch_cuts.report()[projections.CUT]["declined"]["four-product form unavailable, grouped the two gates"]
        old = launch_cuts.report()[projections.CUT]["declined"].get("a recurrent projection changed after its bit check", 0)
        actual = _gdn_input_projections(other.linear_attn, x)
        assert all(products.same(a, m(x)) for a, m in zip(actual, projections.modules(other.linear_attn)))
        assert launch_cuts.report()[projections.CUT]["declined"]["a recurrent projection changed after its bit check"] == old + 1
    report = projections.install(model, geometry, proofs)
    assert report["layers"] == 1 and "custom forward" in report["declined"]["recurrent layer 1"]
    assert first.linear_attn._mtplx_recurrent_inputs and other.linear_attn._mtplx_recurrent_inputs is None
