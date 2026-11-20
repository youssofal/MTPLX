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


def test_eighth_row_uses_the_checked_products_and_respects_the_kill_switch(monkeypatch):
    from types import SimpleNamespace
    from mtplx.attention_context import attention_phase
    from mtplx.gdn_capture import _gdn_input_projections
    from mtplx.kernels import launch_cuts
    from mtplx.kernels.first_use import ProofCache

    gdn = SimpleNamespace()
    for name, size in zip(projections.NAMES, (256, 128, 32, 32)):
        layer = nn.QuantizedLinear.from_linear(nn.Linear(512, size, bias=False), group_size=64, bits=4)
        layer.set_dtype(mx.bfloat16)
        setattr(gdn, "in_proj_" + name, layer)
    monkeypatch.setenv(launch_cuts.ENV, "a,+verify_recurrent_widths")
    projections.install_wide([SimpleNamespace(linear_attn=gdn)], ProofCache(None, None))
    x = mx.random.normal((1, 8, 512), key=mx.random.key(507)).astype(mx.bfloat16)
    with attention_phase("decode_verify"):
        chosen = _gdn_input_projections(gdn, x)
        assert all(products.same(a, b(x)) for a, b in zip(chosen, projections.modules(gdn), strict=True))
        monkeypatch.setenv(launch_cuts.ENV, "a,-verify_recurrent_widths")
        assert projections.project(gdn._mtplx_wide_recurrent_inputs[8], x) is None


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
