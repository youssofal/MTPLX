"""Real native replays change their expert grid with the selected rows."""
from collections import Counter
from types import SimpleNamespace

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models.switch_layers import QuantizedSwitchLinear
import pytest

from mtplx.engine import runtime
from mtplx.engine.site import compare_outputs
from mtplx.kernels import expert_block
from mtplx.kernels.expert_block import geometry, live_tiles, products, routed, tables, tail
from tests.a3b_tiny_synth import tiny_model


def test_install_prices_the_models_bound_expert_plan(monkeypatch):
    normal = SimpleNamespace(tail=True, routed={"routed_in": "normal"})
    wide = SimpleNamespace(tail=True, routed={"routed_in": "wide"})
    binding = SimpleNamespace(geometry="shape", widths=(1, 2), plans={(2, tables.EAGER): normal},
                              wide={(2, tables.COMPILED): wide})
    layer = SimpleNamespace(**{expert_block._ATTR: binding})
    monkeypatch.setattr(live_tiles.launch_cuts, "serves", lambda cut: True)
    monkeypatch.setattr(live_tiles, "_choice", lambda *args: 2)
    live_tiles.install([layer], proofs=None)
    assert binding.live_tiles == {
        (2, tables.EAGER): (2, (("routed_in", "normal"),)),
        (2, tables.COMPILED): (2, (("routed_in", "wide"),)),
    }


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("mixed", [False, True], ids=["uniform", "mixed"])
def test_selected_expert_tiles_and_projected_rows_match_for_changing_routes(dtype, mixed):
    if not runtime.available() or not getattr(runtime.native_module(), "SUPPORTS_INDIRECT_DISPATCH", False):
        pytest.skip("requires native indirect Metal dispatch")
    engine = runtime.Engine()
    model = tiny_model()
    model.set_dtype(dtype)
    block = model.language_model.model.layers[0].mlp
    g = geometry.of_block(block)
    if mixed:
        original = g.proof_shape()
        for name, bits, group in (("gate_proj", 5, 32), ("up_proj", 8, 64), ("down_proj", 6, 32)):
            linear = getattr(block.switch_mlp, name)
            other = QuantizedSwitchLinear(linear.input_dims, linear.output_dims, linear.num_experts,
                                          bias=False, group_size=group, bits=bits)
            other.set_dtype(dtype)
            setattr(block.switch_mlp, name, other)
            g = geometry.of_block(block)
            assert g.proof_shape() != original
            original = g.proof_shape()
    rows, tile = 4, 2
    plan, reasons = expert_block.prove(block, g, rows, tables.EAGER, 7416)
    assert plan and plan.routed and plan.tail, reasons
    pins = [value for _, value in tree_flatten(block.parameters())] + [tables.activation(dtype)]
    x = mx.random.normal((rows, g.hidden), key=mx.random.key(31)).astype(dtype)
    inputs = tail._cases(g, rows, 819)
    mx.eval(pins, x, inputs)
    engine.pin(pins)

    def candidate(x, logits):
        return live_tiles.launch(block, g, plan.routed, x, logits, tile)

    program, _ = engine.record_function(candidate, [x, inputs[0]], name="live experts")
    assert sum(step.indirect_grid is not None for step in program.ir.steps) == 1
    for logits in inputs:
        ids, scores, gates = tail.launch(g, logits)
        reference = [ids, scores, gates, *routed.launch(block, g, plan.routed, x, ids)]
        found = engine.run(program, [x, logits])
        assert compare_outputs(found, reference) is None
        router, threads = live_tiles._router(rows, g.experts, g.top_k, tile, products.blocks(g.inter), g.norm_topk)
        count = rows * g.top_k
        _, _, _, _, dims = router(
            inputs=[logits], template=[("T", dtype)], grid=(threads, 1, 1), threadgroup=(threads, 1, 1),
            output_shapes=[(rows, g.top_k), (rows, g.top_k), (rows, g.experts), (count, tile), (3,)],
            output_dtypes=[mx.uint32, dtype, dtype, mx.uint32, mx.uint32],
        )
        uses = Counter(ids.reshape(-1).tolist())
        assert dims.tolist() == [products.blocks(g.inter), sum((n + tile - 1) // tile for n in uses.values()), 1]
