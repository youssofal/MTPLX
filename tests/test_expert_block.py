"""The routed expert block in four launches (launch cut ``expert_block``, class A).

On random blocks of the model library's own class: every stage gives the bits
of the library launches it replaces, the whole block gives the stock block's
bits at one to six rows, eager and traced into a compiled graph, for 4-bit and
6-bit experts, both element types, and shapes where the library picks each of
its product forms.  A product run through the wrong library form is caught, a
tie in the router is broken the library's way, and a layer that is not bound,
or a width that is not proven, runs the stock block.
"""

from __future__ import annotations

import json
import os

import mlx.core as mx
import pytest

from mtplx.attention_context import attention_phase
from mtplx.compile_state import compiled_step_body
from mtplx.kernels import expert_block, launch_cuts, library_source
from mtplx.kernels.expert_block import ending, front, geometry, products, routed, routing, tables, tail
from tests.expert_block_synth import Layer, make_block, make_model

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="the kernels are Metal kernels")

#: (name, block arguments): the 35B's packings at a reduced size, then shapes
#: that take the library's other forms.
SHAPES = {
    "speed": dict(hidden=1024, experts=64, top_k=8, inter=512, bits=4),
    "balance": dict(hidden=1024, experts=64, top_k=8, inter=512, bits=6),
    "float16": dict(hidden=1024, experts=32, top_k=8, inter=512, bits=4, dtype=mx.float16),
    # 640 inputs are not whole blocks: the guarded one-vector form, and ten experts a row.
    "ten": dict(hidden=1280, experts=48, top_k=10, inter=640, bits=4, group=32),
    "unnormalised": dict(hidden=512, experts=32, top_k=4, inter=256, shared_inter=128, bits=8, norm_topk=False),
}
#: Stages a shape may leave to the library on some GPUs.  The library can run an 8-bit gathered product on a
#: tiled matrix kernel, which is none of its three one-vector forms (seen on the M5 Max: the routed down product
#: of the 8-bit shape).  That stage then keeps the library's launches, counted, and the block still has to give
#: the stock bits.  The sharp rows found a second case: the one-row 8-bit router of 1,280 inputs in groups of 32
#: (the top-10 shape) gives the library's bits in none of the three forms, so that shape's front stays the
#: library's at one row; which kernel the library runs there is not known yet.  Neither case is a shape of a
#: pack MTPLX ships: the 35B's sizes settle on four kernels at every width (the lane's real-size proof).
LIBRARY_MAY_KEEP = {"unnormalised": {"ending"}, "ten": {"front"}}


@pytest.fixture(autouse=True)
def _switch(monkeypatch):
    monkeypatch.setenv(launch_cuts.ENV, f"a,+{expert_block.CUT}")
    launch_cuts.reset_for_tests()
    expert_block.reset_state()
    yield
    launch_cuts.reset_for_tests()
    expert_block.reset_state()


@pytest.fixture(scope="module", params=sorted(SHAPES))
def shaped(request):
    block = make_block(**SHAPES[request.param], seed=3)
    return request.param, block, geometry.of_block(block)


def test_the_installed_library_text_is_readable():
    templates, why = library_source.products()
    assert why is None and templates.wide
    for needle in ("qmv_fast_impl", "qmv_impl", "qmv_wide_impl"):
        assert needle in templates.text
    softmax, why = library_source.softmax_row()
    assert why is None and softmax.reads >= 1 and "simd_sum" in softmax.body


def test_tables_are_the_stock_activations(shaped):
    _name, _block, g = shaped
    assert tables.check(g.dtype) is None


@pytest.mark.parametrize("context", tables.CONTEXTS)
def test_every_width_is_four_kernels_and_the_stock_bits(shaped, context):
    name, block, g = shaped
    for rows in expert_block.widths(g):
        plan, notes = expert_block.prove(block, g, rows, context, 500 + rows)
        assert plan is not None and set(notes) <= LIBRARY_MAY_KEEP.get(name, set()), (name, rows, context, notes)
        assert sorted(plan.library_stages()) == sorted(notes) and plan.kernels == 4 - len(notes)
        for seed in (1, 2, 3):
            h, x = expert_block._operands(g, rows, seed)
            want = tables.run(context, lambda a, b: a + block(b), h, x)
            got = tables.run(context, lambda a, b: expert_block.forward(block, g, plan, context, a, b), h, x)
            assert products.same(want, got), (name, rows, context, seed)


def test_widths_stop_where_the_model_library_sorts_its_gathers():
    g = geometry.of_block(make_block(**SHAPES["ten"]))
    assert expert_block.widths(g) == (1, 2, 3, 4, 5, 6)
    wide_k = geometry.of_block(make_block(hidden=512, experts=32, top_k=16, inter=256, bits=4))
    assert expert_block.widths(wide_k) == (1, 2, 3)


def test_wide_verify_matches_the_stock_block_across_the_gather_sort_boundary(monkeypatch):
    from mtplx.kernels.first_use import ProofCache

    monkeypatch.setenv(launch_cuts.ENV, "a,+verify_expert_widths")
    monkeypatch.setattr(expert_block, "gpu_minima", lambda *args, **kwargs: (200, 100))
    block = make_block(**SHAPES["speed"], seed=41)
    model = make_model([block])
    layer = model.language_model.model.layers[0]
    assert expert_block.install(model)["layers"] == 1
    expert_block.install_wide([layer], ProofCache(None, None))
    g = geometry.of_block(block)
    for rows in (7, 8):
        h, x = expert_block._operands(g, rows, 39 + rows)
        with attention_phase("decode_verify"):
            actual = expert_block.layer_output(layer, h, x)
            expected = h + expert_block.stock(block, x)
        assert products.same(actual, expected)
        assert (rows, tables.EAGER) in getattr(layer, expert_block._ATTR).wide


def test_the_search_moves_a_product_whose_rows_differ_to_its_next_form(monkeypatch):
    """A product reported wrong moves to its next library form; one with no form left ends the search."""

    monkeypatch.setattr(products, "_SETTLED", {})
    product = geometry.Product(4096, 192, geometry.Packing(64, 8))
    tried = []

    def attempt(forms):
        tried.append(forms["made_up"])
        return [] if forms["made_up"] == products.PLAIN else ["made_up"]

    forms, why = products.settle({"made_up": (product, 4)}, attempt)
    assert forms == {"made_up": products.PLAIN} and why is None
    assert tried == [products.WIDE, products.FAST, products.PLAIN]
    # What it settled on is tried first the next time.
    assert products.candidates(product, 4)[0] == products.PLAIN
    forms, why = products.settle({"made_up": (product, 1)}, lambda forms: ["made_up"])
    assert forms is None and why == "no library form gives the bits of made_up"

    def broken(forms):
        raise RuntimeError("does not build")

    assert products.settle({"made_up": (product, 1)}, broken) == (None, "RuntimeError: does not build")


def test_a_product_in_a_form_that_sums_in_another_order_is_caught_on_sharp_rows():
    """The proof has teeth.  Four rows of the router: the library streams them over one decode of the weights;
    the one-vector form run row by row sums in another order.  On sharp rows the two part ways."""

    block = make_block(**SHAPES["speed"], seed=5)
    g = geometry.of_block(block)
    forms, why = front.prove(block, g, 4, tables.EAGER, 12)
    assert why is None and forms["router"] == products.WIDE
    per_row = dict(forms, router=products.FAST)
    caught, cases = 0, 8
    for n in range(cases):
        x = products.sharp_rows(geometry.pack(block.gate), g.router, g.dtype, 4, 300 + n)
        want = front.library(block, g, x)[0]
        assert products.same(want, front.launch(block, g, forms, x)[0]), n
        caught += not products.same(want, front.launch(block, g, per_row, x)[0])
    print(f"sharp rows caught the other form in {caught} of {cases} cases")
    assert caught >= cases - 1, caught
    # The codes a sharp row is built from are the pack's own: pairs of equal codes in one group.
    row_codes = products.codes(geometry.pack(block.gate), g.router, 0)
    assert len(row_codes) == g.router.inputs and 0 <= min(row_codes) and max(row_codes) < 2**g.router.packing.bits
    assert products.sharp([0, 1, 2, 3], 4, g.dtype, 1) is None  # no two equal codes: no sharp row
    assert products.sharp_cases(1) == 4 and products.sharp_cases(2) == 2 and products.sharp_cases(6) == 1


def test_ties_in_the_router_go_to_the_higher_index():
    g = geometry.of_block(make_block(**SHAPES["speed"]))
    level = mx.zeros((3, g.experts), dtype=g.dtype)
    ids, scores, _gates = tail.launch(g, level)
    want_ids, want_scores, _ = tail.library(g, level)
    assert products.same(ids, want_ids) and products.same(scores, want_scores)
    assert ids[0].tolist() == list(range(g.experts - g.top_k, g.experts))
    for context in tables.CONTEXTS:
        for rows in (1, 4):
            assert tail.prove(g, rows, context, 40 + rows) is None


def test_rows_that_share_experts_give_the_library_bits():
    """Rows that route to the same experts, in other slots: each pair reads its own expert."""

    block = make_block(**SHAPES["speed"], seed=11)
    g = geometry.of_block(block)
    forms, why = routed.prove(block, g, 4, tables.EAGER, 5)
    assert why is None
    x, ids = routed._cases(g, 4, 6)[1]
    assert len(set(ids.flatten().tolist())) < 4 * g.top_k  # the rows do share experts
    want = routed.library(block, g, x, ids)
    got = routed.launch(block, g, forms, x, ids)
    assert all(products.same(left, right) for left, right in zip(want, got))


def test_stages_take_each_others_outputs():
    """A plan with some stages left to the library still gives the stock block."""

    block = make_block(**SHAPES["balance"], seed=7)
    g = geometry.of_block(block)
    full, notes = expert_block.prove(block, g, 3, tables.COMPILED, 70)
    assert full is not None and notes == {}
    h, x = expert_block._operands(g, 3, 9)
    want = tables.run(tables.COMPILED, lambda a, b: a + block(b), h, x)
    for kept in ("front", "tail", "routed", "ending"):
        mixed = expert_block.Plan(full.front, full.tail, full.routed, full.ending)
        setattr(mixed, kept, False if kept == "tail" else None)
        got = tables.run(tables.COMPILED, lambda a, b: expert_block.forward(block, g, mixed, tables.COMPILED, a, b), h, x)
        assert products.same(want, got), kept


def test_blocks_the_kernels_cannot_read():
    block = make_block(**SHAPES["speed"])
    assert geometry.of_block(block).describe().startswith("1024 wide, 64 experts, top 8")
    with pytest.raises(geometry.NotRouted):
        geometry.of_block(block.shared_expert)  # a dense MLP
    plain_router = make_block(**SHAPES["speed"])
    from mlx import nn

    plain_router.gate = nn.Linear(1024, 64, bias=False)
    with pytest.raises(geometry.Unfit, match="router is not a quantized pack"):
        geometry.of_block(plain_router)
    biased = make_block(**SHAPES["speed"])
    biased.shared_expert.down_proj.bias = mx.zeros((1024,), dtype=mx.bfloat16)
    with pytest.raises(geometry.Unfit, match="has a bias"):
        geometry.of_block(biased)


def _layer_end(layer, h, x, compiled: bool, phase: str = "decode_verify"):
    """The end of a layer as the verify forward calls it: traced in a compiled step, or eager in a decode phase."""

    def body(a, b):
        return expert_block.layer_output(layer, a, b)

    with attention_phase(phase):
        if not compiled:
            out = body(h, x)
            mx.eval(out)
            return out
        with compiled_step_body():
            out = mx.compile(body)(h, x)
            mx.eval(out)
    return out


def _stock_end(block, h, x, compiled: bool):
    return tables.run(tables.COMPILED if compiled else tables.EAGER, lambda a, b: a + expert_block.stock(block, b), h, x)


def test_install_binds_layers_and_the_hook_serves_them(monkeypatch):
    blocks = [make_block(**SHAPES["speed"], seed=s) for s in (1, 2)]
    model = make_model(blocks)
    report = expert_block.install(model)
    assert report["layers"] == 2 and report["declined"] == {} and report["library"] == {}
    assert set(report["served"].values()) == {4} and len(report["served"]) == 12
    g = geometry.of_block(blocks[0])
    for layer, block in zip(model.language_model.model.layers, blocks):
        for rows in (1, 2, 4, 6):
            for compiled in (True, False):
                h, x = expert_block._operands(g, rows, 30 + rows)
                assert products.same(_stock_end(block, h, x, compiled), _layer_end(layer, h, x, compiled))
    counted = launch_cuts.report()[expert_block.CUT]
    assert counted["proven"] is True and counted["engaged"] == 16 and counted["declined"] == {}
    assert len(expert_block.engagement()["engaged"]) == 8
    # A prefill chunk is not a verify width: the stock block, nothing counted.
    h, x = expert_block._operands(g, 9, 5)
    layer = model.language_model.model.layers[0]
    assert products.same(_stock_end(blocks[0], h, x, False), _layer_end(layer, h, x, False, phase="prefill"))
    assert launch_cuts.report()[expert_block.CUT]["engaged"] == 16
    assert launch_cuts.report()[expert_block.CUT]["declined"] == {}
    # A prompt's last rows (the prefill phase) are not a decode forward: the stock block, nothing counted.
    h, x = expert_block._operands(g, 3, 6)
    pairs = list(zip(model.language_model.model.layers, blocks))
    for layer, block in pairs:
        assert products.same(_stock_end(block, h, x, False), _layer_end(layer, h, x, False, phase="prefill"))
    assert launch_cuts.report()[expert_block.CUT]["declined"] == {}
    # Any other phase: the stock block, counted once a forward and not once a layer.
    for layer, block in pairs:
        assert products.same(_stock_end(block, h, x, False), _layer_end(layer, h, x, False, phase="postcommit"))
    counted = launch_cuts.report()[expert_block.CUT]
    assert counted["declined"] == {"3 rows: a forward outside the decode phases (postcommit)": 1}
    assert counted["engaged"] == 16
    assert report["proof_seconds"] > 0
    # A width that kept the stock block at model build: counted once a forward as well.
    monkeypatch.delitem(layer._mtplx_expert_block.plans, (5, tables.EAGER))
    h, x = expert_block._operands(g, 5, 4)
    for layer, block in pairs:
        assert products.same(_stock_end(block, h, x, False), _layer_end(layer, h, x, False))
    assert launch_cuts.report()[expert_block.CUT]["declined"]["5 rows, eager: not proven at model build"] == 1


def test_a_block_another_lane_reclassed_after_the_proof_is_left_to_it():
    block = make_block(**SHAPES["speed"], seed=5)
    model = make_model([block])
    assert expert_block.install(model)["layers"] == 1
    block.__class__ = type("Owned", (type(block),), {})
    g = geometry.of_block(block)
    h, x = expert_block._operands(g, 2, 12)
    layer = model.language_model.model.layers[0]
    assert products.same(_stock_end(block, h, x, False), _layer_end(layer, h, x, False))
    counted = launch_cuts.report()[expert_block.CUT]
    assert counted["engaged"] == 0
    assert counted["declined"] == {"2 rows: the block's class changed after the proof (Owned)": 1}


def test_a_block_class_of_another_model_family_is_left_to_its_own_lanes():
    """The cut binds the model library's block classes: elsewhere it has no real-pack row."""

    block = make_block(**SHAPES["speed"], seed=6)
    block.__class__ = type("FamilyBlock", (type(block),), {"__module__": "mtplx.models.some_family"})
    model = make_model([block])
    report = expert_block.install(model)
    assert report["layers"] == 0 and report["served"] == {} and report["declined"] == {}
    assert report["fenced"] == {
        "1 layer(s)": "the block's class is mtplx.models.some_family.FamilyBlock: that family's own lanes serve it"
    }
    assert type(block).__name__ == "FamilyBlock"
    assert getattr(model.language_model.model.layers[0], "_mtplx_expert_block", None) is None
    assert launch_cuts.report()[expert_block.CUT]["declined"] == {}


def _combine_calls() -> int:
    """Prefill-phase forwards that reached the prefill combine's block, whichever tail it then ran."""

    from mtplx import moe_prefill_combine

    counted = moe_prefill_combine.stats()
    return counted["combined_forwards"] + counted["stock_forwards"] + counted["check_failures"]


def test_the_prefill_combine_keeps_the_prefill_and_the_lane_the_decode_rows(monkeypatch):
    """Both on, in the loader's order (the combine first): the lane binds the combine's block, a prefill chunk
    runs the combine's forward, a decode forward runs the four kernels, and both give the library block's bits.
    Installed the other way round the combine skipped every block the lane had taken."""

    from mtplx import moe_prefill_combine

    monkeypatch.delenv(moe_prefill_combine.ENV, raising=False)
    blocks = [make_block(**SHAPES["speed"], seed=s) for s in (11, 12)]
    library = type(blocks[0])
    for block in blocks:
        assert moe_prefill_combine.install(block)["installed"] == 1
        assert type(block).__module__ == "mtplx.moe_prefill_combine"
    model = make_model(blocks)
    report = expert_block.install(model)
    assert report["layers"] == 2 and report["fenced"] == {} and report["declined"] == {} and report["library"] == {}
    assert set(report["served"].values()) == {4} and len(report["served"]) == 12
    g = geometry.of_block(blocks[0])
    reached, engaged = _combine_calls(), launch_cuts.report()[expert_block.CUT]["engaged"]
    for layer, block in zip(model.language_model.model.layers, blocks):
        # a prefill chunk of 16 rows (128 routed pairs: the expert-sorted path) goes to the combine's forward
        h, x = expert_block._operands(g, 16, 41)
        want = tables.run(tables.EAGER, lambda a, b: a + library.__call__(block, b), h, x)
        assert products.same(want, _layer_end(layer, h, x, False, phase="prefill"))
        # a decode forward of two rows goes to the four kernels
        h, x = expert_block._operands(g, 2, 42)
        want = tables.run(tables.EAGER, lambda a, b: a + library.__call__(block, b), h, x)
        assert products.same(want, _layer_end(layer, h, x, False))
    print(f"prefill combine after two chunks: {moe_prefill_combine.stats()}")
    assert _combine_calls() == reached + 2
    assert launch_cuts.report()[expert_block.CUT]["engaged"] == engaged + 2
    assert launch_cuts.report()[expert_block.CUT]["declined"] == {}
    # Unbinding gives the combine's class back, not the library's.
    for layer in model.language_model.model.layers:
        expert_block._unbind(layer)
    assert all(type(block).__module__ == "mtplx.moe_prefill_combine" for block in blocks)


def test_other_callers_reach_the_lane_through_the_block():
    """Plain decode runs the model library's own layer, which calls the block and adds the residual itself."""

    block = make_block(**SHAPES["balance"], seed=9)
    model = make_model([block])
    assert expert_block.install(model)["layers"] == 1
    assert type(block).__name__ == "Qwen3NextSparseMoeBlock" and type(block) is not type(make_block(**SHAPES["speed"]))
    g = geometry.of_block(block)
    for rows in (1, 3):
        _h, x = expert_block._operands(g, rows, 60 + rows)
        want = tables.run(tables.EAGER, lambda a: expert_block.stock(block, a), x)
        with attention_phase("ar_decode"):
            got = block(x)
            mx.eval(got)
        assert products.same(want, got)
    assert launch_cuts.report()[expert_block.CUT]["engaged"] == 2
    # Outside the decode phases the lane cannot tell how the library lowers the gate: the stock block, counted.
    _h, x = expert_block._operands(g, 2, 7)
    got = block(x)
    mx.eval(got)
    assert products.same(tables.run(tables.EAGER, lambda a: expert_block.stock(block, a), x), got)
    counted = launch_cuts.report()[expert_block.CUT]
    assert counted["engaged"] == 2 and counted["declined"] == {"2 rows: a forward outside the decode phases (unknown)": 1}
    # Installing again starts from the model library's class.
    assert expert_block.install(model)["layers"] == 1
    assert getattr(type(block), "_mtplx_expert_block_base").__name__ == "Qwen3NextSparseMoeBlock"
    assert not hasattr(getattr(type(block), "_mtplx_expert_block_base"), "_mtplx_expert_block_base")


@pytest.mark.parametrize("context", tables.CONTEXTS)
def test_the_ending_writes_several_streams(context):
    """A trunk with several residual streams: ``streams + output * inject`` in the same launch."""

    block = make_block(**SHAPES["ten"], seed=10)
    g = geometry.of_block(block)
    for rows in (1, 4):
        _h, x = expert_block._operands(g, rows, 80 + rows)
        flat = x.reshape(rows, g.hidden)
        logits, shared_logit, shared_h = tables.run(context, lambda a: front.library(block, g, a), flat)[:3]
        ids, scores = tables.run(context, lambda a: tail.library(g, a), logits)[:2]
        routed_h = tables.run(context, lambda a, b: routed.library(block, g, a, b), flat, ids)[0]
        feed = (routed_h, ids, scores, shared_h, shared_logit)
        forms, why = ending.prove(block, g, rows, context, 90 + rows, [feed], streams=4)
        assert why is None and forms["routed_down"] == products.PLAIN, why


def test_switch_off_and_unbound_layers_run_the_stock_block(monkeypatch):
    block = make_block(**SHAPES["speed"], seed=4)
    g = geometry.of_block(block)
    h, x = expert_block._operands(g, 2, 8)
    want = _stock_end(block, h, x, False)
    assert products.same(want, _layer_end(Layer(block), h, x, False))  # never installed
    model = make_model([block])
    assert expert_block.CUT in launch_cuts.DEFAULT_ON
    monkeypatch.setenv(launch_cuts.ENV, f"a,-{expert_block.CUT}")  # the default set without this cut
    assert expert_block.install(model)["declined"] == {"all": "switch off"}
    assert getattr(model.language_model.model.layers[0], "_mtplx_expert_block", None) is None
    monkeypatch.setenv(launch_cuts.ENV, f"a,+{expert_block.CUT}")
    assert expert_block.install(model)["layers"] == 1
    layer = model.language_model.model.layers[0]
    monkeypatch.setenv(launch_cuts.ENV, "0")
    assert products.same(want, _layer_end(layer, h, x, False))
    assert launch_cuts.report()[expert_block.CUT]["engaged"] == 0


def test_the_routing_record_of_a_measuring_run(tmp_path, monkeypatch):
    block = make_block(**SHAPES["speed"], seed=8)
    model = make_model([block])
    assert expert_block.install(model)["layers"] == 1
    g = geometry.of_block(block)
    h, x = expert_block._operands(g, 4, 3)
    layer = model.language_model.model.layers[0]
    monkeypatch.setattr(routing, "_FILE", None)
    _layer_end(layer, h, x, False)
    assert routing._FILE is None  # unset: nothing is read or written
    monkeypatch.setenv(routing.ENV, str(tmp_path))
    _layer_end(layer, h, x, True)  # a traced forward has no values to read
    assert routing._FILE is None
    _layer_end(layer, h, x, False)
    routing._FILE.close()
    lines = (tmp_path / f"routing-{os.getpid()}.jsonl").read_text().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    want = tail.library(g, front.library(block, g, x.reshape(4, g.hidden))[0])[0]
    assert entry == {"layer": 0, "ids": want.tolist()}
    shared = routing.sharing([{"layer": 0, "ids": [[0, 1, 2, 3], [2, 3, 4, 5], [0, 1, 6, 7]]}, lines[0]])
    assert shared["3"] == {
        "block_calls": 1,
        "share_already_read_by_row": [0.5, 0.5],
        "share_already_read": 0.5,
        "share_with_previous_row": 0.25,
    }
    assert shared["4"]["block_calls"] == 1


def test_a_model_without_routed_blocks_is_left_alone():
    dense = make_model([make_block(**SHAPES["speed"]).shared_expert])
    report = expert_block.install(dense)
    assert report["layers"] == 0 and report["declined"] == {}
    assert launch_cuts.report()[expert_block.CUT]["declined"] == {}


def test_a_block_with_another_packing_is_counted_and_keeps_the_stock_block():
    block = make_block(**SHAPES["speed"], seed=6)
    block.shared_expert.down_proj.bias = mx.zeros((1024,), dtype=mx.bfloat16)
    report = expert_block.install(make_model([block]))
    assert report["layers"] == 0
    assert report["declined"] == {"1 layer(s)": "the shared expert's down projection has a bias"}
    assert sum(launch_cuts.report()[expert_block.CUT]["declined"].values()) == 1


def test_a_draft_geometry_counts_its_own_fallbacks_with_a_trunk_already_bound():
    from types import SimpleNamespace
    trunk = make_block(**SHAPES["speed"], seed=1)
    draft = make_block(**SHAPES["float16"], seed=2)
    model = make_model([trunk])
    model.language_model.mtp = SimpleNamespace(layers=[Layer(draft)])
    model.language_model._mtp_full_attention_layer = model.language_model.mtp.layers[0]
    report = expert_block.install(model, include_draft=True)
    assert report["draft_layers"] == 1
    bound = model.language_model.mtp.layers[0]._mtplx_expert_block
    h, x = expert_block._operands(geometry.of_block(draft), 1, 47)
    assert products.same(bound(h, x, draft=True), h + expert_block.stock(draft, x))
    # The library decoder calls its block without the explicit-offset hook.
    assert products.same(draft(x), expert_block.stock(draft, x))
    assert bound(h, x.astype(mx.float32), draft=True) is None
    counted = launch_cuts.report()["draft_expert_block"]
    assert counted["engaged"] == 2 and sum(counted["declined"].values()) >= 1


def test_cached_expert_plans_prepare_their_device_tables_before_tracing(tmp_path):
    from mtplx.kernels.first_use import ProofCache

    model = make_model([make_block(**SHAPES["float16"], seed=11)])
    expert_block.install(model, proofs=ProofCache("synthetic weights", tmp_path))
    tables.activation.cache_clear()
    tables.gate.cache_clear()
    warm = ProofCache("synthetic weights", tmp_path)
    report = expert_block.install(model, proofs=warm)
    assert report["layers"] == 1 and warm.hits > 0 and warm.checks == 0
    assert tables.activation.cache_info().currsize == 1 and tables.gate.cache_info().currsize == 2
    layer = model.language_model.model.layers[0]
    h, x = expert_block._operands(geometry.of_block(layer.mlp), 4, 23)
    assert products.same(_stock_end(layer.mlp, h, x, True), _layer_end(layer, h, x, True))


def test_tables_cache_is_isolated_per_device(monkeypatch):
    """Activation/gate/check caches and cached_tables() never leak across devices."""

    active_device = "Device(synth, 0)"
    act_calls: list[str] = []
    gate_calls: list[str] = []

    def fake_activation(gate: mx.array, up: mx.array) -> mx.array:
        act_calls.append(active_device)
        fill = 1.0 if active_device.endswith("0)") else 2.0
        return (mx.full(gate.shape, fill, dtype=mx.float32) * up.astype(mx.float32)).astype(gate.dtype)

    def fake_gate(logit: mx.array, value: mx.array) -> mx.array:
        gate_calls.append(active_device)
        if active_device.endswith("0)"):
            # On device 0, ignore value so check() fails on non-unit second operands.
            return mx.zeros_like(value) + mx.full(logit.shape, 0.5, dtype=logit.dtype)
        return (mx.full(logit.shape, 0.25, dtype=mx.float32) * value.astype(mx.float32)).astype(logit.dtype)

    tables.activation.cache_clear()
    tables.gate.cache_clear()
    tables.check.cache_clear()
    try:
        with mx.stream(mx.cpu):
            monkeypatch.setattr(mx, "default_device", lambda: active_device)
            monkeypatch.setattr(tables, "_stock_activation", fake_activation)
            monkeypatch.setattr(tables, "_stock_gate", fake_gate)

            act0 = tables.activation(mx.bfloat16)
            gate0 = tables.gate(mx.bfloat16, tables.EAGER)
            assert tables.activation(mx.bfloat16) is act0
            assert tables.gate(mx.bfloat16, tables.EAGER) is gate0
            assert act_calls == [active_device] and gate_calls == [active_device]
            cached0 = tables.cached_tables()
            assert any(arr is act0 for arr in cached0) and any(arr is gate0 for arr in cached0)

            err0 = tables.check(mx.bfloat16)
            assert err0 is not None and "shared expert's gate" in err0
            assert tables.check.cache_info().currsize == 1

            active_device = "Device(synth, 1)"
            assert tables.cached_tables() == []
            act1 = tables.activation(mx.bfloat16)
            gate1 = tables.gate(mx.bfloat16, tables.EAGER)
            assert act1 is not act0 and gate1 is not gate0
            assert not products.same(act1, act0) and not products.same(gate1, gate0)
            assert tables.activation.cache_info().currsize == 2
            assert tables.gate.cache_info().currsize == 3
            assert tables.check(mx.bfloat16) is None
            assert tables.check.cache_info().currsize == 2

            cached1 = tables.cached_tables()
            assert any(arr is act1 for arr in cached1) and any(arr is gate1 for arr in cached1)
            assert not any(arr is act0 or arr is gate0 for arr in cached1)

            tables.activation.cache_clear()
            assert tables.activation.cache_info().currsize == 0
            assert tables.gate.cache_info().currsize == 4
            remaining = tables.cached_tables()
            assert not any(arr is act1 for arr in remaining)
            assert any(arr is gate1 for arr in remaining)

            tables.gate.cache_clear()
            tables.check.cache_clear()
            assert tables.gate.cache_info().currsize == 0
            assert tables.check.cache_info().currsize == 0
            assert tables.cached_tables() == []
    finally:
        tables.activation.cache_clear()
        tables.gate.cache_clear()
        tables.check.cache_clear()


def test_cpu_stream_tables_do_not_contaminate_default_device():
    """Warming tables inside ``mx.stream(mx.cpu)`` must not poison the active device."""

    tables.activation.cache_clear()
    tables.gate.cache_clear()
    tables.check.cache_clear()
    try:
        with mx.stream(mx.cpu):
            cpu_act = tables.activation(mx.bfloat16)
            cpu_gate = tables.gate(mx.bfloat16, tables.EAGER)
            assert any(arr is cpu_act for arr in tables.cached_tables())
            assert any(arr is cpu_gate for arr in tables.cached_tables())
        if mx.default_device() != mx.cpu:
            assert tables.cached_tables() == []
        assert tables.check(mx.bfloat16) is None
        active_act = tables.activation(mx.bfloat16)
        active_gate = tables.gate(mx.bfloat16, tables.EAGER)
        active_cached = tables.cached_tables()
        assert any(arr is active_act for arr in active_cached)
        assert any(arr is active_gate for arr in active_cached)
        if mx.default_device() != mx.cpu:
            assert active_act is not cpu_act and active_gate is not cpu_gate
            assert not any(arr is cpu_act or arr is cpu_gate for arr in active_cached)
    finally:
        tables.activation.cache_clear()
        tables.gate.cache_clear()
        tables.check.cache_clear()
