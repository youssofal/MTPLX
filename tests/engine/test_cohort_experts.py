"""Shared and disjoint expert assignments preserve each request's original slot order."""

from dataclasses import replace
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx.kernels.expert_block import cohort, products, routed, tables
from mtplx.kernels.expert_block.geometry import Packing, Product, of_block, pack
from tests.expert_block_synth import make_block


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("bits", [4, 5, 6, 8])
def test_grouped_projections_match_independent_solo_gathers(dtype, bits):
    rows, top_k, size = 8, 3, 512
    ids = mx.array(
        [[1, i + 2, 0] if i % 2 else [i + 2, 0, 1] for i in range(rows)], mx.uint32
    )
    weights = mx.random.normal((rows + 2, 32, size), key=mx.random.key(141)).astype(
        dtype
    )
    w, s, b = mx.quantize(weights, group_size=64, bits=bits)
    matrix = SimpleNamespace(weight=w, scales=s, biases=b)
    shape = Product(size, 32, Packing(64, bits))
    groups = cohort.group_pairs(ids, shape.outputs, shape.outputs)
    assert int(mx.sum(groups[0][:, 0] > 0).item()) == rows + 2
    for per_pair in (False, True):
        x = mx.random.normal(
            (rows, top_k if per_pair else 1, 1, size), key=mx.random.key(51)
        ).astype(dtype)
        expected = mx.concatenate(
            [
                mx.gather_qmm(
                    x[i : i + 2],
                    w,
                    s,
                    b,
                    rhs_indices=ids[i : i + 2],
                    transpose=True,
                    group_size=64,
                    bits=bits,
                )
                for i in range(0, rows, 2)
            ]
        ).reshape(rows, top_k, -1)
        # The first-use arithmetic choice is device-specific.
        assert any(
            products.same(
                cohort.project(matrix, shape, form, x, ids, groups, per_pair=per_pair),
                expected,
            )
            for form in (products.FAST, products.PLAIN)
        )
        if not per_pair:
            # A second affine projection shares the tile and its activation dependency.
            up = SimpleNamespace(weight=w[::-1], scales=s[::-1], biases=b[::-1])
            up_reference = mx.concatenate([
                mx.gather_qmm(x[i:i+2], up.weight, up.scales, up.biases, rhs_indices=ids[i:i+2],
                              transpose=True, group_size=64, bits=bits)
                for i in range(0, rows, 2)
            ]).reshape(rows, top_k, -1)
            activated = (tables.activation(dtype)[expected.view(mx.uint16)].astype(mx.float32)
                         * up_reference.astype(mx.float32)).astype(dtype)
            assert any(products.same(cohort.project(matrix, shape, form, x, ids, groups, paired_up=up), activated)
                       for form in (products.FAST, products.PLAIN))


@pytest.mark.parametrize("bits,dtype", [(4, mx.bfloat16), (5, mx.float16), (6, mx.float16), (8, mx.bfloat16)])
def test_each_grouped_form_matches_its_own_solo_product_on_sharp_rows(bits, dtype):
    block = make_block(hidden=512, experts=16, top_k=2, inter=256, bits=bits, dtype=dtype, seed=103)
    geometry = of_block(block)
    gate, up = block.switch_mlp.gate_proj, block.switch_mlp.up_proj
    ids = mx.array([[1, 3], [2, 1], [3, 4], [1, 4]], mx.uint32)
    groups = cohort.group_pairs(ids, geometry.inter, geometry.inter)
    for per_pair in (False, True):
        selected = ids.reshape(-1, 1) if per_pair else ids
        solo_geometry = replace(geometry, top_k=1) if per_pair else geometry
        values = products.sharp_rows(pack(gate), geometry.routed_in, dtype, len(selected), 11,
                                    experts=selected[:, 0].tolist())
        assert values is not None
        for form in (products.FAST, products.PLAIN):
            forms = {"routed_in": form, "routed_up": form}
            activated, raw, _ = routed.launch(block, solo_geometry, forms, values, selected)
            actual = cohort.project(gate, geometry.routed_in, form, values, ids, groups, per_pair=per_pair)
            assert products.same(actual, raw.reshape(actual.shape)), (form, per_pair)
            if not per_pair:
                paired = cohort.project(gate, geometry.routed_in, form, values, ids, groups, paired_up=up)
                assert products.same(paired, activated), form


def test_repeated_slots_do_not_overrun_the_member_list():
    ids = mx.array([[2, 2, 2], [2, 2, 3]], mx.uint32)
    groups, grids = cohort.group_pairs(ids, 16, 32)
    tiles = [row[2:2 + row[0]] for row in groups.tolist() if row[0]]
    assert tiles == [[0, 1], [2, 3], [4], [5]]
    assert grids.tolist() == [[2, 4, 1], [4, 4, 1]]
