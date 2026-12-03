"""A first-use check's private copies are always admitted, against the shed floor (review r2, S-B3-1 and S-B3-2)."""

from types import SimpleNamespace

import mlx.core as mx

from mtplx import system_memory
from mtplx.engine import site as site_module
from mtplx.graphbank import CompiledVerifyBank


def test_check_copies_are_charged_against_the_shed_floor(monkeypatch):
    floors = []

    def shortfall(reading, *, growth_bytes, floor):
        floors.append((growth_bytes, floor))
        return 0 if growth_bytes < 1 << 30 else growth_bytes

    monkeypatch.setattr(system_memory, "read_system_memory", lambda: object())
    monkeypatch.setattr(system_memory, "admission_shortfall_bytes", shortfall)
    assert site_module.room_for_check_copies(64 << 20)
    assert not site_module.room_for_check_copies(2 << 30)
    assert floors == [(64 << 20, "shed"), (2 << 30, "shed")]
    # The relocated-bank rule is the same admission.
    assert site_module._room_for_relocated_banks is site_module.room_for_check_copies


def _bank(capacity_plan):
    begun = []
    site = SimpleNamespace(plan=lambda geometry, quiet, family: True, quiet_start=lambda count, family: False,
                           begin=lambda geometry, args, **kwargs: begun.append(kwargs) or "ticket")
    bank = SimpleNamespace(parity=False, parity2=False, _fixed_m4_dispatch=None, _generic_native_site=lambda: site,
                           _dense_view_rows=(), primary_width=4, _traced_graph_identity=lambda key: key,
                           max_verify_len=4, abort_check=None, capacity_plan=capacity_plan, _spec=[],
                           _capture_leaf_count=lambda: 0)
    return bank, begun


def test_the_generic_verify_site_admits_every_check_copy():
    args = [mx.zeros((1, 4), dtype=mx.int32)]
    # The dense lane has no capacity plan: the shed-floor admission.
    bank, begun = _bank(None)
    assert CompiledVerifyBank._generic_native_begin(bank, (4, "step"), args, 0, 300) == "ticket"
    assert begun[-1]["admit"] is site_module.room_for_check_copies
    # A bank with a capacity plan admits through it, as Flash-Next's site does.
    plan = SimpleNamespace(admit_growth=lambda need: True)
    bank, begun = _bank(plan)
    assert CompiledVerifyBank._generic_native_begin(bank, (4, "step"), args, 0, 300) == "ticket"
    assert begun[-1]["admit"] is plan.admit_growth
