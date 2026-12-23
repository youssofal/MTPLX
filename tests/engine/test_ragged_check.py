"""Batched first-use checks against synthetic CPU cursors."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx.engine.digest import CHUNK_BYTES
from mtplx.engine.ir import ArrayIR, ProgramIR
from mtplx.engine.site import ReadPastItsRows, ReplaySite, RowOffsets


def test_ragged_windows_cover_only_the_actual_rows_of_each_head():
    with mx.stream(mx.cpu):
        cursor = mx.array([[0, 31, 0, -9], [0, 5, 255, 0]], dtype=mx.int32)
        # Deliberately not chunk-aligned between slots. The offset column,
        # skipped anchor and pool boundaries all matter.
        shape = (2, 3, 273, 256)
        chunks = RowOffsets(0, 2, 1).chunks(cursor, shape, 2, 2, 3)
        expected = {
            (((b * 3 + h) * 273 + t) * 512) // CHUNK_BYTES
            for b, start in enumerate((1, 256)) for h in range(3) for t in range(start, start + 3)
        }
        assert chunks == sorted(expected)
        pooled = RowOffsets(0, 2, divisor=4)
        assert pooled.chunks(cursor, (2, 128, 256), 2, 1, 2) == [0, 2, 3]
        with pytest.raises(ValueError, match="outside bank"):
            pooled.chunks(cursor, (2, 64, 256), 2, 1, 2)


def test_relocated_bank_stays_private_and_keeps_memory_admission():
    engine = SimpleNamespace(describe=True, mark_tail=True)
    site = ReplaySite("batched.test", engine=engine)
    with mx.stream(mx.cpu):
        shape = (2, 256, 128)
        inputs = [mx.array([7, 190]), mx.zeros(shape), mx.zeros(shape)]
        a, b = (ArrayIR(i, 0, shape, "float32", flags=2) for i in (1, 2))
        ir = ProgramIR("alias", [], [], inputs=[ArrayIR(0, 0, (2,), "int32"), a, b],
                       outputs=[a, b], output_alias={0: 1})
        entry = SimpleNamespace(ir=ir, clobbered=(1, 2))
        windows = [(i, 1, RowOffsets(0), 3, i - 1) for i in (1, 2)]
        plan = site._in_place_plan(engine, entry, inputs, windows)
        assert plan.relocated and set(plan.banks) == {1}
        assert plan.banks[1].chunks == [0, 6, 7]
        charges = []
        assert site._replay_inputs(engine, entry, inputs, charges.append, keep=(1,)) is None
        assert charges == [inputs[2].nbytes]


def test_a_bank_read_past_its_rows_is_the_only_one_that_is_copied():
    engine = SimpleNamespace(describe=True, mark_tail=True)
    site = ReplaySite("batched.test", engine=engine)
    with mx.stream(mx.cpu):
        shape = (2, 256, 128)
        inputs = [mx.array([7, 190]), mx.zeros(shape), mx.zeros(shape)]
        a, b = (ArrayIR(i, 0, shape, "float32", flags=2) for i in (1, 2))
        ir = ProgramIR("step", [], [], inputs=[ArrayIR(0, 0, (2,), "int32"), a, b],
                       outputs=[a, b], output_alias={0: 1, 1: 2})
        entry = SimpleNamespace(ir=ir, clobbered=(1, 2))
        windows = [(1, 1, RowOffsets(0), 3, 0), ReadPastItsRows((2, 1, RowOffsets(0), 3, 1))]
        plan = site._in_place_plan(engine, entry, inputs, windows)
        assert set(plan.banks) == {1} and not plan.relocated
        charges = []
        assert site._replay_inputs(engine, entry, inputs, charges.append, keep=tuple(plan.banks)) is None
        assert charges == [inputs[2].nbytes]
