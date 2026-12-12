"""The shared MTP storage passes must leave observable snapshots intact."""

from dataclasses import replace

import pytest

from mtplx.batching.qwen4_mtp_ir import reuse_draft_banks
from mtplx.engine.ir import ArrayIR, BufferIR, ProgramIR, StepIR


def _step(name, *bindings, inline=None):
    return StepIR(1, name, list(bindings), inline or [], ("threads", (16, 1, 1), (16, 1, 1)))


@pytest.mark.parametrize("supports,dtype", [(1, "float16"), (5, "bfloat16")])
def test_draft_reuses_only_the_last_snapshot(supports, dtype):
    bank = ArrayIR(0, 0, (2, 1, 8, 4), dtype, (32, 32, 4, 1), 128, 64, 3)
    empty = replace(bank, buffer=-1)
    scatter = "scatter" + dtype + "int32_none_3_updc_true_nwork1_int"
    ir = ProgramIR(
        "draft", [BufferIR(0, "input", 128, 3, True), BufferIR(1, "output", 128, supports)],
        [_step(scatter, (2, 0, 0, "w")),
         _step("vn_copy" + dtype * 2, (0, 0, 0, "r"), (1, 1, 0, "w"),
               inline=[(2, (64).to_bytes(4, "little"))]),
         _step(scatter, (2, 1, 0, "w")), _step("attend", (0, 1, 0, "r"))],
        [empty] * 3 + [bank] + [empty] * 3,
        [empty] * supports + [replace(bank, buffer=1)] + [empty] * 3,
    )
    # A late gather still reads the original version. An independent
    # returned view makes it observable even without a later kernel read.
    ir.steps.append(_step("gather", (0, 0, 0, "r")))
    reuse_draft_banks(ir)
    assert len(ir.steps) == 5 and not ir.output_alias
    ir.steps.pop()
    ir.outputs[0] = replace(bank, offset=4, shape=(1,), nbytes=2)
    ir.output_alias[0] = 3
    reuse_draft_banks(ir)
    assert len(ir.steps) == 4 and ir.output_alias == {0: 3}
    ir.outputs[0] = empty
    ir.output_alias.clear()
    reuse_draft_banks(ir)
    assert ir.check() == [] and len(ir.steps) == 3
    assert ir.output_alias == {supports: 3} and ir.outputs[supports] == bank
    assert ir.steps[1].barrier_before and ir.steps[1].bindings == [(2, 0, 0, "w")]
    assert ir.steps[2].bindings == [(0, 0, 0, "r")]
