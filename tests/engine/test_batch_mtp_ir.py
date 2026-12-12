"""The shared MTP storage passes must leave observable snapshots intact."""

from dataclasses import replace
from struct import pack

import pytest

from mtplx.batching.qwen4_mtp_ir import reuse_draft_banks, reuse_recurrent_state
from mtplx.engine.ir import ArrayIR, BufferIR, ProgramIR, StepIR
from mtplx.kernels.gdn_batched_commit import COMMIT_KERNEL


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


def test_recurrent_commit_reuses_only_unobserved_private_post_state():
    state = ArrayIR(0, 0, (2, 1, 1, 32), "float32", (32, 32, 32, 1), 256, 64, 3)
    meta = pack("<9I", 2, 3, 1, 1, 32, 1, 65, 3, 15) + b"padding"
    producer = _step("custom_kernel_gated_delta_step__fp16", (5, 0, 0, "r"), (8, 1, 0, "w"))
    commit = _step("custom_kernel_" + COMMIT_KERNEL + "__fp16",
                   *((i, {8: 1, 10: 2, 11: 3, 12: 4}.get(i, 0), 0, "w" if i >= 11 else "r")
                     for i in range(13)))
    ir = ProgramIR(
        "verify", [BufferIR(0, "input", 256, 0), BufferIR(1, "temp", 256),
                   BufferIR(2, "const", len(meta), data=meta), BufferIR(3, "output", 256, 0),
                   BufferIR(4, "output", 256, 1)], [producer, commit], [state],
        [replace(state, buffer=3), replace(state, buffer=4)],
    )
    # A snapshot reader, a reused constant or an overlapping destination
    # invalidates the transformation. The original program stays intact.
    for buf in (1, 2, 4):
        ir.steps.insert(1, _step("observe", (0, buf, 0, "r")))
        original = ir.to_obj()
        reuse_recurrent_state(ir)
        assert ir.to_obj() == original
        ir.steps.pop(1)
    reuse_recurrent_state(ir)
    assert ir.check() == [] and not ir.output_alias
    assert producer.bindings == [(5, 0, 0, "r"), (8, 4, 0, "w")]
    assert commit.barrier_before and commit.bindings[8] == (8, 0, 0, "r")
    assert commit.bindings[12] == (12, 4, 0, "w")
    assert ir.buffer(2).data == meta[:32] + pack("<I", 31) + b"padding"
    assert not ir.buffer(0).clobbered and ir.bytes_by_role()["temp"] == 0
