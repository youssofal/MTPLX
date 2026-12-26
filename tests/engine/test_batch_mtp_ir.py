"""The shared MTP storage passes must leave observable snapshots intact."""

from dataclasses import replace
from struct import pack

import mlx.core as mx
import pytest
from site_fakes import FakeEngine

from mtplx.batching.qwen4_mtp_ir import reuse_draft_banks, reuse_recurrent_state, reuse_round_state
from mtplx.engine.ir import ArrayIR, BufferIR, ProgramIR, StepIR
from mtplx.engine.site import ReplaySite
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


def test_three_drafts_write_one_bank_with_or_without_page_inputs():
    """MLX copies the bank before the second and the third row; both copies go."""

    bank = ArrayIR(0, 0, (2, 1, 8, 4), "bfloat16", (32, 32, 4, 1), 128, 64, 3)
    empty = replace(bank, buffer=-1)
    scatter = "scatterbfloat16uint32_none_1_updc_true_nwork1_int"

    def copy(a, b):
        return _step("vn_copybfloat16bfloat16", (0, a, 0, "r"), (1, b, 0, "w"), inline=[(2, (64).to_bytes(4, "little"))])

    def recorded(page_inputs, lengths=(128, 160, 144)):  # a free buffer may be a little too long
        return ProgramIR(
            "draft", [BufferIR(0, "input", lengths[0], 3, True), BufferIR(1, "temp", lengths[1]),
                      BufferIR(2, "output", lengths[2], 7)],
            [_step(scatter, (2, 0, 0, "w")), _step("attend", (0, 0, 0, "r")),
             copy(0, 1), _step(scatter, (2, 1, 0, "w")), _step("attend", (0, 1, 0, "r")),
             copy(1, 2), _step(scatter, (2, 2, 0, "w")), _step("attend", (0, 2, 0, "r"))],
            [empty] * 3 + [bank] + [empty] * (3 + page_inputs),
            [empty] * 7 + [replace(bank, buffer=2)] + [empty] * 3,
        )

    for page_inputs, lengths in ((0, (128, 160, 144)), (3, (160, 128, 128))):
        ir = recorded(page_inputs, lengths)
        reuse_draft_banks(ir)
        assert ir.check() == [] and ir.output_alias == {7: 3} and [b.id for b in ir.buffers] == [0]
        assert [s.kernel_name[:7] for s in ir.steps] == ["scatter", "attend"] * 3
        assert all(b == 0 for s in ir.steps for _, b, _, _ in s.bindings)
        assert [s.barrier_before for s in ir.steps] == [False, False, True, False, True, False]
        reuse_draft_banks(ir)  # a second pass finds nothing left to do
        assert len(ir.steps) == 6

    # In a round that also checks, the repair writes the last bank once more, without a copy.
    # A small bank is copied one element a thread.
    ir = recorded(3)
    for step in (ir.steps[2], ir.steps[5]):
        step.kernel_name, step.dispatch, step.inline = "v_copybfloat16bfloat16", ("threads", (64, 1, 1), (32, 1, 1)), []
    ir.steps.append(_step(scatter, (2, 2, 0, "w")))
    ir.inputs, ir.outputs = [empty] * 4 + [bank] + [empty] * 6, [empty] * 4 + [replace(bank, buffer=2)] + [empty] * 6
    ir.buffer(0).index, ir.buffer(2).index = 4, 4
    reuse_round_state(ir)
    assert ir.check() == [] and ir.output_alias == {4: 4} and len(ir.steps) == 7

    # The library gave a copy memory that held something else until then: that use keeps its buffer.
    ir = recorded(3)
    ir.steps[:0] = [_step("gather", (1, 2, 0, "w")), _step("gemv", (0, 2, 0, "r"))]
    reuse_draft_banks(ir)
    assert ir.check() == [] and ir.output_alias == {7: 3} and len(ir.steps) == 8
    assert [(b.id, b.role, b.index) for b in ir.buffers] == [(0, "input", 3), (2, "temp", -1)]
    assert [s.bindings[0][1] for s in ir.steps] == [2, 2] + [0] * 6

    # And the old banks' memory may go to other arrays once they are copied: those get buffers of their own.
    ir = recorded(3)
    ir.steps += [_step("gemv", (3, 0, 0, "w")), _step("gemv", (3, 1, 0, "w")), _step("add", (0, 0, 0, "r"), (1, 1, 0, "r"))]
    reuse_draft_banks(ir)
    assert ir.check() == [] and ir.output_alias == {7: 3} and len(ir.steps) == 9
    assert [b.role for b in ir.buffers] == ["input", "temp", "temp"]
    one, two = (b.id for b in ir.buffers[1:])
    assert {b for s in ir.steps[:6] for _, b, _, _ in s.bindings} == {0}
    assert sorted(b for s in ir.steps[6:8] for _, b, _, _ in s.bindings) == sorted(b for _, b, _, _ in ir.steps[8].bindings) == [one, two]

    # Somebody still reads the bank as the second row left it: that copy stays, the first one goes.
    ir = recorded(3)
    ir.steps.append(_step("gather", (0, 1, 0, "r")))
    reuse_draft_banks(ir)
    assert ir.check() == [] and not ir.output_alias
    assert [s.kernel_name[:7] for s in ir.steps] == ["scatter", "attend", "scatter", "attend", "vn_copy", "scatter", "attend", "gather"]


def _recurrent_ir():
    state = ArrayIR(0, 0, (2, 1, 1, 32), "float32", (32, 32, 32, 1), 256, 64, 3)
    meta = pack("<9I", 2, 3, 1, 1, 32, 1, 65, 3, 15) + b"padding"
    producer = _step("custom_kernel_gated_delta_step__fp16", (5, 0, 0, "r"), (8, 1, 0, "w"))
    commit = _step("custom_kernel_" + COMMIT_KERNEL + "__fp16",
                   *((i, {8: 1, 10: 2, 11: 3, 12: 4}.get(i, 0), 0, "w" if i >= 11 else "r")
                     for i in range(13)))
    return ProgramIR(
        "verify", [BufferIR(0, "input", 256, 0), BufferIR(1, "temp", 256),
                   BufferIR(2, "const", len(meta), data=meta), BufferIR(3, "output", 256, 0),
                   BufferIR(4, "output", 256, 1)], [producer, commit], [state],
        [replace(state, buffer=3), replace(state, buffer=4)],
    )


def test_recurrent_commit_reuses_only_unobserved_private_post_state():
    ir = _recurrent_ir()
    ir.buffer(1).nbytes, ir.buffer(4).nbytes = 288, 272  # free buffers a little too long
    producer, commit = ir.steps
    meta = ir.buffer(2).data
    # A snapshot reader, a reused constant or a reader of the result
    # invalidates the transformation. The original program stays intact.
    for buf, at in ((1, 1), (2, 1), (4, 2)):
        ir.steps.insert(at, _step("observe", (0, buf, 0, "r")))
        original = ir.to_obj()
        reuse_recurrent_state(ir)
        assert ir.to_obj() == original
        ir.steps.pop(at)
    reuse_recurrent_state(ir)
    assert ir.check() == [] and not ir.output_alias
    # The state has an output buffer of its own, just as long as it is.
    assert [(b.id, b.nbytes, b.index) for b in ir.buffers if b.role == "output"] == [(3, 256, 0), (5, 256, 1)]
    assert ir.outputs[1].buffer == 5 and producer.bindings == [(5, 0, 0, "r"), (8, 5, 0, "w")]
    assert commit.barrier_before and commit.bindings[8] == (8, 0, 0, "r")
    assert commit.bindings[12] == (12, 5, 0, "w")
    assert ir.buffer(2).data == meta[:32] + pack("<I", 31) + b"padding"
    assert not ir.buffer(0).clobbered and ir.bytes_by_role()["temp"] == 0


def test_every_layers_state_is_written_once_whatever_memory_the_recording_gave_it():
    """As on the 35B: once layer 0 has committed, layer 1's result goes where layer 0's unsettled
    state was, and layer 2's where layer 0's old state was."""

    state = ArrayIR(0, 0, (2, 1, 1, 32), "float32", (32, 32, 32, 1), 256, 64, 3)
    meta = pack("<9I", 2, 3, 1, 1, 32, 1, 65, 3, 15)
    old, unsettled, consts, new = (0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 3, 0)

    def producer(layer):
        return _step("custom_kernel_mtplx_gdn_rows_fused_t5", (13, old[layer], 0, "r"), (20, unsettled[layer], 0, "w"))

    def commit(layer):
        slots = {7: old[layer], 8: unsettled[layer], 10: consts[layer], 12: new[layer]}
        return _step("custom_kernel_" + COMMIT_KERNEL + "__fp16",
                     *((i, slots.get(i, 10), 0, "w" if i == 12 else "r") for i in range(13)))

    ir = ProgramIR(
        "verify",
        [*(BufferIR(b, "input", 256, b, b == 0) for b in old), BufferIR(3, "output", 256, 1), BufferIR(4, "temp", 256),
         BufferIR(5, "temp", 256), *(BufferIR(b, "const", 36, data=meta) for b in consts), BufferIR(9, "output", 256, 0),
         BufferIR(10, "input", 256, 3)],
        [producer(2), producer(1), producer(0), commit(0), commit(1), commit(2)],
        [*(replace(state, buffer=b) for b in old), replace(state, buffer=10)], [replace(state, buffer=b) for b in new], {2: 0},
    )
    assert ir.check() == []
    reuse_recurrent_state(ir)
    assert ir.check() == [] and not ir.output_alias and ir.bytes_by_role()["temp"] == 0
    assert not any(b.clobbered for b in ir.buffers)
    homes = [array.buffer for array in ir.outputs]
    assert len(set(homes)) == 3 and sorted(b.id for b in ir.buffers if b.role == "output") == sorted(homes)
    for layer in range(3):
        made, settled = ir.steps[2 - layer], ir.steps[3 + layer]
        assert made.bindings == [(13, old[layer], 0, "r"), (20, homes[layer], 0, "w")]
        assert settled.bindings[7][1] == settled.bindings[8][1] == old[layer] and settled.bindings[12][1] == homes[layer]
        assert ir.buffer(consts[layer]).data[32] == 31


@pytest.mark.parametrize("fault", [None, "signature_unstable", "ir_malformed", "bit_mismatch"])
def test_recurrent_destination_is_chosen_after_stability_and_checked_before_use(monkeypatch, fault):
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE", raising=False)
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE_REPLAY", raising=False)

    class Engine(FakeEngine):
        def build(self, *args, **kwargs):
            ir = _recurrent_ir()
            # The second allocator reused the post-state for earlier scratch.
            scratch = 3 if self.recordings == 1 else 1
            ir.steps.insert(0, _step("scratch", (0, scratch, 0, "w")))
            if fault == "signature_unstable" and self.recordings % 2 == 0:  # no two in a row are one program
                ir.buffer(2).data = bytes(36)
            return ir

        def run(self, program, inputs, **kwargs):
            ir = program["ir"]
            assert ir.steps[1].bindings[-1] == (8, 5, 0, "w") and ir.buffer(2).data[32] == 31
            outputs = super().run(program, inputs, **kwargs)
            if fault == "bit_mismatch":
                outputs[1] = (outputs[1].view(mx.uint32) ^ 1).view(mx.float32)
            return outputs

    engine = Engine(lambda xs: [xs[0] + 1, xs[0] + 2])
    transforms = []

    def transform(ir):
        transforms.append(engine.recordings)
        reuse_recurrent_state(ir)
        if fault == "ir_malformed":
            ir.buffers.pop()

    site = ReplaySite("verify", engine=engine, transform_recording=transform, settle_copies=True)
    for i in range(230 if fault == "signature_unstable" else 5):  # (it gets 17 recordings and three rests)
        inputs = [mx.full((2, 1, 1, 32), float(i))]
        ticket = site.begin("k", inputs)
        ticket.finish(ticket.outputs if ticket.native else engine.fn(inputs))
    assert transforms == ([] if fault == "signature_unstable" else [2])
    assert site.report()["programs_refused"] == ({fault: 1} if fault else {})
    assert site.report()["native"] == (0 if fault else 1)
