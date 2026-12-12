"""Storage reuse on new shared Qwen4 recordings, before the site's checks."""

from collections import Counter
from dataclasses import replace

from ..engine.ir import ProgramIR


def _uses(ir, buffers):
    """Every observed use, including reads by indirect dispatches."""
    uses = {b: [] for b in buffers}
    for i, step in enumerate(ir.steps):
        for slot, buf, offset, access in step.bindings:
            if buf in uses:
                uses[buf].append((i, slot, offset, access))
        if step.indirect_grid and step.indirect_grid[0] in uses:
            buf, offset = step.indirect_grid
            uses[buf].append((i, -1, offset, "r"))
    return uses


def reuse_draft_banks(ir: ProgramIR) -> None:
    """Drop a whole-bank copy only when it is the old bank's final read.

    The draft already writes its first row in place. Later rows can use
    that same private bank unless a reader still needs the first snapshot
    (e.g. a delayed gather for the raw index). Never widen the writable set.
    """
    if len(ir.inputs) != 7 or len(ir.outputs) < 5:
        return
    banks = ir.inputs[-4:] + ir.outputs[-4:]
    uses = _uses(ir, (a.buffer for a in banks))
    views = Counter(a.buffer for a in ir.inputs + ir.outputs)
    buffers = {b.id: b for b in ir.buffers}
    removed, dropped = {}, set()
    for j in range(4):
        i, o = 3 + j, len(ir.outputs) - 4 + j
        src, dst = ir.inputs[i], ir.outputs[o]
        a, b = src.buffer, dst.buffer
        if (a < 0 or b < 0 or views[a] != 1 or views[b] != 1
                or i in ir.output_alias.values() or o in ir.output_alias
                or buffers[a].role != "input" or not buffers[a].clobbered
                or buffers[b].role != "output" or src.offset or not src.flags & 2
                or src.dtype not in ("float16", "bfloat16") or dst != replace(src, buffer=b)
                or buffers[a].nbytes != src.nbytes or buffers[b].nbytes != src.nbytes):
            continue
        if not uses[a] or len(uses[b]) < 2 or not 0 < src.data_size < 2**32:
            continue
        pos = uses[b][0][0]
        copy = ir.steps[pos]
        if (uses[a][-1][0] != pos or copy.kernel_name != "vn_copy" + src.dtype * 2
                or copy.bindings != [(0, a, 0, "r"), (1, b, 0, "w")]
                or copy.inline != [(2, src.data_size.to_bytes(4, "little"))]
                or copy.dispatch[:2] != ("threads", (src.data_size // 4, 1, 1))
                or copy.indirect_grid is not None or copy.mark):
            continue
        # Require the exact copy-then-scatter pattern. Carry the ordering
        # edge onto the scatter, including in recorded-barrier mode.
        if (uses[b][1] != (pos + 1, 2, 0, "w")
                or not ir.steps[pos + 1].kernel_name.startswith("scatter" + src.dtype)
                or any(slot < 0 or rw != "r" for _, slot, _, rw in uses[b][2:])):
            continue
        ir.steps[pos + 1].barrier_before = True
        ir.outputs[o] = replace(dst, buffer=a)
        ir.output_alias[o] = i
        removed[b] = a
        dropped.add(pos)
    if dropped:
        ir.steps = [step for i, step in enumerate(ir.steps) if i not in dropped]
        ir.buffers = [buf for buf in ir.buffers if buf.id not in removed]
        for step in ir.steps:
            step.bindings = [(slot, removed.get(b, b), off, rw) for slot, b, off, rw in step.bindings]
