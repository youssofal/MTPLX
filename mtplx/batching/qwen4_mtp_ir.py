"""Storage reuse after shared Qwen4 recordings settle, before first-use checks."""

import struct
from collections import Counter
from dataclasses import replace

from ..engine.ir import ProgramIR
from ..kernels.gdn_batched_commit import COMMIT_KERNEL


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


def reuse_recurrent_state(ir: ProgramIR) -> None:
    """Have verification write its private post-state into the final output.

    The commit then writes only rows that need reconstruction. Never touch
    the pre-state, a returned view, or storage reused by another launch.
    """
    prefix = "custom_kernel_" + COMMIT_KERNEL + "__"
    commits = [(i, s) for i, s in enumerate(ir.steps)
               if s.kernel_name.startswith(prefix) and len(s.bindings) == 13]
    if not commits:
        return
    buffers = {b.id: b for b in ir.buffers}
    views = Counter(a.buffer for a in ir.inputs + ir.outputs)
    uses = _uses(ir, (s.bindings[j][1] for _, s in commits for j in (8, 10, 12)))
    removed = set()
    for i, commit in commits:
        # The recorded commit ABI is pre, post, shape/flags, output.
        if any(commit.bindings[j][0] != j or commit.bindings[j][2] for j in (7, 8, 10, 12)):
            continue
        pre, post, meta, out = (buffers[commit.bindings[j][1]] for j in (7, 8, 10, 12))
        if (pre.role != "input" or pre.clobbered or commit.bindings[7][3] != "r"
                or post.role != "temp" or views[post.id] or len(uses[post.id]) != 2
                or uses[post.id][-1] != (i, 8, 0, "r")
                or out.role != "output" or views[out.id] != 1 or uses[out.id] != [(i, 12, 0, "w")]
                or meta.role != "const" or uses[meta.id] != [(i, 10, 0, "r")]
                or not meta.data or len(meta.data) < 36):
            continue
        row, slot, offset, access = uses[post.id][0]
        writer = ir.steps[row]
        if (row >= i or offset or access != "w" or not (
                (slot == 8 and writer.kernel_name.startswith("custom_kernel_gated_delta_step__"))
                or (slot == 20 and writer.kernel_name.startswith("custom_kernel_mtplx_gdn_rows_fused_")))):
            continue
        batch, _, _, heads, dk, dv, _, _, flags = struct.unpack_from("<9I", meta.data)
        before, result = ir.inputs[pre.index], ir.outputs[out.index]
        if (flags != 15 or result.shape != (batch, heads, dv, dk)
                or before.shape != result.shape or before.dtype != result.dtype
                or result.offset or not result.flags & 2 or not post.nbytes == out.nbytes == result.nbytes):
            continue
        # This temporary has exactly one producer and one consumer. The
        # unused post slot gets a read-only binding, never an alias of the
        # writable output. Keep the recorded ordering edge as well.
        writer.bindings = [(j, out.id if b == post.id else b, off, rw)
                           for j, b, off, rw in writer.bindings]
        commit.bindings[8] = (8, pre.id, 0, "r")
        meta.data = meta.data[:32] + struct.pack("<I", flags | 16) + meta.data[36:]
        commit.barrier_before = True
        removed.add(post.id)
    if removed:
        ir.buffers = [b for b in ir.buffers if b.id not in removed]
