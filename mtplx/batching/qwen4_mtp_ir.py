"""Storage reuse after shared Qwen4 recordings settle, before first-use checks."""

import struct
from collections import Counter
from dataclasses import replace

from ..engine.ir import BufferIR, ProgramIR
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
    """The draft step alone: its four banks come after three inputs and leave last."""
    if len(ir.inputs) >= 7 and len(ir.outputs) >= 5:
        _write_in_place(ir, [(3 + bank, len(ir.outputs) - 4 + bank) for bank in range(4)])


def reuse_round_state(ir: ProgramIR) -> None:
    """Draft, check and repair in one step: the draft banks follow four arrays on both sides."""
    _write_in_place(ir, [(4 + bank, 4 + bank) for bank in range(4)])
    reuse_recurrent_state(ir)


def _write_in_place(ir: ProgramIR, banks) -> None:
    """Drop a whole-bank copy only when it is the old bank's final read.

    The draft writes its first row in place, and MLX copies the bank before each later row.
    Those rows can use that same private bank unless a reader still needs the older snapshot
    (e.g. a delayed gather for the raw index). Never widen the writable set.
    """
    for i, o in banks:
        while _drop_bank_copy(ir, i, o):
            pass


def _drop_bank_copy(ir: ProgramIR, i: int, o: int) -> bool:
    """Take the first copy of input bank ``i`` out, and let the rows after it write into the input.

    The library's memory comes from a pool: a buffer may be a little longer than its array, may have
    held another array before the copy, and the old bank's may hold another one after it.
    """
    src, dst = ir.inputs[i], ir.outputs[o]
    a = src.buffer
    views = Counter(array.buffer for array in ir.inputs + ir.outputs)
    buffers = {b.id: b for b in ir.buffers}
    if (a < 0 or views[a] != 1 or i in ir.output_alias.values() or o in ir.output_alias
            or buffers[a].role != "input" or not buffers[a].clobbered or src.offset
            or not src.flags & 2 or src.dtype not in ("float16", "bfloat16")
            or dst != replace(src, buffer=dst.buffer) or buffers[a].nbytes < src.nbytes
            or not 0 < src.data_size < 2**32):
        return False
    # The library's two forms of a whole copy, by size: one element a thread, or four and the count.
    pairs = "copy" + src.dtype * 2
    forms = {"v_" + pairs: (1, []), "vn_" + pairs: (4, [(2, src.data_size.to_bytes(4, "little"))])}
    old = _uses(ir, [a])[a]
    pos = next((i for i, *use in old if use == [0, 0, "r"] and ir.steps[i].kernel_name in forms), None)
    if pos is None:
        return False
    copy = ir.steps[pos]
    each, count = forms[copy.kernel_name]
    later = [use for use in old if use[0] > pos]  # another array writes first, a reader needs the old bank
    if later and later[0][3] != "w":
        return False
    if (len(copy.bindings) != 2 or copy.inline != count
            or copy.dispatch[:2] != ("threads", (src.data_size // each, 1, 1))
            or copy.indirect_grid is not None or copy.mark):
        return False
    # The copy is the bank this row leaves behind: the next row's, or the one returned.
    b = copy.bindings[1][1]
    last = b == dst.buffer
    if (copy.bindings != [(0, a, 0, "r"), (1, b, 0, "w")] or views[b] != int(last)
            or buffers[b].role != ("output" if last else "temp") or buffers[b].nbytes < src.nbytes):
        return False
    # Require the exact copy-then-scatter pattern. Carry the ordering
    # edge onto the scatter, including in recorded-barrier mode.
    new = _uses(ir, [b])[b]
    earlier = sum(use[0] < pos for use in new)
    new = new[earlier:]
    if (len(new) < 2 or new[0][0] != pos or new[1] != (pos + 1, 2, 0, "w")
            or not ir.steps[pos + 1].kernel_name.startswith("scatter" + src.dtype)
            or any(slot < 0 for _, slot, _, _ in new)):
        return False
    ir.steps[pos + 1].barrier_before = True
    del ir.steps[pos]
    if earlier:
        buffers[b].role, buffers[b].index = "temp", -1
    else:
        ir.buffers = [buf for buf in ir.buffers if buf.id != b]
    now = {b: a}
    if later:
        now[a] = max(buffers) + 1
        ir.buffers.append(BufferIR(now[a], "temp", buffers[a].nbytes))
    for step in ir.steps[pos:]:
        step.bindings = [(slot, now.get(buf, buf), off, rw) for slot, buf, off, rw in step.bindings]
        if step.indirect_grid and step.indirect_grid[0] in now:
            step.indirect_grid = now[step.indirect_grid[0]], step.indirect_grid[1]
    if last:
        ir.outputs[o] = replace(dst, buffer=a)
        ir.output_alias[o] = i
    return True


def reuse_recurrent_state(ir: ProgramIR) -> None:
    """Have verification write its private post-state into the final output.

    The commit then writes only rows that need reconstruction. Never touch
    the pre-state or a post-state that somebody else reads. Every state moved this way
    gets an output buffer of its own: the library hands out memory as it falls free, so a
    recording may have put one layer's result where another layer's state was before.
    """
    prefix = "custom_kernel_" + COMMIT_KERNEL + "__"
    commits = [(i, s) for i, s in enumerate(ir.steps)
               if s.kernel_name.startswith(prefix) and len(s.bindings) == 13]
    buffers = {b.id: b for b in ir.buffers}
    returned = {}
    for o, array in enumerate(ir.outputs):
        returned.setdefault(array.buffer, []).append(o)
    uses = _uses(ir, (s.bindings[j][1] for _, s in commits for j in (8, 10, 12)))
    fresh = first = max(buffers, default=0) + 1
    for i, commit in commits:
        # The recorded commit ABI is pre, post, shape/flags, output.
        if any(commit.bindings[j][0] != j or commit.bindings[j][2] for j in (7, 8, 10, 12)):
            continue
        pre, post, meta, out = (buffers[commit.bindings[j][1]] for j in (7, 8, 10, 12))
        life = [use for use in uses[post.id] if use[0] <= i]
        later = uses[post.id][len(life):]
        if (pre.role != "input" or commit.bindings[7][3] != "r"
                or post.role not in ("temp", "output") or len(life) < 2 or life[-1] != (i, 8, 0, "r")
                or (later and later[0][3] != "w") or (post.id in returned and not later)
                or len(returned.get(out.id, ())) != 1 or uses[out.id][-1] != (i, 12, 0, "w")
                or meta.role != "const" or uses[meta.id] != [(i, 10, 0, "r")]
                or not meta.data or len(meta.data) < 36):
            continue
        row, slot, offset, access = life[-2]
        writer = ir.steps[row]
        if (row >= i or offset or access != "w" or not (
                (slot == 8 and writer.kernel_name.startswith("custom_kernel_gated_delta_step__"))
                or (slot == 20 and writer.kernel_name.startswith("custom_kernel_mtplx_gdn_rows_fused_")))):
            continue
        batch, _, _, heads, dk, dv, _, _, flags = struct.unpack_from("<9I", meta.data)
        o, = returned[out.id]
        before, result = ir.inputs[pre.index], ir.outputs[o]
        if (flags != 15 or result.shape != (batch, heads, dv, dk)
                or before.shape != result.shape or before.dtype != result.dtype
                or result.offset or not result.flags & 2 or min(post.nbytes, out.nbytes) < result.nbytes):
            continue
        # The unused post slot gets a read-only binding, never an alias of the
        # writable output. Keep the recorded ordering edge as well.
        ir.buffers.append(BufferIR(fresh, "output", result.nbytes, o))
        ir.outputs[o] = replace(result, buffer=fresh)
        ir.output_alias.pop(o, None)
        writer.bindings = [(j, fresh if j == slot else b, off, rw) for j, b, off, rw in writer.bindings]
        commit.bindings[8] = (8, pre.id, 0, "r")
        commit.bindings[12] = (12, fresh, 0, "w")
        meta.data = meta.data[:32] + struct.pack("<I", flags | 16) + meta.data[36:]
        commit.barrier_before = True
        fresh += 1
    if fresh > first:
        _settle_roles(ir)


def _settle_roles(ir: ProgramIR) -> None:
    """After arrays have moved: buffers nobody uses go, and the others say what they still are."""
    used, written = set(), set()
    for step in ir.steps:
        for _, buf, _, access in step.accesses():
            (written if access == "w" else used).add(buf)
    returned = {array.buffer for array in ir.outputs}
    for buf in ir.buffers:
        if buf.role == "output" and buf.id not in returned:
            buf.role, buf.index = "temp", -1
        buf.clobbered = buf.clobbered and buf.id in written
    ir.buffers = [buf for buf in ir.buffers if buf.role != "temp" or buf.id in used | written]
