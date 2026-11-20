"""Write a verified key or value window with the same Metal dispatch for owned and shared storage."""
from collections import defaultdict

import mlx.core as mx

from mtplx.engine import runtime
from . import launch_cuts
from .first_use import Mismatch

CUT = "verify_history_rows"


def _probe():
    if not runtime.available() or not hasattr(runtime.native_module(), "write_history_rows"):
        return "the loaded native module has no history-row writer"
    return None


def _prove(dtype, heads, width, count, write):
    # The native operation copies 16-bit payloads. Include NaNs and signed
    # zeros without converting them through floating point.
    capacity = max(32, count * 4)
    def bits(shape, seed):
        return mx.random.randint(0, 65536, shape, key=mx.random.key(seed)).astype(mx.uint16).view(dtype)
    history = bits((1, heads, capacity, width), 47)
    patch = bits((1, count, heads, width), 73).transpose(0, 2, 1, 3)
    for bank in (history, bits((1, capacity, heads, width), 81).transpose(0, 2, 1, 3)):
        for start in (0, capacity // 2, capacity - count):
            pos = mx.array(start, mx.int32)
            expected = mx.slice_update(bank, patch, pos, axes=(2,))
            actual = write(bank, patch, pos)
            if not launch_cuts.bits_equal(expected, actual):
                return None, Mismatch(f"history bits differ at row {start}")
    return True, None


def install(attentions, proofs):
    if not launch_cuts.serves(CUT):
        return
    write = runtime.native_module().write_history_rows
    groups = defaultdict(list)
    for attn in attentions:
        norm = getattr(getattr(attn, "q_norm", None), "weight", None)
        heads = getattr(attn, "num_key_value_heads", 0)
        if norm is None or norm.dtype not in (mx.bfloat16, mx.float16) or norm.size % 4 or not heads:
            launch_cuts.declined(CUT, "the key/value geometry does not contain complete 16-bit vectors")
            continue
        groups[norm.dtype, int(heads), int(norm.size)].append(attn)
    for (dtype, heads, width), modules in groups.items():
        widths = set()
        for rows in launch_cuts.DECODE_WIDTHS:
            passed, why = proofs.decide(CUT, [str(dtype), heads, width, rows],
                                       lambda: _prove(dtype, heads, width, rows, write))
            if passed:
                widths.add(rows)
            else:
                launch_cuts.declined(CUT, f"{rows} history rows: {why}")
        for attn in modules:
            attn._mtplx_history_writer = (dtype, heads, width, frozenset(widths), write)


def writer(attn, keys, values, new_keys, new_values, offset):
    bound = getattr(attn, "_mtplx_history_writer", None)
    if bound is None or not launch_cuts.requested(CUT):
        return None
    dtype, heads, width, widths, write = bound
    if (new_keys.ndim != 4 or new_keys.shape != new_values.shape or keys.ndim != 4
            or keys.shape != values.shape or keys.shape[:2] != (1, heads) or keys.shape[3] != width
            or new_keys.shape[:2] != (1, heads) or new_keys.shape[3] != width
            or new_keys.shape[2] not in widths or new_keys.shape[2] > keys.shape[2]
            or any(a.dtype != dtype for a in (keys, values, new_keys, new_values))
            or not isinstance(offset, mx.array) or offset.dtype != mx.int32 or offset.size != 1 or offset.ndim > 1):
        launch_cuts.declined(CUT, "history storage, incoming rows or tensor offset differ from the proof")
        return None
    launch_cuts.engaged(CUT)
    return write


def _bind(hybrid):
    draft = getattr(hybrid.text, "mtp", None)
    draft_attentions = (layer.self_attn for layer in getattr(draft, "layers", ()) if hasattr(layer, "self_attn"))
    install([*hybrid.attentions, *draft_attentions], hybrid.proofs)


launch_cuts.register(CUT, "A", "write each key and value window with a fixed dispatch across ownership changes",
                     _probe, bind_hybrid=_bind, replay_markers=("mtplx_write_history_rows",))
