"""Replay a kept recurrent prefix and detach its convolution tail in one launch."""

import mlx.core as mx

from . import launch_cuts
from .expert_block.products import same

CUT = "dense_tape_commit"
_checked = {}


def _probe():
    from mtplx.gdn_capture import _linear_gated_delta_from_conv_tape_replay as replay

    meta = dict(head_k_dim=128, head_v_dim=128, num_k_heads=1, num_v_heads=2, key_dim=128, conv_dim=512)
    dt = mx.float16
    tape = mx.ones((1, 2, 2, 128), dtype=mx.float32)
    conv = mx.random.normal((1, 2, 512), key=mx.random.key(4)).astype(dt)
    scale = mx.full((1, 2, 2), 0.75, dtype=mx.float32)
    state = mx.zeros((1, 2, 128, 128), dtype=mx.float32)
    tail = mx.random.normal((1, 3, 1024), key=mx.random.key(9)).astype(dt)[:, :, ::2]
    args = (tape, conv, scale, state, meta)
    output = replay(*args, steps=1, window=tail)
    stock = replay(*args, steps=1)
    if output is None or stock is None or not same(stock, output[0]) or not same(tail, output[1]):
        return "the kept state or the independent tail differs"
    return None


launch_cuts.register(CUT, "A", "write the convolution tail in the kept-prefix tape replay", _probe)


def commit(capture, window, steps):
    from mtplx.gdn_capture import _linear_gated_delta_from_conv_tape_replay as replay

    if not launch_cuts.serves(CUT):
        return None
    meta = capture["gdn_meta"]
    tape, conv, rate, state = (capture[name] for name in ("tape", "conv_out", "g", "state_in"))
    b, rows, channels = conv.shape
    hv, dv, dk = (meta[k] for k in ("num_v_heads", "head_v_dim", "head_k_dim"))
    hk = meta["num_k_heads"]
    if (
        conv.dtype not in (mx.float16, mx.bfloat16)
        or b != 1
        or hk <= 0 or hv < hk or hv % hk
        or dk % 32 or dv <= 0
        or meta["key_dim"] != hk * dk or channels != 2 * hk * dk + hv * dv
        or meta["conv_dim"] != channels
        or rows not in launch_cuts.DECODE_WIDTHS
        or window.dtype != conv.dtype
        or window.ndim != 3
        or window.shape[0] != b
        or window.shape[2] != channels
        or tape.shape != (b, rows, hv, dv)
        or rate.shape != (b, rows, hv)
        or state.shape != (b, hv, dv, dk)
        or not 1 <= steps <= rows
    ):
        launch_cuts.declined(CUT, "incompatible tape or convolution window")
        return None
    key = (
        conv.shape,
        window.shape,
        state.shape,
        hk,
        steps,
        conv.dtype,
        state.dtype,
        rate.dtype,
        tape.dtype,
    )
    verdict = _checked.get(key)
    if verdict:
        launch_cuts.declined(CUT, verdict)
        return None
    args = tape, conv, rate, state, meta
    if verdict is None:
        try:
            output = replay(*args, steps=steps, window=window)
            reference = replay(*args, steps=steps)
            why = (
                ""
                if output is not None
                and reference is not None
                and same(reference, output[0])
                and same(window, output[1])
                else "first-use tape state or convolution window differs"
            )
        except (RuntimeError, ValueError) as exc:
            why = f"first-use tape check: {type(exc).__name__}: {exc}"
        _checked[key] = why
        if why:
            launch_cuts.declined(CUT, why)
            return None
    else:
        output = replay(*args, steps=steps, window=window)
    launch_cuts.engaged(CUT)
    return output
