"""The two MTP input normalizations in the order the draft projection consumes."""

import mlx.core as mx
import mlx.nn as nn

from . import launch_cuts, paired_norm
from .first_use import Mismatch

CUT = "draft_input_norms"


def stock(mtp, embedding, hidden, order):
    e = mtp.pre_fc_norm_embedding(embedding)
    h = mtp.pre_fc_norm_hidden(hidden)
    return mx.concatenate([e, h] if order == "embedding_hidden" else [h, e], axis=-1)


def joined(mtp, embedding, hidden, order):
    first, second = mtp.pre_fc_norm_embedding, mtp.pre_fc_norm_hidden
    if order != "embedding_hidden":
        embedding, hidden, first, second = hidden, embedding, second, first
    return paired_norm.join("mtplx_draft_input_norms", embedding, hidden, first.weight, second.weight,
                            first.eps, 1, 1, first_stride=first.weight.size, head_major=False)


def install(mtp, proofs):
    if mtp is None or not launch_cuts.serves(CUT):
        return
    e, h = mtp.pre_fc_norm_embedding, mtp.pre_fc_norm_hidden
    if (type(e) is not nn.RMSNorm or type(h) is not nn.RMSNorm or e.eps != h.eps
            or e.weight.shape != h.weight.shape or e.weight.ndim != 1 or e.weight.dtype != h.weight.dtype
            or e.weight.dtype not in (mx.bfloat16, mx.float16)
            or e.weight.size % 128 or not 128 <= e.weight.size <= 4096):
        launch_cuts.declined(CUT, "draft norm type, width or epsilon")
        return
    width, dtype = e.weight.size, e.weight.dtype
    allowed = set()
    for rows in launch_cuts.DECODE_WIDTHS:
        keys = mx.random.split(mx.random.key(9850 + rows), 2)
        inputs = [mx.random.normal((1, rows, width), key=k).astype(dtype) for k in keys]

        def stock(x, y):
            return mx.concatenate([e(x), h(y)], axis=-1)

        def prove():
            x, y = inputs
            for order in ("embedding_hidden", "hidden_embedding"):
                def original(a, b):
                    return stock(a, b) if order == "embedding_hidden" else mx.concatenate([h(b), e(a)], axis=-1)
                def combined(a, b):
                    return joined(mtp, a, b, order)
                for before, after in ((original, combined), (mx.compile(original), mx.compile(combined))):
                    for a, b in ((x, y), (x * 32, y * 3)):
                        if not launch_cuts.bits_equal(before(a, b), after(a, b)):
                            return None, Mismatch(f"draft normalization differs for {order}")
            return True, None

        plan, why = proofs.decide(CUT, [width, str(dtype), e.eps, rows], prove)
        if plan:
            allowed.add(rows)
        else:
            launch_cuts.declined(CUT, f"install, {rows} rows: {why}")
    mtp._mtplx_draft_norm_widths = frozenset(allowed)


def output(mtp, embedding, hidden, order, *, streams=1):
    widths = getattr(mtp, "_mtplx_draft_norm_widths", None)
    if widths is None or not launch_cuts.requested(CUT):
        return None
    if hidden.ndim != 3 or streams < 1 or hidden.shape[0] != streams or hidden.shape[1] not in launch_cuts.DECODE_WIDTHS:
        launch_cuts.declined(CUT, "draft stream count or row width outside the checked layout")
        return None
    if (hidden.shape != embedding.shape or hidden.dtype != embedding.dtype
            or hidden.shape[-1] != mtp.pre_fc_norm_hidden.weight.size
            or hidden.dtype != mtp.pre_fc_norm_hidden.weight.dtype or hidden.shape[1] not in widths):
        launch_cuts.declined(CUT, "draft inputs outside the proven shape or element type")
        return None
    launch_cuts.engaged(CUT)
    if streams > 1:
        _, rows, width = hidden.shape
        packed = (1, streams * rows, width)
        return joined(mtp, embedding.reshape(packed), hidden.reshape(packed), order).reshape(streams, rows, 2 * width)
    return joined(mtp, embedding, hidden, order)


launch_cuts.register(CUT, "A", "RMS-normalize and concatenate the draft embedding and hidden rows in one launch",
                     lambda: None if mx.metal.is_available() else "no Metal device",
                     bind_hybrid=lambda h: install(getattr(h.text, "mtp", None), h.proofs),
                     replay_markers=("mtplx_draft_input_norms_",))
