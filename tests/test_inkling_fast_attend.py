"""Fast attention core and output (lane L2): bits against RC6's functions, row stability.

GPU tests on synthetic operands at the model's shapes (24 query heads over 8 key/value
heads of 128, extent 1,024). Each case builds a key/value history, hands the committed
part to the fast kernels in the layout of SIGNATURES.md (window ring in physical order
with ``newest``/``count``, or a global bank) plus the panel's own rows, and compares:

* ``attend`` with RC6's ``stock_attention`` per row on that row's chronological keys
  followed by RC6's sigmoid gate (exactly what RC6 runs for decode and for verify);
* ``attention_output`` with the one-row product per row, ``short_conv.reference`` and the
  residual add (or the boundary form);
* every row of a panel with an independent one-row call on the state with the earlier
  panel rows committed.
"""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

if not mx.metal.is_available():  # pragma: no cover - CPU-only machines
    pytest.skip("the fast attention kernels need a Metal GPU", allow_module_level=True)

from mtplx.models.inkling import short_conv  # noqa: E402
from mtplx.models.inkling.attention import stock_attention  # noqa: E402
from mtplx.models.inkling.fast.attend import (  # noqa: E402
    FusedAttentionDeclined,
    attend,
    decline_reason,
    reduction_plan,
)
from mtplx.models.inkling.fast.attn_output import attention_output  # noqa: E402


def _clipped(shape, limit, key):
    v = mx.random.normal(shape, key=key) * 2.2
    n = mx.linalg.norm(v, axis=-1, keepdims=True)
    return (v * mx.minimum(1.0, limit / (n + 1e-6))).astype(mx.bfloat16)


def _setup(length, rows, seed):
    keys = mx.random.split(mx.random.key(seed), 12)
    k = _clipped((1, 8, length, 128), 22.6, keys[0])
    v = mx.fast.rms_norm(mx.random.normal((1, 8, length, 128), key=keys[1]), None, 1e-6).astype(mx.bfloat16)
    q = _clipped((1, rows, 24, 128), 22.6, keys[2])
    rel = _clipped((1, rows, 24, 16), 8.0, keys[3])
    sink = (mx.random.normal((1, rows, 24), key=keys[4]) * 3.0).astype(mx.bfloat16)
    gate = (mx.random.normal((1, rows, 3072), key=keys[5]) * 2.0).astype(mx.bfloat16)
    x = (mx.random.normal((1, rows, 2304), key=keys[6]) * 1.5).astype(mx.bfloat16)
    tail = (mx.random.normal((1, 3, 2304), key=keys[7]) * 0.8).astype(mx.bfloat16).astype(mx.float32)
    basis = (mx.random.normal((16, 1024), key=keys[8]) * 0.3).astype(mx.bfloat16)
    out = (mx.random.normal((2304, 3072), key=keys[9]) * 0.02).astype(mx.bfloat16)
    conv = (mx.random.normal((2304, 1, 4), key=keys[10]) * 0.5).astype(mx.bfloat16)[:, 0, :].T.astype(mx.float32)
    mx.eval(k, v, q, rel, sink, gate, x, tail, basis, out, conv)
    return k, v, (q, rel, sink, gate, x, tail), (basis, out, conv)


def _committed(k, v, pos, window, rot):
    if window:
        count = min(pos, 1024)
        kr = mx.zeros((1, 8, 1024, 128), mx.bfloat16)
        vr = mx.zeros((1, 8, 1024, 128), mx.bfloat16)
        if count:
            slots = mx.array((np.arange(pos - count, pos) + rot) % 1024, mx.int32)
            kr[:, :, slots, :] = k[:, :, pos - count:pos]
            vr[:, :, slots, :] = v[:, :, pos - count:pos]
        return kr, vr, count, ((pos - 1 + rot) % 1024) if count else 0
    cap = -(-(pos + 32) // 2048) * 2048
    kb = mx.zeros((1, 8, cap, 128), mx.bfloat16)
    vb = mx.zeros((1, 8, cap, 128), mx.bfloat16)
    if pos:
        kb[:, :, :pos] = k[:, :, :pos]
        vb[:, :, :pos] = v[:, :, :pos]
    return kb, vb, pos, 0


def _fast(k, v, pos, inputs, weights, window, boundary, rot):
    q, rel, sink, gate, x, tail = inputs
    rows = q.shape[1]
    kc, vc, count, newest = _committed(k, v, pos, window, rot)
    hg = attend(q, rel, sink, gate, k[:, :, pos:pos + rows], v[:, :, pos:pos + rows], kc, vc,
                count, newest, pos, weights[0], window=window)
    partial, conv_rows = attention_output(hg, weights[1], weights[2], tail, x, boundary=boundary)
    mx.eval(hg, partial, conv_rows)
    return hg, partial, conv_rows


def _rc6(k, v, pos, inputs, weights, window, boundary):
    q, rel, sink, gate, x, tail = inputs
    basis, out, conv = weights
    rows = q.shape[1]
    prof = rel @ basis.astype(rel.dtype)
    heads = []
    for r in range(rows):
        P = pos + r
        begin = max(0, P - 1023) if window else 0
        h = stock_attention(q[:, r:r + 1].transpose(0, 2, 1, 3), k[:, :, begin:P + 1], v[:, :, begin:P + 1],
                            prof[:, r:r + 1], sink[:, r:r + 1], 1024 if window else 0)
        heads.append(h.transpose(0, 2, 1, 3).reshape(1, 1, -1))
    h = mx.concatenate(heads, axis=1)
    hg = (h.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(h.dtype)
    attn = mx.concatenate([hg[:, r:r + 1] @ out.T for r in range(rows)], axis=1)
    conv_out, _, _ = short_conv.reference(attn, tail, conv, None, False)
    partial = conv_out.astype(mx.float32)
    if not boundary:
        partial = partial + x.astype(mx.float32)
    mx.eval(hg, partial, attn)
    return hg, partial, attn.astype(mx.float32)


def _same(a, b):
    word = mx.uint16 if a.dtype == mx.bfloat16 else mx.uint32
    return bool(mx.array_equal(a.view(word), b.view(word)).item())


CASES = [
    # (window, boundary, history, rows, ring rotation)
    (True, False, 0, 1, 0),        # first token: no history
    (True, False, 300, 3, 0),      # window before fill, single-pass reduction
    (True, True, 1021, 4, 700),    # rows on both sides of the two-pass threshold
    (True, False, 1500, 5, 1023),  # full window, ring wrapped
    (False, False, 300, 2, 0),
    (False, False, 1022, 4, 0),    # global rows crossing the two-pass threshold
    (False, False, 4142, 8, 0),
]


@pytest.mark.parametrize("window,boundary,history,rows,rot", CASES)
def test_bits_against_rc6_and_row_stability(window, boundary, history, rows, rot, monkeypatch):
    # Class-A bit-exactness tests pin the scalar/tile attend.py path (attend_nax is Class-C, tested below).
    monkeypatch.setenv("MTPLX_INKLING_ATTEND_NAX", "0")
    k, v, inputs, weights = _setup(history + rows, rows, seed=history * 31 + rows)
    hg, partial, conv_rows = _fast(k, v, history, inputs, weights, window, boundary, rot)
    ref_hg, ref_partial, ref_rows = _rc6(k, v, history, inputs, weights, window, boundary)
    assert _same(hg, ref_hg), "attention result differs from RC6"
    assert _same(partial, ref_partial), "partial differs from RC6"
    assert _same(conv_rows, ref_rows), "convolution rows differ from RC6"
    q, rel, sink, gate, x, tail = inputs
    for r in range(rows):
        hist = mx.concatenate([tail, conv_rows[:, :r]], axis=1)[:, -3:] if r else tail
        one = (q[:, r:r + 1], rel[:, r:r + 1], sink[:, r:r + 1], gate[:, r:r + 1], x[:, r:r + 1], hist)
        h1, p1, c1 = _fast(k, v, history + r, one, weights, window, boundary, rot)
        assert _same(h1, hg[:, r:r + 1]) and _same(p1, partial[:, r:r + 1]) and _same(c1, conv_rows[:, r:r + 1]), \
            f"row {r} of a {rows}-row panel differs from its one-row step"


def _expected_plan():
    tail = str(mx.device_info()["architecture"])[-1:]
    return {"s": (1024, 64), "d": (1024, 128)}.get(tail, (4096, 32))


def test_plan_is_mlx_s_own_for_this_device_and_override(monkeypatch):
    """MLX 0.32.2's rule for RC6's call (3 simdgroups): one tuple per GPU family, replaced by
    MLX_SDPA_BLOCKS > 0 rounded up to a multiple of 32, parsed with atoi on every call."""
    monkeypatch.delenv("MLX_SDPA_BLOCKS", raising=False)
    expected = _expected_plan()
    assert reduction_plan() == expected
    for text, blocks in (("128", 128), ("100", 128), ("32", 32), ("1", 32), (" 64x", 64), ("+96", 96)):
        monkeypatch.setenv("MLX_SDPA_BLOCKS", text)
        assert reduction_plan() == (expected[0], blocks), text
    for text in ("0", "-64", "abc", ""):
        monkeypatch.setenv("MLX_SDPA_BLOCKS", text)
        assert reduction_plan() == expected, text


def test_fused_route_qualifies_here_and_declines_a_reduction_it_does_not_serve(monkeypatch):
    monkeypatch.delenv("MLX_SDPA_BLOCKS", raising=False)
    assert decline_reason(mx.bfloat16) is None
    monkeypatch.setenv("MLX_SDPA_BLOCKS", "512")
    assert decline_reason(mx.bfloat16) == "blocks_512"
    k, v, inputs, weights = _setup(40, 1, seed=2)
    q, rel, sink, gate, x, tail = inputs
    with pytest.raises(FusedAttentionDeclined):
        attend(q, rel, sink, gate, k[:, :, 39:], v[:, :, 39:], k[:, :, :39], v[:, :, :39], 39, 0, 39,
               weights[0], window=False)


def test_block_override_changes_bits_and_the_fused_route_follows_it(monkeypatch):
    """The review's case: 4,096 equal logits (sink included), one value component 1, 1/256,
    1/256 at positions 0, 1, 64. Where keys 0 and 64 share a block their bf16 partial drops
    the 1/256; with a block each it survives. The fused route equals RC6 under both."""
    history, rows = 4094, 1
    k, v, inputs, weights = _setup(history + rows, rows, seed=4)
    q, rel, sink, gate, x, tail = inputs
    q, rel, sink = mx.zeros_like(q), mx.zeros_like(rel), mx.zeros_like(sink)
    gate = mx.full(gate.shape, 30.0, gate.dtype)
    v = mx.zeros_like(v)
    v[0, 0, 0, 0] = 1.0
    v[0, 0, 1, 0] = 1.0 / 256
    v[0, 0, 64, 0] = 1.0 / 256
    case = (q, rel, sink, gate, x, tail)
    default_blocks = _expected_plan()[1]
    outs = []
    for blocks in (None, 64 if default_blocks == 128 else 128):
        if blocks is None:
            monkeypatch.delenv("MLX_SDPA_BLOCKS", raising=False)
        else:
            monkeypatch.setenv("MLX_SDPA_BLOCKS", str(blocks))
        hg, _, _ = _fast(k, v, history, case, weights, False, False, 0)
        ref, _, _ = _rc6(k, v, history, case, weights, False, False)
        assert _same(hg, ref), f"fused attention differs from RC6 with MLX_SDPA_BLOCKS={blocks}"
        outs.append(hg)
    assert not _same(outs[0], outs[1]), "the example no longer separates the two reductions"


def test_rejects_panels_outside_the_served_widths():
    k, v, inputs, weights = _setup(40, 1, seed=1)
    q, rel, sink, gate, x, tail = inputs
    with pytest.raises(ValueError):
        attend(mx.zeros((1, 33, 24, 128), mx.bfloat16), rel, sink, gate, k, v, k, v, 0, 0, 0, weights[0],
               window=True)


# ---------------------------------------------------------------- class C global attention

from mtplx.models.inkling.fast.attend import attend_c  # noqa: E402


@pytest.mark.parametrize("history,rows", [(300, 1), (1500, 3), (2100, 5), (4142, 8), (2047, 6), (1023, 7)])
def test_class_c_is_row_stable_capacity_free_and_close_to_rc6(history, rows):
    """Bounded rounding against RC6, but every row equals its one-row call bit for bit and
    the bits do not depend on the bank's capacity."""
    k, v, inputs, weights = _setup(history + rows, rows, seed=history + 7 * rows)
    q, rel, sink, gate, x, tail = inputs
    kc, vc, count, newest = _committed(k, v, history, False, 0)
    hg = attend_c(q, rel, sink, gate, k[:, :, history:history + rows], v[:, :, history:history + rows],
                  kc, vc, count, newest, history, weights[0], window=False)
    ref, _, _ = _rc6(k, v, history, inputs, weights, False, False)
    mx.eval(hg, ref)
    d = mx.abs(hg.astype(mx.float32) - ref.astype(mx.float32))
    assert float(mx.max(d).item()) <= 0.03 and float(mx.mean(d).item()) <= 1e-3
    big_k = mx.zeros((1, 8, kc.shape[2] + 4096, 128), mx.bfloat16)
    big_v = mx.zeros((1, 8, kc.shape[2] + 4096, 128), mx.bfloat16)
    big_k[:, :, :kc.shape[2]] = kc
    big_v[:, :, :kc.shape[2]] = vc
    hb = attend_c(q, rel, sink, gate, k[:, :, history:history + rows], v[:, :, history:history + rows],
                  big_k, big_v, count, newest, history, weights[0], window=False)
    assert _same(hb, hg), "class C bits depend on the bank capacity"
    for r in range(rows):
        kc1, vc1, c1, n1 = _committed(k, v, history + r, False, 0)
        h1 = attend_c(q[:, r:r + 1], rel[:, r:r + 1], sink[:, r:r + 1], gate[:, r:r + 1],
                      k[:, :, history + r:history + r + 1], v[:, :, history + r:history + r + 1],
                      kc1, vc1, c1, n1, history + r, weights[0], window=False)
        assert _same(h1, hg[:, r:r + 1]), f"class C row {r} of {rows} differs from its one-row call"


@pytest.mark.parametrize("history,rows", [(4142, 9), (2100, 16), (4142, 25), (1500, 32)])
def test_class_c_serves_copy_panels_row_stable(history, rows):
    """Copy panels (9 to 32 rows) in the class C order: close to RC6, and rows 0, middle and last
    equal their one-row calls bit for bit (the one-token step and the copy round share one law)."""
    k, v, inputs, weights = _setup(history + rows, rows, seed=history + 11 * rows)
    q, rel, sink, gate, x, tail = inputs
    kc, vc, count, newest = _committed(k, v, history, False, 0)
    hg = attend_c(q, rel, sink, gate, k[:, :, history:history + rows], v[:, :, history:history + rows],
                  kc, vc, count, newest, history, weights[0], window=False)
    ref, _, _ = _rc6(k, v, history, inputs, weights, False, False)
    mx.eval(hg, ref)
    d = mx.abs(hg.astype(mx.float32) - ref.astype(mx.float32))
    assert float(mx.max(d).item()) <= 0.03 and float(mx.mean(d).item()) <= 1e-3
    for r in (0, rows // 2, rows - 1):
        kc1, vc1, c1, n1 = _committed(k, v, history + r, False, 0)
        h1 = attend_c(q[:, r:r + 1], rel[:, r:r + 1], sink[:, r:r + 1], gate[:, r:r + 1],
                      k[:, :, history + r:history + r + 1], v[:, :, history + r:history + r + 1],
                      kc1, vc1, c1, n1, history + r, weights[0], window=False)
        assert _same(h1, hg[:, r:r + 1]), f"class C row {r} of {rows} differs from its one-row call"


def test_class_c_switch_takes_long_global_banks_only(monkeypatch):
    """Default-on MTPLX_INKLING_ATTEND_C: a global visit whose bank holds ATTEND_C_FROM rows or
    more takes attend_c; a shorter bank and every window visit keep the class A path; =0 rolls back."""
    from mtplx.models.inkling.fast import attend as fast_attend

    # Disable NAX intercept (W=2..16) so the ATTEND_C switch is directly exercised.
    monkeypatch.setenv("MTPLX_INKLING_ATTEND_NAX", "0")

    history, rows = 600, 4
    k, v, inputs, weights = _setup(history + rows, rows, seed=99)
    q, rel, sink, gate, x, tail = inputs
    kc, vc, count, newest = _committed(k, v, history, False, 0)
    long_k = mx.zeros((1, 8, fast_attend.ATTEND_C_FROM, 128), mx.bfloat16)
    long_v = mx.zeros((1, 8, fast_attend.ATTEND_C_FROM, 128), mx.bfloat16)
    long_k[:, :, :kc.shape[2]] = kc
    long_v[:, :, :kc.shape[2]] = vc
    panel = (q, rel, sink, gate, k[:, :, history:history + rows], v[:, :, history:history + rows])
    monkeypatch.setenv("MTPLX_INKLING_ATTEND_C", "0")
    assert not fast_attend.attend_c_enabled()
    exact_long = attend(*panel, long_k, long_v, count, newest, history, weights[0], window=False)
    exact_short = attend(*panel, kc, vc, count, newest, history, weights[0], window=False)
    class_c = attend_c(*panel, long_k, long_v, count, newest, history, weights[0], window=False)
    monkeypatch.delenv("MTPLX_INKLING_ATTEND_C", raising=False)
    assert fast_attend.attend_c_enabled()
    switched_long = attend(*panel, long_k, long_v, count, newest, history, weights[0], window=False)
    switched_short = attend(*panel, kc, vc, count, newest, history, weights[0], window=False)
    wk, wv, wcount, wnewest = _committed(k, v, history, True, 0)
    window_off = attend(*panel, wk, wv, wcount, wnewest, history, weights[0], window=True)
    mx.eval(exact_long, exact_short, class_c, switched_long, switched_short, window_off)
    assert _same(switched_long, class_c) and not _same(switched_long, exact_long)
    assert _same(switched_short, exact_short) and _same(exact_long, exact_short)
    monkeypatch.setenv("MTPLX_INKLING_ATTEND_C", "0")
    window_ref = attend(*panel, wk, wv, wcount, wnewest, history, weights[0], window=True)
    assert _same(window_off, window_ref)


@pytest.mark.parametrize("history,rows,rot", [(300, 1, 0), (1021, 3, 700), (1500, 8, 1023)])
def test_one_launch_window_equals_the_default_path(history, rows, rot, monkeypatch):
    """The one-launch window kernel (3 launches a visit) gives the default path's bits."""
    monkeypatch.setenv("MTPLX_INKLING_ATTEND_NAX", "0")
    k, v, inputs, weights = _setup(history + rows, rows, seed=history + rows)
    q, rel, sink, gate, x, tail = inputs
    kc, vc, count, newest = _committed(k, v, history, True, rot)
    args = (q, rel, sink, gate, k[:, :, history:history + rows], v[:, :, history:history + rows],
            kc, vc, count, newest, history, weights[0])
    two = attend(*args, window=True)
    one = attend(*args, window=True, one_launch_window=True)
    mx.eval(two, one)
    assert _same(one, two)


@pytest.mark.parametrize("history,rows,order", [(2100, 1, True), (4142, 3, True), (4142, 8, True), (8190, 5, True),
                                                (6000, 2, True), (4142, 2, 2), (6000, 4, 1)])
def test_long_history_order_equals_mlx_order_and_rc6(history, rows, order):
    """The exact long-history tile orders (global visits) give MLX's per-key order bit for bit,
    and RC6's attention; every row equals its one-row call (which takes its own width's order)."""
    k, v, inputs, weights = _setup(history + rows, rows, seed=history * 3 + rows)
    q, rel, sink, gate, x, tail = inputs
    kc, vc, count, newest = _committed(k, v, history, False, 0)
    args = (q, rel, sink, gate, k[:, :, history:history + rows], v[:, :, history:history + rows],
            kc, vc, count, newest, history, weights[0])
    tiles = attend(*args, window=False, long=order)
    mlx_order = attend(*args, window=False, long=False)
    ref, _, _ = _rc6(k, v, history, inputs, weights, False, False)
    mx.eval(tiles, mlx_order, ref)
    assert _same(tiles, mlx_order), "the tile order differs from MLX's order"
    assert _same(tiles, ref), "the tile order differs from RC6"
    for r in range(rows):
        kc1, vc1, c1, n1 = _committed(k, v, history + r, False, 0)
        h1 = attend(q[:, r:r + 1], rel[:, r:r + 1], sink[:, r:r + 1], gate[:, r:r + 1],
                    k[:, :, history + r:history + r + 1], v[:, :, history + r:history + r + 1],
                    kc1, vc1, c1, n1, history + r, weights[0], window=False, long=True)
        assert _same(h1, tiles[:, r:r + 1]), f"row {r} of {rows} differs from its one-row call"


@pytest.mark.parametrize("history,rows", [(4142, 9), (2100, 16), (8190, 25), (4142, 32), (20000, 25), (300, 12)])
def test_copy_panels_take_the_tile_order_in_row_groups(history, rows, monkeypatch):
    """Global visits of 9 to 32 rows (a copy round's verify) in row groups: the tile order, the
    per-key order in one threadgroup (the route they replace) and RC6's attention give the same
    bits, and every row equals its one-row call."""
    monkeypatch.setenv("MTPLX_INKLING_ATTEND_NAX", "0")
    k, v, inputs, weights = _setup(history + rows, rows, seed=history * 7 + rows)
    q, rel, sink, gate, x, tail = inputs
    kc, vc, count, newest = _committed(k, v, history, False, 0)
    args = (q, rel, sink, gate, k[:, :, history:history + rows], v[:, :, history:history + rows],
            kc, vc, count, newest, history, weights[0])
    grouped = attend(*args, window=False)
    one_group = attend(*args, window=False, grouped=False)
    grouped_per_key = attend(*args, window=False, long=False)
    ref, _, _ = _rc6(k, v, history, inputs, weights, False, False)
    mx.eval(grouped, one_group, grouped_per_key, ref)
    assert _same(grouped, one_group), "row groups differ from the one-threadgroup panel"
    assert _same(grouped, grouped_per_key), "the grouped tile order differs from the grouped per-key order"
    assert _same(grouped, ref), "the grouped panel differs from RC6"
    for r in (0, rows // 2, rows - 1):
        kc1, vc1, c1, n1 = _committed(k, v, history + r, False, 0)
        h1 = attend(q[:, r:r + 1], rel[:, r:r + 1], sink[:, r:r + 1], gate[:, r:r + 1],
                    k[:, :, history + r:history + r + 1], v[:, :, history + r:history + r + 1],
                    kc1, vc1, c1, n1, history + r, weights[0], window=False)
        assert _same(h1, grouped[:, r:r + 1]), f"row {r} of {rows} differs from its one-row call"


@pytest.mark.parametrize("history,rows", [(0, 9), (0, 12), (0, 15), (0, 16), (300, 12), (1021, 16)])
@pytest.mark.parametrize("window", [True, False])
def test_attend_nax_gated_dynamic_widths_match_rc6(history, rows, window, monkeypatch):
    """Regression guard for attend_nax direct epilogue (NSPLITS=1, W in 9..15, bfloat16, HAS_GATE=True):
    verifies both direct (history<=256) and split-K (history>256) paths match RC6 tightly."""
    from mtplx.models.inkling.fast import attend_nax

    monkeypatch.delenv("MTPLX_INKLING_ATTEND_NAX", raising=False)
    if not attend_nax.available():
        pytest.skip("attend_nax requires Metal 4.0 NAX GPU")
    k, v, inputs, weights = _setup(history + rows, rows, seed=history * 13 + rows + int(window))
    hg, _, _ = _fast(k, v, history, inputs, weights, window, False, 0)
    ref_hg, _, _ = _rc6(k, v, history, inputs, weights, window, False)
    diff = mx.abs(hg.astype(mx.float32) - ref_hg.astype(mx.float32))
    assert float(mx.max(diff).item()) <= 0.03 and float(mx.mean(diff).item()) <= 1e-3
