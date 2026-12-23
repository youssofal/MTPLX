"""Headquarter-layout tape-capture kernel for the GDN verify recurrence.

Same I/O contract and arithmetic chain as
``mtplx_linear_gated_delta_from_conv_tape_v1`` (gdn_capture.py), different
execution allocation, following the A3B G3 "C1 headquarter" redesign that
measured 3.04x over the TGY layout at identical numerics:

  * incumbent: grid (32, Dv, B*Hv), tg (32, tgy, 1) -> Dv/tgy threadgroups per
    head, ONE dv row per simdgroup, q/k norm recomputed by every threadgroup
    (Dv/tgy times per head), two dependent simd_sums back-to-back per row.
  * here: grid (Simds*32, Quarters, B*Hv), tg (Simds*32, 1, 1) -> Quarters
    threadgroups per head, each simdgroup owns RPS = Dv/Quarters/Simds dv rows
    with the running fp32 state resident in registers, row-level ILP between
    the two simd_sum reductions, q/k norm computed once per threadgroup
    (Quarters times per head), one producer barrier per step plus a WAR
    barrier only when a next timestep exists.

Bit-exactness contract (must match the incumbent verbatim):
  * q/k rms-norm: per-lane 4 sequential fp32 square-adds -> simd_sum ->
    precise::rsqrt(sum/Dk + 1e-6) -> InT round -> *scale -> InT double round,
    identical lane->dk slice map (lane owns elements 4*lane .. 4*lane+3).
  * recurrence per dv row: state *= g; kv = sum(state*k) via 4 sequential
    adds + simd_sum; delta = (v - kv) * beta; state += k*delta; y = sum
    (state*q) same order; tape stores fp32 delta; state rounds through StT
    between steps; final_state written once after the T loop.

g/beta arrive precomputed ([B,T,Hv]) exactly as the incumbent takes them.
"""

from __future__ import annotations

import mlx.core as mx

from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

_SOURCE = _METAL["_SOURCE"]


def _make_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="mtplx_linear_gated_delta_from_conv_tape_headquarter_v1",
        input_names=["conv_out", "g", "beta", "state_in", "T"],
        output_names=["y", "final_state", "tape"],
        source=_SOURCE,
    )


_KERNEL = _make_kernel()

_SIMDS = 8
_QUARTERS = 4


def headquarter_tape_capture(
    conv_out: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
    gdn,
):
    """Drop-in alternative to the incumbent tape launch; None if ineligible."""
    if _KERNEL is None:
        return None
    B, T, conv_dim = conv_out.shape
    if int(conv_dim) != int(gdn.conv_dim):
        return None
    Dk = int(gdn.head_k_dim)
    Dv = int(gdn.head_v_dim)
    Hk = int(gdn.num_k_heads)
    Hv = int(gdn.num_v_heads)
    if Dk % 32 != 0:
        return None
    qsize = Dv // _QUARTERS
    if Dv % _QUARTERS != 0 or qsize % _SIMDS != 0:
        return None
    if Hv % Hk != 0:
        return None
    input_type = conv_out.dtype
    state_type = state.dtype
    return _KERNEL(
        inputs=[conv_out, g, beta, state, T],
        template=[
            ("InT", input_type),
            ("StT", state_type),
            ("Dk", Dk),
            ("Dv", Dv),
            ("Hk", Hk),
            ("Hv", Hv),
            ("KeyDim", int(gdn.key_dim)),
            ("ConvDim", int(gdn.conv_dim)),
            ("Quarters", _QUARTERS),
            ("Simds", _SIMDS),
        ],
        grid=(_SIMDS * 32, _QUARTERS, B * Hv),
        threadgroup=(_SIMDS * 32, 1, 1),
        output_shapes=[(B, T, Hv, Dv), (B, Hv, Dv, Dk), (B, T, Hv, Dv)],
        output_dtypes=[input_type, state_type, mx.float32],
    )
