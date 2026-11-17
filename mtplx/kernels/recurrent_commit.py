"""A recurrent layer's commit after a verify round, in one launch (launch cut ``recurrent_commit``, class A).

The capture-commit lane commits a round from what the verify forward kept of
each recurrent (gated delta) layer: the tape of the recurrence, the activated
convolution rows, the decay and each row's convolution state
(``gdn_capture.commit_captured_prefix``).  For every layer it runs two
launches, on the host's clock, between one verify forward and the next:

1. a copy of the convolution state after the last kept row;
2. the replay of the recurrence over the kept rows from the state before the
   round (a kernel of ours).

This module runs both as one kernel, in the replay's own partition (eight
state rows a threadgroup, a simdgroup a state row, a lane four key columns),
whose threads also move the convolution state's values.

Sizes are arguments (convolution channels, key width, value heads, value heads
a key head, the convolution state's rows, element types); the captured rows
and the rows kept are read at run time, so one kernel serves every width and
every count of kept rows.

EXACTNESS.  Class A: every bit of the two states equals the two launches':

* the convolution state is moved, never computed;
* the replay is the statements of the replay kernel the lane runs today
  (``gdn_capture``'s tape replay), with its lane layout, reading the same
  captured arrays, so every ``simd_sum`` sees the values that kernel's sees.

Nothing here is trusted from argument alone.  ``install`` proves the kernel
against the two launches for every size of recurrent layer in the model, at
every width from one to six captured rows and every count of kept rows, on
captured arrays of the layer's own shapes and element types.  A case that
differs keeps the two launches and is counted under the cut's name in
``/health``.

Scope: the tape captures of a verify forward (the server's verify core),
batch 1, one to six captured rows, a capture that starts at the round's first
row.  Text and image turns commit the same layers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Optional

import mlx.core as mx

from mtplx.kernels import launch_cuts

CUT = "recurrent_commit"
#: Captured rows of a verify forward: one to six (copy windows).
WIDTHS = (1, 2, 3, 4, 5, 6)
#: The head width the statements are written for (a lane owns four key columns).
HEAD = 128
#: State rows a threadgroup: the replay kernel's.
ROWS_A_GROUP = 8
#: Where the model library defines its modules: the cut serves layers of those classes.
_LIBRARY = "mlx_lm."

#: Sizes proven here -> the widths and kept rows that gave the two launches' bits.
_PROVEN: dict["Sizes", set[tuple[int, int]]] = {}
_REFUSED: dict[tuple["Sizes", int, int], str] = {}
_ENGAGED: set[tuple[int, int]] = set()
_REPORT: dict[str, Any] = {}


@dataclass(frozen=True)
class Sizes:
    conv_dim: int
    key_dim: int
    heads_v: int
    heads_k: int
    keep: int  # rows of convolution state
    dtype: mx.Dtype
    state: mx.Dtype

    def describe(self) -> str:
        return (
            f"{self.conv_dim} convolution channels, {self.heads_v} value heads on {self.heads_k} key heads of "
            f"{HEAD}, {self.keep} rows of convolution state, {self.dtype}"
        )


def _sizes(meta: Any, keep: int, dtype, state) -> Optional[Sizes]:
    """The sizes of a capture's layer from its meta, or None when the kernel does not read that shape."""

    try:
        read = (lambda name: int(meta[name])) if isinstance(meta, dict) else (lambda name: int(getattr(meta, name)))
        conv_dim, key_dim = read("conv_dim"), read("key_dim")
        heads_v, heads_k = read("num_v_heads"), read("num_k_heads")
        head_k, head_v = read("head_k_dim"), read("head_v_dim")
    except (KeyError, AttributeError, TypeError, ValueError):
        return None
    if head_k != HEAD or head_v != HEAD or heads_k <= 0 or heads_v % heads_k != 0 or key_dim != heads_k * HEAD:
        return None
    if conv_dim != 2 * key_dim + heads_v * HEAD or keep <= 0:
        return None
    if dtype not in (mx.bfloat16, mx.float16) or state != mx.float32:
        return None
    return Sizes(conv_dim, key_dim, heads_v, heads_k, int(keep), dtype, state)


# ---------------------------------------------------------------------------
# The kernel
# ---------------------------------------------------------------------------

_SOURCE = r"""
    const uint lane = thread_position_in_threadgroup.x;
    const uint local = thread_position_in_threadgroup.y;
    const uint dv = thread_position_in_grid.y;
    const uint hv = thread_position_in_grid.z;
    const uint hk = hv / (uint)HV_PER_HK;
    const int kept = steps;

    // ---- the convolution state after the last kept row: values moved, never computed ----
    const uint threads = 32u * (uint)HD * (uint)HV;
    const uint first = (hv * (uint)HD + dv) * 32u + lane;
    const size_t from = (size_t)(kept - 1) * (size_t)(KEEP * C);
    for (uint i = first; i < (uint)(KEEP * C); i += threads) {
        conv_state[i] = conv_states[from + i];
    }

    // ---- the replay of the recurrence over the kept rows: the replay kernel's statements ----
    const float inv_scale = 1.0f / metal::sqrt(float(HD));
    const float k_scale = static_cast<float>(static_cast<T>(inv_scale));
    threadgroup float k_shared[HD];

    const size_t srow = ((size_t)hv * HD + dv) * HD + 4u * lane;
    float st[4];
    for (int i = 0; i < 4; ++i) {
        st[i] = static_cast<float>(state_in[srow + (size_t)i]);
    }
    for (int t = 0; t < kept; ++t) {
        const size_t k_at = (size_t)t * C + (size_t)QK + (size_t)hk * HD + 4u * lane;
        if (local == 0u) {
            float k_sum = 0.0f;
            float k_raw[4];
            for (int i = 0; i < 4; ++i) {
                k_raw[i] = static_cast<float>(conv_out[k_at + (size_t)i]);
                k_sum += k_raw[i] * k_raw[i];
            }
            k_sum = simd_sum(k_sum);
            const float k_inv = metal::precise::rsqrt(k_sum / float(HD) + 1.0e-6f);
            for (int i = 0; i < 4; ++i) {
                const T k_norm = static_cast<T>(k_raw[i] * k_inv);
                k_shared[4 * (int)lane + i] = static_cast<float>(static_cast<T>(static_cast<float>(k_norm) * k_scale));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float delta = tape[((size_t)t * HV + hv) * HD + dv];
        const float g_t = g[(size_t)t * HV + hv];
        for (int i = 0; i < 4; ++i) {
            st[i] = st[i] * g_t;
            st[i] = st[i] + k_shared[4 * (int)lane + i] * delta;
            st[i] = static_cast<float>(static_cast<StT>(st[i]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 4; ++i) {
        state_out[srow + (size_t)i] = static_cast<StT>(st[i]);
    }
"""

_INPUTS = ["tape", "conv_out", "g", "state_in", "conv_states", "steps"]
_OUTPUTS = ["state_out", "conv_state"]


@lru_cache(maxsize=None)
def _kernel(sizes: Sizes):
    import hashlib

    header = (
        f"constant constexpr int C = {sizes.conv_dim};\n"
        + f"constant constexpr int QK = {sizes.key_dim};\n"
        + f"constant constexpr int HD = {HEAD};\n"
        + f"constant constexpr int HV = {sizes.heads_v};\n"
        + f"constant constexpr int HV_PER_HK = {sizes.heads_v // sizes.heads_k};\n"
        + f"constant constexpr int KEEP = {sizes.keep};\n"
    )
    digest = hashlib.sha1((header + "\0" + _SOURCE).encode()).hexdigest()[:12]
    return mx.fast.metal_kernel(
        name=f"mtplx_recurrent_commit_{digest}",
        input_names=_INPUTS,
        output_names=_OUTPUTS,
        header=header,
        source=_SOURCE,
    )


# ---------------------------------------------------------------------------
# The launch, and the two launches it replaces
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _count(kept: int) -> mx.array:
    """The kept rows as the kernel's scalar: every layer of a round has the same count, so one array serves them."""

    return mx.array(kept, dtype=mx.int32)


def launch(sizes: Sizes, tape, conv_out, g, state_in, conv_states, kept: int):
    """``(state, conv_state)`` after ``kept`` rows of a round, in one launch.

    ``tape [S, Hv, 128]``, ``conv_out [S, C]``, ``g [S, Hv]``, ``state_in
    [Hv, 128, 128]`` (the state before the round) and ``conv_states [S, keep,
    C]`` as the verify forward captured them.
    """

    hv = sizes.heads_v
    return _kernel(sizes)(
        inputs=[tape, conv_out, g, state_in, conv_states, _count(int(kept))],
        template=[("T", sizes.dtype), ("StT", sizes.state)],
        grid=(32, HEAD, hv),
        threadgroup=(32, ROWS_A_GROUP, 1),
        output_shapes=[(hv, HEAD, HEAD), (sizes.keep, sizes.conv_dim)],
        output_dtypes=[sizes.state, sizes.dtype],
    )


def _meta(sizes: Sizes) -> dict[str, int]:
    return {
        "conv_dim": sizes.conv_dim,
        "head_k_dim": HEAD,
        "head_v_dim": HEAD,
        "num_k_heads": sizes.heads_k,
        "num_v_heads": sizes.heads_v,
        "key_dim": sizes.key_dim,
    }


def two_launches(sizes: Sizes, tape, conv_out, g, state_in, conv_states, kept: int):
    """The same two states by the launches the lane runs today."""

    from mtplx import gdn_capture

    state = gdn_capture._linear_gated_delta_from_conv_tape_replay(
        tape[None], conv_out[None], g[None], state_in[None], _meta(sizes), steps=int(kept)
    )
    if state is None:
        raise RuntimeError("the lane's replay kernel does not serve here")
    conv_state = mx.contiguous(conv_states[None][:, int(kept) - 1, :, :])
    return state.reshape(sizes.heads_v, HEAD, HEAD), conv_state.reshape(sizes.keep, sizes.conv_dim)


# ---------------------------------------------------------------------------
# Proofs
# ---------------------------------------------------------------------------


def _same(a: mx.array, b: mx.array) -> bool:
    if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
        return False
    unsigned = {2: mx.uint16, 4: mx.uint32}[a.dtype.size]
    return bool(mx.all(a.view(unsigned) == b.view(unsigned)).item())


def _captured(sizes: Sizes, rows: int, seed: int):
    """Arrays of the shapes and element types a verify forward of ``rows`` rows captures."""

    keys = mx.random.split(mx.random.key(seed), 5)
    c, hv = sizes.conv_dim, sizes.heads_v
    return (
        mx.random.normal((rows, hv, HEAD), key=keys[0]) * 0.5,
        (mx.random.normal((rows, c), key=keys[1]) * 2.0).astype(sizes.dtype),
        mx.random.uniform(0.05, 1.0, (rows, hv), key=keys[2]),
        mx.random.normal((hv, HEAD, HEAD), key=keys[3]) * 0.25,
        mx.random.normal((rows, sizes.keep, c), key=keys[4]).astype(sizes.dtype),
    )


def prove(sizes: Sizes, rows: int, kept: int, seed: int) -> Optional[str]:
    """None when the launch gives the two launches' bits at ``rows`` captured rows and ``kept`` kept, else why not."""

    try:
        for at in range(2):
            captured = _captured(sizes, rows, seed + at)
            want = two_launches(sizes, *captured, kept)
            got = launch(sizes, *captured, kept)
            mx.eval(*want, *got)
            for name, left, right in zip(("the state", "the convolution state"), want, got):
                if not _same(left, right):
                    return f"{name} differs from the lane's two launches"
    except Exception as exc:  # noqa: BLE001 - a kernel that does not build or run here keeps the two launches
        return f"{type(exc).__name__}: {exc}"
    return None


# ---------------------------------------------------------------------------
# Serving
# ---------------------------------------------------------------------------


def commit(capture: dict[str, Any], kept: int) -> Optional[tuple[mx.array, mx.array]]:
    """``(conv_state [1, keep, C], state [1, Hv, 128, 128])`` after ``kept`` rows of ``capture``'s round in one
    launch, or None: the caller's two launches then serve.

    ``capture`` is a tape capture of ``gdn_capture.gdn_forward_with_capture``.
    """

    if not _PROVEN or not launch_cuts.requested(CUT):
        return None
    try:
        tape, conv_out, g = capture["tape"], capture["conv_out"], capture["g"]
        state_in, conv_states = capture["state_in"], capture["conv_states"]
        meta = capture.get("gdn_meta", capture.get("gdn"))
    except KeyError:
        return None
    if conv_states.ndim != 4 or int(conv_states.shape[0]) != 1:
        return None  # a batch: not this lane's commit, nothing to count
    rows = int(conv_states.shape[1])
    sizes = _sizes(meta, int(conv_states.shape[2]), conv_out.dtype, state_in.dtype)
    if sizes is None or sizes not in _PROVEN:
        return None  # a layer the install did not bind: nothing to count
    if int(capture.get("capture_start", 0)) != 0:
        launch_cuts.declined(CUT, "a capture that starts after the round's first row")
        return None
    hv, c = sizes.heads_v, sizes.conv_dim
    if (
        tuple(tape.shape) != (1, rows, hv, HEAD)
        or tuple(conv_out.shape) != (1, rows, c)
        or tuple(g.shape) != (1, rows, hv)
        or tuple(state_in.shape) != (1, hv, HEAD, HEAD)
        or tape.dtype != mx.float32
        or g.dtype != mx.float32
        or conv_states.dtype != sizes.dtype
    ):
        launch_cuts.declined(CUT, f"{rows} rows: captured arrays are not the layer's shapes and types")
        return None
    kept = int(kept)
    if (rows, kept) not in _PROVEN[sizes]:
        why = _REFUSED.get((sizes, rows, kept), "not proven at model build")
        launch_cuts.declined(CUT, f"{rows} rows, {kept} kept: {why}")
        return None
    launch_cuts.engaged(CUT)
    if (rows, kept) not in _ENGAGED:
        _ENGAGED.add((rows, kept))
        if len(_ENGAGED) == 1:
            print("[mtplx] recurrent commit engaged: one launch a layer", flush=True)
    state, conv_state = launch(
        sizes,
        tape.reshape(rows, hv, HEAD),
        conv_out.reshape(rows, c),
        g.reshape(rows, hv),
        state_in.reshape(hv, HEAD, HEAD),
        conv_states.reshape(rows, sizes.keep, c),
        kept,
    )
    return conv_state.reshape(1, sizes.keep, c), state.reshape(1, hv, HEAD, HEAD)


def _recurrent_modules(model: Any) -> list[tuple[int, Any]]:
    text = getattr(model, "language_model", model)
    layers = getattr(getattr(text, "model", text), "layers", None) or ()
    return [(index, layer.linear_attn) for index, layer in enumerate(layers) if getattr(layer, "linear_attn", None) is not None]


def reset_state() -> None:
    _PROVEN.clear()
    _REFUSED.clear()
    _ENGAGED.clear()
    _REPORT.clear()


def install(model: Any) -> dict[str, Any]:
    """Prove the launch for every size of recurrent layer in ``model`` and serve the sizes that prove.

    Called once the model is built, outside any trace.  A model without
    recurrent layers of the model library's class is left alone and nothing is
    counted for it.
    """

    started = time.perf_counter()
    report: dict[str, Any] = {"cut": CUT, "layers": 0, "sizes": [], "served": 0, "declined": {}, "proof_seconds": 0.0}
    by_sizes: dict[Sizes, int] = {}
    unfit = 0
    for _index, gdn in _recurrent_modules(model):
        if not type(gdn).__module__.startswith(_LIBRARY):
            continue  # another family's layer: its own commit serves it
        try:
            weight = gdn.conv1d.weight
            sizes = _sizes(gdn, int(weight.shape[1]) - 1, weight.dtype, mx.float32)
        except (AttributeError, IndexError):
            sizes = None
        if sizes is None:
            unfit += 1
        else:
            by_sizes[sizes] = by_sizes.get(sizes, 0) + 1
    if not by_sizes and not unfit:
        return report
    _PROVEN.clear()
    _REFUSED.clear()
    _REPORT.clear()
    _REPORT.update(report)
    if not launch_cuts.requested(CUT):
        report["declined"]["all"] = "switch off"
        return report
    if unfit:
        report["declined"][f"{unfit} layer(s)"] = "not a recurrent layer of the shape this kernel reads"
        launch_cuts.declined(CUT, "install: not a recurrent layer of the shape this kernel reads")
    if by_sizes and not launch_cuts.serves(CUT):
        report["declined"]["all"] = launch_cuts.report()[CUT]["off_reason"] or "not served on this device"
        return report
    seed = 9100
    for sizes, count in by_sizes.items():
        proven: set[tuple[int, int]] = set()
        for rows in WIDTHS:
            for kept in range(1, rows + 1):
                seed += 10
                why = prove(sizes, rows, kept, seed)
                if why is None:
                    proven.add((rows, kept))
                else:
                    _REFUSED[(sizes, rows, kept)] = why
                    report["declined"][f"{rows} rows, {kept} kept"] = why
                    launch_cuts.declined(CUT, f"install, {rows} rows, {kept} kept: {why}")
        if proven:
            _PROVEN[sizes] = proven
            report["layers"] += count
            report["served"] += len(proven)
            report["sizes"].append(sizes.describe())
    report["proof_seconds"] = round(time.perf_counter() - started, 3)
    _REPORT.update(report)
    print(
        f"[mtplx] recurrent commit: {report['layers']} layer(s) served ({'; '.join(report['sizes']) or 'none'}) "
        f"after {report['proof_seconds']} s of proofs; {report['served']} cases of captured and kept rows in one "
        f"launch; the two launches kept: {report['declined'] or 'none'}",
        flush=True,
    )
    return report


def engagement() -> dict[str, Any]:
    """What ``install`` proved and which cases have run."""

    return {
        "layers": _REPORT.get("layers", 0),
        "served": _REPORT.get("served", 0),
        "declined": dict(_REPORT.get("declined", {})),
        "engaged": sorted(f"{rows} rows, {kept} kept" for rows, kept in _ENGAGED),
    }


def _probe() -> Optional[str]:
    """None where a Metal kernel can run."""

    return None if mx.metal.is_available() else "no Metal device"


launch_cuts.register(
    CUT,
    "A",
    "a recurrent layer's commit after a verify round (the convolution state's copy and the recurrence's replay) "
    "in one launch a layer instead of two",
    _probe,
)

__all__ = [
    "CUT",
    "HEAD",
    "Sizes",
    "WIDTHS",
    "commit",
    "engagement",
    "install",
    "launch",
    "prove",
    "reset_state",
    "two_launches",
]
