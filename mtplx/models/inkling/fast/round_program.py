"""Inkling's DSpark round as one program on the native engine: one command buffer, one read.

A DSpark round of the fast path was three MLX evaluations with a host wait after each: the
drafter's ``k`` proposals (evaluated before the verify could start), the target's verify of
the ``W = k + 1`` rows, and the decision on the GPU (lane L4's ratio law), which the host
read. Here the three are one function of arrays. The native engine records it once per
geometry, checks the recording bit for bit against this same function on MLX, and from
then on replays it as one command buffer on its own queue; the host builds no graph and
reads one small packet a round. The MLX path is this same function, so a round reads the
same law whether it was replayed or not.

The drafter's arithmetic is RC6's (three blocks at the trained width of 8 slots, the
vocabulary head over the proposal rows, the low-rank Markov walk on the folded table, the
draws of ``round.sample_rows``), with one change that makes it one program: each block
attends to its cache **in place** with the row count as data, a window block to its ring
of ``window`` slots in physical order and the global block to its bank of a fixed capacity
(a multiple of ``state.BANK_STEP``), reading only the valid slots (``draft_attention``: each
key and value read once for all the query rows that share it, nothing concatenated), and the
rope offset is an array. RC6 instead reads the history back in temporal order at its exact
length, a shape that changes every token. The keys and values are the same; the order of
the softmax sums is not, so the drafter's bits differ from the stock drafter's in the last
place. That changes which tokens a seed draws under ratio acceptance (class B already: the
output law is the target's whatever the drafter proposes, ``lanes/L4.md``), and changes
nothing at temperature 0 (greedy tokens are the target's argmax) or under the seed-match
rule (which keeps the host path).

What is an input (all arrays, in this order): the anchor (1,) int32; the absolute position
of the first proposal (uint32); the request's seed words (2,) uint32; the law parameters of
the target rows and of the draft rows when that side samples (``round.law_params``: the
temperatures are data, so one program serves every temperature); the drafter's rope offset
(int32), its rings' newest slot and row count (uint32) and its last mixed feature; each
drafter block's keys and values; then the step's inputs (``engine_site.state_inputs``).
The proposal count, whether each side is greedy, the lane set and the pack are in the key.
A deciding round writes nothing in place: its outputs are the packet, the block of ids, the
logits, the captures and every visit's delta, and the caller commits the rows the host accepts
(``rt.commit``) exactly as after a stock round. A committing round (``stops`` and ``remaining``
given) also walks the packet as the loop does and writes the kept rows into the target's rings,
banks and tails and the drafter's history in place (``Round.rewind`` undoes them for a cut the
device cannot see).
"""

from __future__ import annotations

import os
import struct
import time
from functools import lru_cache
from typing import Any

import mlx.core as mx
from .. import launch_limits
import mlx.nn as nn

from mtplx.engine import buffer_limits as _buffer_limits
from mtplx.engine import runtime as engine_runtime
from mtplx.engine import sites
from mtplx.engine.site import KEY_NEW, WARMING, room_for_check_copies

from . import engine_site
from . import round as fast_round
from .routes import capture_counts, count, stage_paths
from .state import BANK_STEP, DecodeState, round_up
from .step import decode_panel
from .step import embed as fast_embed

NAME = "inkling.round"
_ATTRIBUTE = "_mtplx_inkling_round_site"
#: Proposals a round can carry: the drafter's 8-slot block holds the anchor and 7.
MAX_PROPOSALS = 7
_WARM_TRIES = 10
#: Timed calls per width at load (interleaved across widths; the fastest native one is kept).
_TIMING_PASSES = 5
#: Interleaved passes of the standalone native verify step used to calibrate fused-round shares.
_CALIBRATION_PASSES = 2
#: Structural fallback (draft_share, verify_forward_share) when load-time calibration is absent.
_DEFAULT_STAGE_SHARES = (0.22, 0.74)
_DEFAULT_COMMIT_STAGE_SHARES = (0.20, 0.70)


def _clamp_stage_shares(draft_share: float, verify_forward_share: float) -> tuple[float, float]:
    """Clamp calibrated fused-round stage shares to physically valid, positive bounds.

    Guarantees draft_share > 0, verify_forward_share > 0, and
    draft_share + verify_forward_share <= 0.98 so verify_time_s >= verify_forward_time_s
    always holds with positive room for decision/post-eval work.
    """
    vf = min(max(float(verify_forward_share), 0.35), 0.90)
    draft = min(max(float(draft_share), 0.05), 0.60)
    max_sum = 0.98
    if draft + vf > max_sum:
        # Preserve verify_forward predominance while keeping draft strictly positive.
        draft = max(0.05, min(draft, max_sum - vf))
        if draft + vf > max_sum:
            vf = max(0.35, max_sum - draft)
    return round(draft, 4), round(vf, 4)


def _compute_stage_shares(
    round_ms: float,
    step_ms: float,
    *,
    decide_ms: float | None = None,
    draft_ms: float | None = None,
    committed: bool = False,
) -> tuple[float, float]:
    """Compute (draft_share, verify_forward_share) for a fused round from measured timings."""
    if round_ms <= 0 or step_ms <= 0:
        return _DEFAULT_COMMIT_STAGE_SHARES if committed else _DEFAULT_STAGE_SHARES
    vf_raw = step_ms / round_ms
    decide_share = (
        min(max(decide_ms / round_ms, 0.02), 0.15)
        if decide_ms is not None and decide_ms > 0
        else 0.04
    )
    commit_share = 0.06 if committed else 0.0
    draft_raw = 1.0 - vf_raw - decide_share - commit_share
    # If thermal drift or commit-in-round pushed the remainder outside a plausible band
    # and standalone draft_ms is available, normalize the measured pieces directly.
    if (draft_raw < 0.05 or vf_raw > 0.92 or vf_raw < 0.35) and draft_ms is not None and draft_ms > 0:
        dec = decide_ms if (decide_ms is not None and decide_ms > 0) else 0.04 * round_ms
        com = 0.06 * round_ms if committed else 0.0
        total = draft_ms + step_ms + dec + com
        if total > 0:
            return _clamp_stage_shares(draft_ms / total, step_ms / total)
    return _clamp_stage_shares(draft_raw, vf_raw)


def stage_shares(rt: Any, proposals: int, *, committed: bool = False) -> tuple[float, float]:
    """Return calibrated (draft_share, verify_forward_share) for a fused round of ``proposals``.

    Pure O(1) lookup with zero GPU synchronization: reads load-time calibration from
    ``rt.round_warm["stage_shares"]``, falls back to piece timings in ``rt.round_cost_detail``,
    and finally to structural defaults when neither ran (e.g. CPU tests or lazy first use).
    """
    k = int(proposals)
    warm = getattr(rt, "round_warm", None)
    if isinstance(warm, dict):
        shares_map = warm.get("stage_shares")
        if isinstance(shares_map, dict) and shares_map:
            entry = shares_map.get(k) or shares_map.get(str(k))
            if entry is None:
                numeric = []
                for key, val in shares_map.items():
                    try:
                        numeric.append((abs(int(key) - k), val))
                    except (TypeError, ValueError):
                        continue
                if numeric:
                    entry = min(numeric, key=lambda item: item[0])[1]
            if isinstance(entry, dict) and "draft" in entry and "verify_forward" in entry:
                return _clamp_stage_shares(entry["draft"], entry["verify_forward"])
    detail = getattr(rt, "round_cost_detail", None)
    if isinstance(detail, dict):
        timing = detail.get("timing")
        if isinstance(timing, dict):
            step_map = timing.get("step_ms") or {}
            draft_map = timing.get("draft_ms") or {}
            decide_map = timing.get("decide_ms") or {}
            step_ms = step_map.get(k + 1)
            draft_ms = draft_map.get(k)
            if step_ms and draft_ms and step_ms > 0 and draft_ms > 0:
                decide_ms = float(decide_map.get(k) or 0.0)
                commit_ms = float(timing.get("commit_observe_ms") or 0.0) if committed else 0.0
                total = float(draft_ms) + float(step_ms) + max(decide_ms, 0.0) + max(commit_ms, 0.0)
                if total > 0:
                    return _clamp_stage_shares(float(draft_ms) / total, float(step_ms) / total)
    return _DEFAULT_COMMIT_STAGE_SHARES if committed else _DEFAULT_STAGE_SHARES


# ------------------------------------------------------------------------------- the site
def _weights(rt: Any) -> list:
    arrays = sites.module_weights(getattr(rt, "model", None))
    drafter = getattr(rt, "drafter", None)
    if drafter is not None:
        arrays += sites.module_weights(drafter)
        for blk in getattr(drafter, "blocks", ()):
            if hasattr(blk, "joined_weight_arrays"):
                arrays += blk.joined_weight_arrays()
        # Pin the folded Markov table (Q8 packed when active, else dense); built once per process.
        packed = drafter.fold_packed(rt.model.unembed) if hasattr(drafter, "fold_packed") else None
        if packed is not None:
            fq, fb = packed
            arrays += [fq.codes, fq.scales, fq.biases, fb]
        else:
            arrays.append(drafter.fold(rt.model.unembed))
    return arrays


def _named_weights(rt: Any) -> list:
    from mlx.utils import tree_flatten

    named = sites.named_model_arrays(rt)
    drafter = getattr(rt, "drafter", None)
    if drafter is not None:
        named += [(f"drafter.{n}", a) for n, a in tree_flatten(drafter.parameters()) if hasattr(a, "nbytes")]
    return named


def _output_name(index: int) -> str:
    if index == 0:
        return "packet"
    if index == 1:
        return "ids"
    if index == 2:
        return "kept_emitted_or_logits"
    return engine_site._output_name(index - 2)


def _commit_enabled() -> bool:
    from .decoder import round_commit_enabled

    return bool(round_commit_enabled())


def zero_undo_commit_enabled() -> bool:
    """Zero-undo in-place C++/Metal commit inside the single round program: OFF by default.
    Measured flat vs GPU-undo committing round on M5 Max when rewind is disabled, and
    requires per-round CPU sliding-ring backup copies when rewind is possible (every served
    request with abort_check), which adds ~15 ms/round. Keep the proven 1-CB GPU-undo
    committing round by default so warm() and serve() share one geometry with zero CPU
    copy stalls; ``MTPLX_INKLING_ROUND_COMMIT_ZERO_UNDO=1`` opts in."""
    if os.environ.get("MTPLX_INKLING_ROUND_COMMIT_ZERO_UNDO", "0").strip().lower() not in (
        "1", "on", "true", "yes"
    ):
        return False
    # commit_kv_pair is part of REQUIRED_NATIVE_SYMBOLS (NATIVE_API >= 2).
    return engine_runtime.available()


def _default_spin_lead_us() -> int:
    raw = os.environ.get("MTPLX_NATIVE_ENGINE_SPIN_US", "150").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 150


def _ensure_spin_lead(engine: Any) -> None:
    native = engine._native if hasattr(engine, "_native") else None
    if native is None:
        return
    if getattr(engine, "_mtplx_spin_configured", False):
        return
    us = _default_spin_lead_us() if engine_site.fast_step_enabled() else 0
    try:
        # spin_lead_us / set_spin_lead_us are part of REQUIRED_ENGINE_METHODS (NATIVE_API >= 2).
        if int(native.spin_lead_us()) == 0 and us > 0:
            native.set_spin_lead_us(us)
        engine._mtplx_spin_configured = True
    except Exception:
        pass


def site(rt: Any):
    replay = getattr(rt, _ATTRIBUTE, None)
    if replay is None:
        replay = sites.site_for(
            rt, _ATTRIBUTE, NAME,
            weights=_weights, pin_operands=True, names=_named_weights,
            output_names=_output_name, fence_strided=False,
            split=0,
            # The committing round writes its state in place, so a recording made while the
            # loop's previous work still holds a state array carries MLX's copy of it, and the
            # allocator can hand a constant's buffer to an array the program later writes: two
            # recordings of one round then differ by copies, or by a constant against the same
            # bytes. Both are one program (the engine's round-program mode): with the copies
            # removed the rest must be the same program structurally, then it is bit-checked
            # twice. Only the committing round needs it (the deciding round writes nothing in
            # place), so the site settles copies only when the committing round is on.
            settle_copies=_commit_enabled(),
        )
        # The round's kept constants (sizes, per-row parameters, modes) are bound in place, and
        # so are the tables made once from the weights (see ``engine_site.weight_tables``).
        replay.pin_before_each_recording(fast_round.constants)
        replay.pin_before_each_recording(engine_site.weight_tables)
    return replay


# ------------------------------------------------------------------------- drafter state
class DraftView:
    """The drafter's caches as one round reads them: per block its keys and values, the
    round's integers as arrays, and the last mixed feature."""

    __slots__ = ("keys", "values", "offset", "newest", "count", "length", "last", "windows")

    def __init__(self, keys, values, offset, newest, count_rows, length, last, windows):
        self.keys, self.values = keys, values
        self.offset, self.newest, self.count, self.length = offset, newest, count_rows, length
        self.last, self.windows = last, windows


def _is_ring(entry, window: int) -> bool:
    if entry.keys is None or entry.keys.shape[2] != window or getattr(entry, "keep", 0):
        return False
    if entry.offset >= window:
        return 1 <= entry._idx <= window
    return entry._idx == entry.offset


def _make_ring(entry, window: int) -> None:
    """The same chronological rows as a ``window``-slot ring (RC6's window cache in the
    form the decode state keeps the target's rings: ``_idx`` is the slot after the newest)."""
    from ..model import temporal_order_kv

    keys, values = temporal_order_kv(entry, entry.keys, entry.values)
    rows = min(int(entry.offset), window)
    if keys.shape[2] < rows:
        raise ValueError("a draft window cache holds fewer rows than its position needs")
    keys, values = keys[:, :, keys.shape[2] - rows:], values[:, :, values.shape[2] - rows:]
    if rows == window:
        entry.keys, entry.values = mx.contiguous(keys), mx.contiguous(values)
    else:
        shape = (keys.shape[0], keys.shape[1], window, keys.shape[3])
        ring_k, ring_v = mx.zeros(shape, keys.dtype), mx.zeros(shape, values.dtype)
        ring_k[:, :, :rows, :] = keys
        ring_v[:, :, :rows, :] = values
        entry.keys, entry.values = ring_k, ring_v
    entry._idx = rows


def _bucket(entry, length: int) -> None:
    """A global draft bank at a capacity that is a multiple of ``BANK_STEP`` (one copy),
    growing in those steps from now on (``KVCache.step``)."""
    cap = round_up(max(length, 1), BANK_STEP)
    keys, values = entry.keys, entry.values
    if keys.shape[2] != cap:
        shape = (keys.shape[0], keys.shape[1], cap, keys.shape[3])
        new_k, new_v = mx.zeros(shape, keys.dtype), mx.zeros(shape, values.dtype)
        new_k[:, :, :length, :] = keys[:, :, :length, :]
        new_v[:, :, :length, :] = values[:, :, :length, :]
        entry.keys, entry.values = new_k, new_v
    entry.step = BANK_STEP


def draft_inputs(drafter, dcache, length: int, *, scalar_cache: dict | None = None):
    """``(DraftView, inputs)`` for one round, or ``(None, reason)``. Puts the drafter's
    caches in the fixed layout first (cheap when they already are: every round but the
    first after a prefill, a multi-row commit of a window block, or a bank growth)."""
    blocks = drafter.blocks
    if dcache is None or len(dcache) != len(blocks) + 1:
        return None, "draft_cache"
    last = dcache[len(blocks)][0]
    if last is None:
        return None, "draft_empty"
    changed = []
    windows = []
    for i, block in enumerate(blocks):
        entry = dcache[i]
        if entry.keys is None:
            return None, "draft_empty"
        if int(entry.offset) != length:
            return None, "draft_offset"
        if block.window:
            if not _is_ring(entry, block.window):
                _make_ring(entry, block.window)
                changed += [entry.keys, entry.values]
        else:
            if entry.keys.shape[2] % BANK_STEP or entry.keys.shape[2] < length:
                _bucket(entry, length)
                changed += [entry.keys, entry.values]
            entry.step = BANK_STEP
        windows.append(block.window)
    if changed:
        mx.eval(changed)
    newest, rows = 0, 0
    for i, block in enumerate(blocks):
        if block.window:
            entry = dcache[i]
            slot = (entry._idx - 1) % block.window
            if rows and (slot != newest):
                return None, "draft_ring_skew"
            newest, rows = slot, min(length, block.window)
    offset = newest_a = count_a = length_a = None
    if scalar_cache is not None and engine_site.fast_step_enabled() and engine_runtime.available():
        writer = engine_site._native_module().write_scalar_inplace
        cached = scalar_cache.get("draft_scalars")
        if cached is not None:
            o0, n0, c0, l0 = cached
            if (writer(o0, (length,)) and writer(n0, (newest,))
                    and writer(c0, (rows,)) and writer(l0, (length,))):
                offset, newest_a, count_a, length_a = o0, n0, c0, l0
    if offset is None:
        offset = mx.array(length, mx.int32)
        newest_a = mx.array(newest, mx.uint32)
        count_a = mx.array(rows, mx.uint32)
        length_a = mx.array(length, mx.uint32)
        if scalar_cache is not None:
            mx.eval(offset, newest_a, count_a, length_a)
            scalar_cache["draft_scalars"] = (offset, newest_a, count_a, length_a)
    keys = [dcache[i].keys for i in range(len(blocks))]
    values = [dcache[i].values for i in range(len(blocks))]
    view = DraftView(keys, values, offset, newest_a, count_a, length_a, last, windows)
    inputs = [offset, newest_a, count_a, length_a, last]
    for k, v in zip(keys, values):
        inputs += [k, v]
    return view, inputs


# --------------------------------------------------------------------- the fixed drafter
def draft_kernel_on() -> bool:
    """The drafter's key-sharing attention below, on unless ``MTPLX_INKLING_DRAFT_ATTENTION=0``
    (MLX's masked attention over the concatenated history: the A/B base and a rollback). The
    choice is in the program key, so a process can hold both."""
    return os.environ.get("MTPLX_INKLING_DRAFT_ATTENTION", "on").strip().lower() not in ("0", "off", "false", "no")


def _valid(view: DraftView, index: int, rows: int) -> mx.array:
    """MLX path: which history slots of block ``index`` a proposal row reads, then its own rows."""
    window = view.windows[index]
    slots = view.keys[index].shape[2]
    j = mx.arange(slots, dtype=mx.uint32)
    if window:
        size = fast_round._const(slots, mx.uint32)
        age = (view.newest + size - j) % size
        history = age < view.count
    else:
        history = j < view.length
    own = fast_round._const([True] * rows, mx.bool_)
    return mx.concatenate([history, own]).reshape(1, 1, 1, slots + rows)


# The drafter's attention: every query row of a block (3 query heads of each key head times 8
# rows) against the history and the block's own rows, reading each key and value once for all
# 24 of them (MLX's vector kernel reads them once per query: 24 times, which at a long context
# made the drafter's global block cost more than the rest of the drafter). Two launches: chunk
# partials (online softmax in float32), then their merge. The history is a ring (a slot is valid
# when its age is under the count) or a bank (a row is valid below the count); the block's own
# rows are a chunk of their own, so nothing is concatenated and no bank is copied.
_ATTEND = """
    uint c = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32, lane = tid % 32;
    const uint QV = G * R;
    const uint NHIST = (S + CHUNK - 1) / CHUNK;
    const uint C = NHIST + 1;
    threadgroup float qs[QV * D];
    threadgroup T kt[TK * D];
    threadgroup T vt[TK * D];
    const float scale = metal::rsqrt(float(D));
    for (uint i = tid; i < QV * D; i += 256) {
        uint qv = i / D, d = i % D;
        qs[i] = float(q[((h * G + qv / R) * R + qv % R) * D + d]) * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint count = meta[0], newest = meta[1];
    const bool own = c == NHIST;
    const uint start = own ? 0 : c * CHUNK;
    // a bank's rows past the count are not history: a chunk wholly past it reads nothing
    const uint end = own ? R : metal::min(metal::min(start + CHUNK, (uint)S), RING ? (uint)S : metal::max(count, start));
    float m[QPS], l[QPS], acc[QPS][D / 32];
    for (uint a = 0; a < QPS; ++a) {
        m[a] = -INFINITY; l[a] = 0.0f;
        for (uint e = 0; e < D / 32; ++e) acc[a][e] = 0.0f;
    }
    for (uint base = start; base < end; base += TK) {
        uint n = metal::min((uint)TK, end - base);
        for (uint i = tid; i < n * D; i += 256) {
            uint j = base + i / D, d = i % D;
            kt[i] = own ? ok[(h * R + j) * D + d] : hk[(h * S + j) * D + d];
            vt[i] = own ? ov[(h * R + j) * D + d] : hv[(h * S + j) * D + d];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < n; ++t) {
            uint j = base + t;
            bool valid = own || (RING ? (((newest + S - j) % S) < count) : (j < count));
            if (!valid) continue;
            float kd[D / 32], vd[D / 32];
            for (uint e = 0; e < D / 32; ++e) {
                kd[e] = float(kt[t * D + lane * (D / 32) + e]);
                vd[e] = float(vt[t * D + lane * (D / 32) + e]);
            }
            for (uint a = 0; a < QPS; ++a) {
                uint qv = sg * QPS + a;
                float part = 0.0f;
                for (uint e = 0; e < D / 32; ++e) part += qs[qv * D + lane * (D / 32) + e] * kd[e];
                float sc = simd_sum(part);
                float mn = metal::max(m[a], sc);
                float corr = metal::exp(m[a] - mn);
                float p = metal::exp(sc - mn);
                l[a] = l[a] * corr + p;
                for (uint e = 0; e < D / 32; ++e) acc[a][e] = acc[a][e] * corr + p * vd[e];
                m[a] = mn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint a = 0; a < QPS; ++a) {
        uint qv = sg * QPS + a;
        uint pi = (h * C + c) * QV + qv;
        if (lane == 0) { pm[pi] = m[a]; pl[pi] = l[a]; }
        for (uint e = 0; e < D / 32; ++e) pacc[pi * D + lane * (D / 32) + e] = acc[a][e];
    }
"""

_MERGE = """
    uint qv = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.y;
    uint d = thread_position_in_threadgroup.x;
    const uint QV = G * R;
    const uint C = (S + CHUNK - 1) / CHUNK + 1;
    float mx_ = -INFINITY;
    for (uint c = 0; c < C; ++c) mx_ = metal::max(mx_, pm[(h * C + c) * QV + qv]);
    float lsum = 0.0f, o = 0.0f;
    for (uint c = 0; c < C; ++c) {
        uint pi = (h * C + c) * QV + qv;
        float w = metal::exp(pm[pi] - mx_);
        lsum += pl[pi] * w;
        o += pacc[pi * D + d] * w;
    }
    out[((h * G + qv / R) * R + qv % R) * D + d] = static_cast<T>(o / lsum);
"""
_TILE = 32


def _chunk(slots: int, ring: bool) -> int:
    """History rows a threadgroup reads: 64 for a 1,024-slot ring (more threadgroups for a short
    history), 128 for a bank up to 32K rows, then doubling so a bank never has more than 257
    chunks (their float32 partials, 12 KiB a chunk and key head, stay under 26 MB at any context).
    Engine profile, per block (`l7/receipts/draft-chunks-1.json`): ring 372 -> 223 us at 64 (MLX
    334), bank 8K 728 -> 641 at 128 (MLX 1,303), bank 64K 1,692 at 256, 1,696 at 128 (MLX 3,076)."""
    if ring:
        return 64
    return max(128, 1 << (max(int(slots) - 1, 1).bit_length() - 8))


#: Global bank capacity (rows) from which the tiled ``simdgroup_float8x8`` long-global drafter
#: attention serves (16K–200K+ contexts). Replay-compatible (grid depends only on ``slots``)
#: and Class B exact (drafter proposals are always verified losslessly by the target).
DRAFT_LONG_ATTEND_FROM = 16384
_SCALE_128_BITS = struct.unpack("<I", struct.pack("<f", 128.0 ** -0.5))[0]


def draft_long_attend_enabled() -> bool:
    """Tiled ``simdgroup_float8x8`` + ``uint4`` double-buffered long-global drafter attention
    for ``ring=False`` banks with ``slots >= DRAFT_LONG_ATTEND_FROM`` (default ON).
    ``MTPLX_INKLING_DRAFT_LONG_ATTEND=0`` rolls back to ``_ATTEND`` / ``_MERGE``."""
    return os.environ.get("MTPLX_INKLING_DRAFT_LONG_ATTEND", "1").strip().lower() not in (
        "0", "off", "false", "no", ""
    )


def _long_chunk(slots: int) -> int:
    """History rows per threadgroup for ``_ATTEND_LONG``: 512 up to 64K (saturating GPU cores at
    16K–64K), 1,024 up to 256K, then doubling so partials stay bounded under 26 MB at any context.
    Depends ONLY on ``slots`` (never on ``cnt``), keeping the replay grid static per capacity."""
    if slots <= 65536:
        return 512
    return max(1024, 1 << (max(int(slots) - 1, 1).bit_length() - 8))


_ATTEND_LONG_HEADER = """#include <metal_simdgroup_matrix>
inline void draft_unpack_8(const device bfloat16_t* /*tag*/, uint4 w, threadgroup float* dst) {
    threadgroup float4* d4 = reinterpret_cast<threadgroup float4*>(dst);
    d4[0] = float4(as_type<float>(w.x << 16), as_type<float>(w.x & 0xffff0000u),
                   as_type<float>(w.y << 16), as_type<float>(w.y & 0xffff0000u));
    d4[1] = float4(as_type<float>(w.z << 16), as_type<float>(w.z & 0xffff0000u),
                   as_type<float>(w.w << 16), as_type<float>(w.w & 0xffff0000u));
}
inline void draft_unpack_8(const device half* /*tag*/, uint4 w, threadgroup float* dst) {
    threadgroup float4* d4 = reinterpret_cast<threadgroup float4*>(dst);
    d4[0] = float4(float2(as_type<half2>(w.x)), float2(as_type<half2>(w.y)));
    d4[1] = float4(float2(as_type<half2>(w.z)), float2(as_type<half2>(w.w)));
}
"""

# Tiled simdgroup_float8x8 long-global drafter attention (Class B):
# One threadgroup per (chunk, kv_head, query_block_group) with QB=3 simdgroups (96 threads,
# 10.25 KiB TG memory -> 3 TGs/core), 16-byte uint4 double-buffered K/V prefetch overlapped with
# 8x8 MMA score and value tiles, runtime hk_shape[2] so Metal compiles once per CHUNK (not per
# capacity bucket), and immediate early-out for chunks wholly past valid_cnt.
_ATTEND_LONG = """
    const uint c = threadgroup_position_in_grid.x;
    const uint h = threadgroup_position_in_grid.y;
    const uint zg = threadgroup_position_in_grid.z;
    const uint sgi = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;
    constexpr uint NTHREADS = 32u * uint(QB);
    constexpr uint QV = uint(G) * uint(R);
    const uint S = uint(hk_shape[2]);
    const uint NHIST = (S + uint(CHUNK) - 1u) / uint(CHUNK);
    const uint C = NHIST + 1u;
    const uint qb = uint(QB) * zg + sgi;
    const bool block_live = (8u * qb) < QV;

    const uint valid_cnt = metal::min(cnt[0], S);
    const bool own = (c == NHIST);
    const uint start = own ? 0u : c * uint(CHUNK);
    const uint end = own ? uint(R) : metal::min(start + uint(CHUNK), valid_cnt);
    if (!own && start >= end) {
        return;
    }

    threadgroup float ks[8 * 128];
    threadgroup float vs[8 * 128];
    threadgroup float tile_all[QB][64];
    threadgroup float prob_all[QB][64];
    threadgroup float fac_all[QB][64];
    threadgroup float* tl = tile_all[sgi];
    threadgroup float* pt = prob_all[sgi];
    threadgroup float* fc = fac_all[sgi];

    const float scale = as_type<float>(uint(SCALE));

    simdgroup_float8x8 qt[16];
    for (uint s2 = 0u; s2 < uint(QB); ++s2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint qb2 = uint(QB) * zg + s2;
        for (uint i = tid; i < 8u * 128u; i += NTHREADS) {
            const uint qi2 = i >> 7;
            const uint d = i & 127u;
            const uint qv2 = 8u * qb2 + qi2;
            ks[i] = (qv2 < QV)
                ? scale * float(q[((size_t(h) * uint(G) + (qv2 / uint(R))) * uint(R) + (qv2 % uint(R))) * 128u + d])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s2 == sgi) {
            for (uint b = 0u; b < 16u; ++b) {
                simdgroup_load(qt[b], ks + 8u * b, 128, ulong2(0, 0), true);
            }
        }
    }

    simdgroup_float8x8 acc_o[16];
    for (uint b = 0u; b < 16u; ++b) {
        acc_o[b] = simdgroup_float8x8(0.0f);
    }
    const uint qi = lane >> 2;
    const uint kp2 = 2u * (lane & 3u);
    float m_run = -INFINITY;
    float l_run = 0.0f;

    constexpr uint PIECES = 256u;
    constexpr uint PER = (PIECES + NTHREADS - 1u) / NTHREADS;
    uint4 pre[PER];

    if (!own) {
        const device T* kg = hk + size_t(h) * size_t(S) * 128u;
        const device T* vg = hv + size_t(h) * size_t(S) * 128u;
        const uint full_end = start + ((end - start) & ~7u);

        for (uint u = 0u; u < PER; ++u) {
            const uint piece = tid + u * NTHREADS;
            pre[u] = uint4(0);
            if (piece < PIECES) {
                const uint is_v = piece >> 7;
                const uint key = (piece >> 4) & 7u;
                const uint part = piece & 15u;
                const uint j = start + key;
                if (j < end) {
                    const device T* src = (is_v ? vg : kg) + size_t(j) * 128u;
                    pre[u] = *reinterpret_cast<const device uint4*>(src + 8u * part);
                }
            }
        }

        for (uint t0 = start; t0 < full_end; t0 += 8u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint u = 0u; u < PER; ++u) {
                const uint piece = tid + u * NTHREADS;
                if (piece < PIECES) {
                    const uint is_v = piece >> 7;
                    const uint key = (piece >> 4) & 7u;
                    const uint part = piece & 15u;
                    threadgroup float* dst = (is_v ? vs : ks) + key * 128u + 8u * part;
                    draft_unpack_8(static_cast<const device T*>(nullptr), pre[u], dst);
                }
            }
            const uint next_t0 = t0 + 8u;
            if (next_t0 < full_end) {
                for (uint u = 0u; u < PER; ++u) {
                    const uint piece = tid + u * NTHREADS;
                    if (piece < PIECES) {
                        const uint is_v = piece >> 7;
                        const uint key = (piece >> 4) & 7u;
                        const uint part = piece & 15u;
                        const device T* src = (is_v ? vg : kg) + size_t(next_t0 + key) * 128u;
                        pre[u] = *reinterpret_cast<const device uint4*>(src + 8u * part);
                    }
                }
            } else if (next_t0 < end) {
                for (uint u = 0u; u < PER; ++u) {
                    const uint piece = tid + u * NTHREADS;
                    pre[u] = uint4(0);
                    if (piece < PIECES) {
                        const uint is_v = piece >> 7;
                        const uint key = (piece >> 4) & 7u;
                        const uint part = piece & 15u;
                        const uint j = next_t0 + key;
                        if (j < end) {
                            const device T* src = (is_v ? vg : kg) + size_t(j) * 128u;
                            pre[u] = *reinterpret_cast<const device uint4*>(src + 8u * part);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!block_live) {
                continue;
            }
            simdgroup_float8x8 s_t = simdgroup_float8x8(0.0f);
            for (uint b = 0u; b < 16u; ++b) {
                simdgroup_float8x8 kb;
                simdgroup_load(kb, ks + 8u * b, 128);
                simdgroup_multiply_accumulate(s_t, kb, qt[b], s_t);
            }
            simdgroup_store(s_t, tl, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float e0 = tl[kp2 * 8u + qi];
            float e1 = tl[(kp2 + 1u) * 8u + qi];
            float tile_max = metal::max(e0, e1);
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(2)));
            const float m_new = metal::max(m_run, tile_max);
            const float alpha = (m_run == -INFINITY) ? 0.0f
                              : ((m_run == m_new) ? 1.0f : metal::fast::exp(m_run - m_new));
            e0 = (m_new == -INFINITY) ? 0.0f : metal::fast::exp(e0 - m_new);
            e1 = (m_new == -INFINITY) ? 0.0f : metal::fast::exp(e1 - m_new);
            float part_sum = e0 + e1;
            part_sum = part_sum + simd_shuffle_xor(part_sum, ushort(1));
            part_sum = part_sum + simd_shuffle_xor(part_sum, ushort(2));
            l_run = l_run * alpha + part_sum;
            m_run = m_new;
            pt[qi * 8u + kp2] = e0;
            pt[qi * 8u + kp2 + 1u] = e1;
            const bool skip_scale = simd_all(alpha == 1.0f);
            if (!skip_scale) {
                fc[qi * 8u + kp2] = alpha;
                fc[qi * 8u + kp2 + 1u] = alpha;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 p8;
            simdgroup_load(p8, pt, 8);
            if (skip_scale) {
                for (uint b = 0u; b < 16u; ++b) {
                    simdgroup_float8x8 vb;
                    simdgroup_load(vb, vs + 8u * b, 128);
                    simdgroup_multiply_accumulate(acc_o[b], p8, vb, acc_o[b]);
                }
            } else {
                simdgroup_float8x8 f8;
                simdgroup_load(f8, fc, 8);
                for (uint b = 0u; b < 16u; ++b) {
                    simdgroup_float8x8 vb;
                    simdgroup_load(vb, vs + 8u * b, 128);
                    acc_o[b].thread_elements()[0] *= f8.thread_elements()[0];
                    acc_o[b].thread_elements()[1] *= f8.thread_elements()[1];
                    simdgroup_multiply_accumulate(acc_o[b], p8, vb, acc_o[b]);
                }
            }
        }

        if (full_end < end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint u = 0u; u < PER; ++u) {
                const uint piece = tid + u * NTHREADS;
                if (piece < PIECES) {
                    const uint is_v = piece >> 7;
                    const uint key = (piece >> 4) & 7u;
                    const uint part = piece & 15u;
                    threadgroup float* dst = (is_v ? vs : ks) + key * 128u + 8u * part;
                    draft_unpack_8(static_cast<const device T*>(nullptr), pre[u], dst);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (block_live) {
                simdgroup_float8x8 s_t = simdgroup_float8x8(0.0f);
                for (uint b = 0u; b < 16u; ++b) {
                    simdgroup_float8x8 kb;
                    simdgroup_load(kb, ks + 8u * b, 128);
                    simdgroup_multiply_accumulate(s_t, kb, qt[b], s_t);
                }
                simdgroup_store(s_t, tl, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                const uint rem = end - full_end;
                float e0 = (kp2 < rem) ? tl[kp2 * 8u + qi] : -INFINITY;
                float e1 = (kp2 + 1u < rem) ? tl[(kp2 + 1u) * 8u + qi] : -INFINITY;
                float tile_max = metal::max(e0, e1);
                tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
                tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(2)));
                const float m_new = metal::max(m_run, tile_max);
                const float alpha = (m_run == -INFINITY) ? 0.0f
                                  : ((m_run == m_new) ? 1.0f : metal::fast::exp(m_run - m_new));
                e0 = (e0 == -INFINITY) ? 0.0f : metal::fast::exp(e0 - m_new);
                e1 = (e1 == -INFINITY) ? 0.0f : metal::fast::exp(e1 - m_new);
                float part_sum = e0 + e1;
                part_sum = part_sum + simd_shuffle_xor(part_sum, ushort(1));
                part_sum = part_sum + simd_shuffle_xor(part_sum, ushort(2));
                l_run = l_run * alpha + part_sum;
                m_run = m_new;
                pt[qi * 8u + kp2] = e0;
                pt[qi * 8u + kp2 + 1u] = e1;
                fc[qi * 8u + kp2] = alpha;
                fc[qi * 8u + kp2 + 1u] = alpha;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 p8, f8;
                simdgroup_load(p8, pt, 8);
                simdgroup_load(f8, fc, 8);
                for (uint b = 0u; b < 16u; ++b) {
                    simdgroup_float8x8 vb;
                    simdgroup_load(vb, vs + 8u * b, 128);
                    acc_o[b].thread_elements()[0] *= f8.thread_elements()[0];
                    acc_o[b].thread_elements()[1] *= f8.thread_elements()[1];
                    simdgroup_multiply_accumulate(acc_o[b], p8, vb, acc_o[b]);
                }
            }
        }
    } else {
        for (uint t0 = 0u; t0 < uint(R); t0 += 8u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint u = 0u; u < PER; ++u) {
                const uint piece = tid + u * NTHREADS;
                if (piece < PIECES) {
                    const uint is_v = piece >> 7;
                    const uint key = (piece >> 4) & 7u;
                    const uint part = piece & 15u;
                    const uint j = t0 + key;
                    uint4 w = uint4(0);
                    if (j < uint(R)) {
                        const device T* src = is_v
                            ? (OV_ROWS ? (ov + (size_t(j) * uint(HK) + size_t(h)) * 128u)
                                       : (ov + (size_t(h) * uint(R) + size_t(j)) * 128u))
                            : (ok + (size_t(h) * uint(R) + size_t(j)) * 128u);
                        w = *reinterpret_cast<const device uint4*>(src + 8u * part);
                    }
                    threadgroup float* dst = (is_v ? vs : ks) + key * 128u + 8u * part;
                    draft_unpack_8(static_cast<const device T*>(nullptr), w, dst);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!block_live) {
                continue;
            }
            simdgroup_float8x8 s_t = simdgroup_float8x8(0.0f);
            for (uint b = 0u; b < 16u; ++b) {
                simdgroup_float8x8 kb;
                simdgroup_load(kb, ks + 8u * b, 128);
                simdgroup_multiply_accumulate(s_t, kb, qt[b], s_t);
            }
            simdgroup_store(s_t, tl, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const uint rem = metal::min(8u, uint(R) - t0);
            float e0 = (kp2 < rem) ? tl[kp2 * 8u + qi] : -INFINITY;
            float e1 = (kp2 + 1u < rem) ? tl[(kp2 + 1u) * 8u + qi] : -INFINITY;
            float tile_max = metal::max(e0, e1);
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(2)));
            const float m_new = metal::max(m_run, tile_max);
            const float alpha = (m_run == -INFINITY) ? 0.0f
                              : ((m_run == m_new) ? 1.0f : metal::fast::exp(m_run - m_new));
            e0 = (e0 == -INFINITY) ? 0.0f : metal::fast::exp(e0 - m_new);
            e1 = (e1 == -INFINITY) ? 0.0f : metal::fast::exp(e1 - m_new);
            float part_sum = e0 + e1;
            part_sum = part_sum + simd_shuffle_xor(part_sum, ushort(1));
            part_sum = part_sum + simd_shuffle_xor(part_sum, ushort(2));
            l_run = l_run * alpha + part_sum;
            m_run = m_new;
            pt[qi * 8u + kp2] = e0;
            pt[qi * 8u + kp2 + 1u] = e1;
            fc[qi * 8u + kp2] = alpha;
            fc[qi * 8u + kp2 + 1u] = alpha;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 p8, f8;
            simdgroup_load(p8, pt, 8);
            simdgroup_load(f8, fc, 8);
            for (uint b = 0u; b < 16u; ++b) {
                simdgroup_float8x8 vb;
                simdgroup_load(vb, vs + 8u * b, 128);
                acc_o[b].thread_elements()[0] *= f8.thread_elements()[0];
                acc_o[b].thread_elements()[1] *= f8.thread_elements()[1];
                simdgroup_multiply_accumulate(acc_o[b], p8, vb, acc_o[b]);
            }
        }
    }

    if (!block_live) {
        return;
    }
    const size_t row0 = (size_t(h) * size_t(C) + size_t(c)) * size_t(QV) + size_t(8u * qb);
    for (uint b = 0u; b < 16u; ++b) {
        simdgroup_store(acc_o[b], pacc + row0 * 128u + 8u * b, 128);
    }
    if ((lane & 3u) == 0u) {
        pm[row0 + qi] = m_run;
        pl[row0 + qi] = l_run;
    }
"""

_MERGE_LONG = """
    const uint qv = threadgroup_position_in_grid.x;
    const uint h = threadgroup_position_in_grid.y;
    const uint d = thread_position_in_threadgroup.x;
    constexpr uint QV = uint(G) * uint(R);
    const uint C = uint(pm_shape[1]);
    const uint NHIST = C - 1u;
    const uint valid_cnt = metal::min(cnt[0], NHIST * uint(CHUNK));
    const uint active_hist = (valid_cnt + uint(CHUNK) - 1u) / uint(CHUNK);
    const size_t head_base = size_t(h) * size_t(C) * size_t(QV) + size_t(qv);
    const size_t own_pi = head_base + size_t(NHIST) * size_t(QV);

    float mx_ = pm[own_pi];
    for (uint c = 0u; c < active_hist; ++c) {
        mx_ = metal::max(mx_, pm[head_base + size_t(c) * size_t(QV)]);
    }
    float lsum = 0.0f;
    float o = 0.0f;
    for (uint c = 0u; c < active_hist; ++c) {
        const size_t pi = head_base + size_t(c) * size_t(QV);
        const float mc = pm[pi];
        const float w = (mc == -INFINITY) ? 0.0f : metal::fast::exp(mc - mx_);
        lsum = metal::fma(pl[pi], w, lsum);
        o = metal::fma(pacc[pi * 128u + d], w, o);
    }
    {
        const float mc = pm[own_pi];
        const float w = (mc == -INFINITY) ? 0.0f : metal::fast::exp(mc - mx_);
        lsum = metal::fma(pl[own_pi], w, lsum);
        o = metal::fma(pacc[own_pi * 128u + d], w, o);
    }
    const T val = static_cast<T>(o / lsum);
    if (OUT_ROWS) {
        out[((size_t(qv % uint(R)) * (uint(HK) * uint(G)) + size_t(h) * uint(G) + size_t(qv / uint(R))) * 128u + d)] = val;
    } else {
        out[((size_t(h) * uint(G) + size_t(qv / uint(R))) * uint(R) + size_t(qv % uint(R))) * 128u + d] = val;
    }
"""


# Experimental W2-4 native bfloat MMA long-global drafter attention (OFF by default;
# MTPLX_INKLING_EXP_BFLOAT_MMA=1 opts in on GPUs passing attend_nax.bfloat_mma_supported()).
# Uses simdgroup_bfloat8x8 x simdgroup_bfloat8x8 -> simdgroup_float8x8 (strict FP32 accumulators),
# halving K/V TG staging from 8 KiB to 4 KiB and removing FP32 bit-shift unpacks.
_ATTEND_LONG_BF16_MMA = r"""
    const uint c = threadgroup_position_in_grid.x;
    const uint h = threadgroup_position_in_grid.y;
    const uint zg = threadgroup_position_in_grid.z;
    const uint sgi = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;
    constexpr uint NTHREADS = 32u * uint(QB);
    constexpr uint QV = uint(G) * uint(R);
    const uint S = uint(hk_shape[2]);
    const uint NHIST = (S + uint(CHUNK) - 1u) / uint(CHUNK);
    const uint C = NHIST + 1u;
    const uint qb = uint(QB) * zg + sgi;
    const bool block_live = (8u * qb) < QV;

    const uint valid_cnt = metal::min(cnt[0], S);
    const bool own = (c == NHIST);
    const uint start = own ? 0u : c * uint(CHUNK);
    const uint end = own ? uint(R) : metal::min(start + uint(CHUNK), valid_cnt);
    if (!own && start >= end) {
        return;
    }

    // Halved TG footprint vs _ATTEND_LONG: 4 KiB for K/V bfloat16 staging (zero unpack!).
    threadgroup bfloat16_t ks[8 * 128];
    threadgroup bfloat16_t vs[8 * 128];
    threadgroup float tile_all[QB][64];
    threadgroup bfloat16_t prob_all[QB][64];
    threadgroup float fac_all[QB][64];
    threadgroup float* tl = tile_all[sgi];
    threadgroup bfloat16_t* pt = prob_all[sgi];
    threadgroup float* fc = fac_all[sgi];

    const float scale = as_type<float>(uint(SCALE));

    simdgroup_bfloat8x8 qt[16];
    for (uint s2 = 0u; s2 < uint(QB); ++s2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint qb2 = uint(QB) * zg + s2;
        for (uint i = tid; i < 8u * 128u; i += NTHREADS) {
            const uint qi2 = i >> 7;
            const uint d = i & 127u;
            const uint qv2 = 8u * qb2 + qi2;
            ks[i] = (qv2 < QV)
                ? bfloat16_t(scale * float(q[((size_t(h) * uint(G) + (qv2 / uint(R))) * uint(R) + (qv2 % uint(R))) * 128u + d]))
                : bfloat16_t(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s2 == sgi) {
            for (uint b = 0u; b < 16u; ++b) {
                simdgroup_load(qt[b], ks + 8u * b, 128, ulong2(0, 0), true);
            }
        }
    }

    // Strictly FP32 accumulator policy!
    simdgroup_float8x8 acc_o[16];
    for (uint b = 0u; b < 16u; ++b) {
        acc_o[b] = simdgroup_float8x8(0.0f);
    }
    const uint qi = lane >> 2;
    const uint kp2 = 2u * (lane & 3u);
    float m_run = -INFINITY;
    float l_run = 0.0f;

    constexpr uint PIECES = 256u;
    constexpr uint PER = (PIECES + NTHREADS - 1u) / NTHREADS;
    uint4 pre[PER];

    if (!own) {
        const device bfloat16_t* kg = hk + size_t(h) * size_t(S) * 128u;
        const device bfloat16_t* vg = hv + size_t(h) * size_t(S) * 128u;
        const uint full_end = start + ((end - start) & ~7u);

        for (uint u = 0u; u < PER; ++u) {
            const uint piece = tid + u * NTHREADS;
            pre[u] = uint4(0);
            if (piece < PIECES) {
                const uint is_v = piece >> 7;
                const uint key = (piece >> 4) & 7u;
                const uint part = piece & 15u;
                const uint j = start + key;
                if (j < end) {
                    const device bfloat16_t* src = (is_v ? vg : kg) + size_t(j) * 128u;
                    pre[u] = *reinterpret_cast<const device uint4*>(src + 8u * part);
                }
            }
        }

        for (uint t0 = start; t0 < full_end; t0 += 8u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint u = 0u; u < PER; ++u) {
                const uint piece = tid + u * NTHREADS;
                if (piece < PIECES) {
                    const uint is_v = piece >> 7;
                    const uint key = (piece >> 4) & 7u;
                    const uint part = piece & 15u;
                    threadgroup bfloat16_t* dst = (is_v ? vs : ks) + key * 128u + 8u * part;
                    *reinterpret_cast<threadgroup uint4*>(dst) = pre[u];
                }
            }
            const uint next_t0 = t0 + 8u;
            if (next_t0 < full_end) {
                for (uint u = 0u; u < PER; ++u) {
                    const uint piece = tid + u * NTHREADS;
                    if (piece < PIECES) {
                        const uint is_v = piece >> 7;
                        const uint key = (piece >> 4) & 7u;
                        const uint part = piece & 15u;
                        const device bfloat16_t* src = (is_v ? vg : kg) + size_t(next_t0 + key) * 128u;
                        pre[u] = *reinterpret_cast<const device uint4*>(src + 8u * part);
                    }
                }
            } else if (next_t0 < end) {
                for (uint u = 0u; u < PER; ++u) {
                    const uint piece = tid + u * NTHREADS;
                    pre[u] = uint4(0);
                    if (piece < PIECES) {
                        const uint is_v = piece >> 7;
                        const uint key = (piece >> 4) & 7u;
                        const uint part = piece & 15u;
                        const uint j = next_t0 + key;
                        if (j < end) {
                            const device bfloat16_t* src = (is_v ? vg : kg) + size_t(j) * 128u;
                            pre[u] = *reinterpret_cast<const device uint4*>(src + 8u * part);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!block_live) continue;

            simdgroup_float8x8 s_t = simdgroup_float8x8(0.0f);
            for (uint b = 0u; b < 16u; ++b) {
                simdgroup_bfloat8x8 kb;
                simdgroup_load(kb, ks + 8u * b, 128);
                simdgroup_multiply_accumulate(s_t, kb, qt[b], s_t);
            }
            simdgroup_store(s_t, tl, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float e0 = tl[kp2 * 8u + qi];
            float e1 = tl[(kp2 + 1u) * 8u + qi];
            float tile_max = metal::max(e0, e1);
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(2)));
            const float m_new = metal::max(m_run, tile_max);
            const float alpha = (m_run == -INFINITY) ? 0.0f
                              : ((m_run == m_new) ? 1.0f : metal::fast::exp(m_run - m_new));
            e0 = (m_new == -INFINITY) ? 0.0f : metal::fast::exp(e0 - m_new);
            e1 = (m_new == -INFINITY) ? 0.0f : metal::fast::exp(e1 - m_new);
            float part_sum = e0 + e1;
            part_sum += simd_shuffle_xor(part_sum, ushort(1));
            part_sum += simd_shuffle_xor(part_sum, ushort(2));
            l_run = l_run * alpha + part_sum;
            m_run = m_new;
            pt[qi * 8u + kp2] = bfloat16_t(e0);
            pt[qi * 8u + kp2 + 1u] = bfloat16_t(e1);
            const bool skip_scale = simd_all(alpha == 1.0f);
            if (!skip_scale) {
                fc[qi * 8u + kp2] = alpha;
                fc[qi * 8u + kp2 + 1u] = alpha;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_bfloat8x8 p8;
            simdgroup_load(p8, pt, 8);
            if (skip_scale) {
                for (uint b = 0u; b < 16u; ++b) {
                    simdgroup_bfloat8x8 vb;
                    simdgroup_load(vb, vs + 8u * b, 128);
                    simdgroup_multiply_accumulate(acc_o[b], p8, vb, acc_o[b]);
                }
            } else {
                simdgroup_float8x8 f8;
                simdgroup_load(f8, fc, 8);
                for (uint b = 0u; b < 16u; ++b) {
                    simdgroup_bfloat8x8 vb;
                    simdgroup_load(vb, vs + 8u * b, 128);
                    acc_o[b].thread_elements()[0] *= f8.thread_elements()[0];
                    acc_o[b].thread_elements()[1] *= f8.thread_elements()[1];
                    simdgroup_multiply_accumulate(acc_o[b], p8, vb, acc_o[b]);
                }
            }
        }

        if (full_end < end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint u = 0u; u < PER; ++u) {
                const uint piece = tid + u * NTHREADS;
                if (piece < PIECES) {
                    const uint is_v = piece >> 7;
                    const uint key = (piece >> 4) & 7u;
                    const uint part = piece & 15u;
                    threadgroup bfloat16_t* dst = (is_v ? vs : ks) + key * 128u + 8u * part;
                    *reinterpret_cast<threadgroup uint4*>(dst) = pre[u];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (block_live) {
                simdgroup_float8x8 s_t = simdgroup_float8x8(0.0f);
                for (uint b = 0u; b < 16u; ++b) {
                    simdgroup_bfloat8x8 kb;
                    simdgroup_load(kb, ks + 8u * b, 128);
                    simdgroup_multiply_accumulate(s_t, kb, qt[b], s_t);
                }
                simdgroup_store(s_t, tl, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                const uint rem = end - full_end;
                float e0 = (kp2 < rem) ? tl[kp2 * 8u + qi] : -INFINITY;
                float e1 = (kp2 + 1u < rem) ? tl[(kp2 + 1u) * 8u + qi] : -INFINITY;
                float tile_max = metal::max(e0, e1);
                tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
                tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(2)));
                const float m_new = metal::max(m_run, tile_max);
                const float alpha = (m_run == -INFINITY) ? 0.0f
                                  : ((m_run == m_new) ? 1.0f : metal::fast::exp(m_run - m_new));
                e0 = (e0 == -INFINITY) ? 0.0f : metal::fast::exp(e0 - m_new);
                e1 = (e1 == -INFINITY) ? 0.0f : metal::fast::exp(e1 - m_new);
                float part_sum = e0 + e1;
                part_sum += simd_shuffle_xor(part_sum, ushort(1));
                part_sum += simd_shuffle_xor(part_sum, ushort(2));
                l_run = l_run * alpha + part_sum;
                m_run = m_new;
                pt[qi * 8u + kp2] = bfloat16_t(e0);
                pt[qi * 8u + kp2 + 1u] = bfloat16_t(e1);
                fc[qi * 8u + kp2] = alpha;
                fc[qi * 8u + kp2 + 1u] = alpha;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_bfloat8x8 p8;
                simdgroup_float8x8 f8;
                simdgroup_load(p8, pt, 8);
                simdgroup_load(f8, fc, 8);
                for (uint b = 0u; b < 16u; ++b) {
                    simdgroup_bfloat8x8 vb;
                    simdgroup_load(vb, vs + 8u * b, 128);
                    acc_o[b].thread_elements()[0] *= f8.thread_elements()[0];
                    acc_o[b].thread_elements()[1] *= f8.thread_elements()[1];
                    simdgroup_multiply_accumulate(acc_o[b], p8, vb, acc_o[b]);
                }
            }
        }
    } else {
        for (uint t0 = 0u; t0 < uint(R); t0 += 8u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint u = 0u; u < PER; ++u) {
                const uint piece = tid + u * NTHREADS;
                if (piece < PIECES) {
                    const uint is_v = piece >> 7;
                    const uint key = (piece >> 4) & 7u;
                    const uint part = piece & 15u;
                    const uint j = t0 + key;
                    uint4 w = uint4(0);
                    if (j < uint(R)) {
                        const device bfloat16_t* src = is_v
                            ? (OV_ROWS ? (ov + (size_t(j) * uint(HK) + size_t(h)) * 128u)
                                       : (ov + (size_t(h) * uint(R) + size_t(j)) * 128u))
                            : (ok + (size_t(h) * uint(R) + size_t(j)) * 128u);
                        w = *reinterpret_cast<const device uint4*>(src + 8u * part);
                    }
                    threadgroup bfloat16_t* dst = (is_v ? vs : ks) + key * 128u + 8u * part;
                    *reinterpret_cast<threadgroup uint4*>(dst) = w;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!block_live) continue;
            simdgroup_float8x8 s_t = simdgroup_float8x8(0.0f);
            for (uint b = 0u; b < 16u; ++b) {
                simdgroup_bfloat8x8 kb;
                simdgroup_load(kb, ks + 8u * b, 128);
                simdgroup_multiply_accumulate(s_t, kb, qt[b], s_t);
            }
            simdgroup_store(s_t, tl, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const uint rem = metal::min(8u, uint(R) - t0);
            float e0 = (kp2 < rem) ? tl[kp2 * 8u + qi] : -INFINITY;
            float e1 = (kp2 + 1u < rem) ? tl[(kp2 + 1u) * 8u + qi] : -INFINITY;
            float tile_max = metal::max(e0, e1);
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(2)));
            const float m_new = metal::max(m_run, tile_max);
            const float alpha = (m_run == -INFINITY) ? 0.0f
                              : ((m_run == m_new) ? 1.0f : metal::fast::exp(m_run - m_new));
            e0 = (e0 == -INFINITY) ? 0.0f : metal::fast::exp(e0 - m_new);
            e1 = (e1 == -INFINITY) ? 0.0f : metal::fast::exp(e1 - m_new);
            float part_sum = e0 + e1;
            part_sum += simd_shuffle_xor(part_sum, ushort(1));
            part_sum += simd_shuffle_xor(part_sum, ushort(2));
            l_run = l_run * alpha + part_sum;
            m_run = m_new;
            pt[qi * 8u + kp2] = bfloat16_t(e0);
            pt[qi * 8u + kp2 + 1u] = bfloat16_t(e1);
            fc[qi * 8u + kp2] = alpha;
            fc[qi * 8u + kp2 + 1u] = alpha;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_bfloat8x8 p8;
            simdgroup_float8x8 f8;
            simdgroup_load(p8, pt, 8);
            simdgroup_load(f8, fc, 8);
            for (uint b = 0u; b < 16u; ++b) {
                simdgroup_bfloat8x8 vb;
                simdgroup_load(vb, vs + 8u * b, 128);
                acc_o[b].thread_elements()[0] *= f8.thread_elements()[0];
                acc_o[b].thread_elements()[1] *= f8.thread_elements()[1];
                simdgroup_multiply_accumulate(acc_o[b], p8, vb, acc_o[b]);
            }
        }
    }

    if (!block_live) return;
    const size_t row0 = (size_t(h) * size_t(C) + size_t(c)) * size_t(QV) + size_t(8u * qb);
    for (uint b = 0u; b < 16u; ++b) {
        simdgroup_store(acc_o[b], pacc + row0 * 128u + 8u * b, 128);
    }
    if ((lane & 3u) == 0u) {
        pm[row0 + qi] = m_run;
        pl[row0 + qi] = l_run;
    }
"""


@lru_cache(maxsize=None)
def _attend_long_kernels():
    partials = launch_limits.kernel(
        name="mtplx_inkling_f1_draft_attend_long",
        input_names=["q", "hk", "hv", "ok", "ov", "cnt"],
        output_names=["pm", "pl", "pacc"],
        source=_ATTEND_LONG,
        header=_ATTEND_LONG_HEADER,
    )
    merge = launch_limits.kernel(
        name="mtplx_inkling_f1_draft_merge_long",
        input_names=["pm", "pl", "pacc", "cnt"],
        output_names=["out"],
        source=_MERGE_LONG,
    )
    return partials, merge


@lru_cache(maxsize=None)
def _attend_long_bf16_mma_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_exp_draft_attend_long_bf16",
        input_names=["q", "hk", "hv", "ok", "ov", "cnt"],
        output_names=["pm", "pl", "pacc"],
        source=_ATTEND_LONG_BF16_MMA,
        header="#include <metal_simdgroup_matrix>\n",
    )


def draft_attention_long(q, keys, values, own_k, own_v, count, *,
                         ov_rows: bool = False, out_rows: bool = False,
                         chunk: int | None = None):
    """Tiled ``simdgroup_float8x8`` long-global drafter attention (Class B, 100% replay-compatible).

    Reads global ``keys``/``values`` ``(1, Hk, S, 128)`` with 16-byte ``uint4`` double-buffered
    prefetch and computes ``S^T = K . Q^T`` and ``O += P . V`` on 8x8 simdgroup matrices.
    Grid and output shapes depend ONLY on ``slots`` (never on ``count``), and ``S`` is read at
    runtime from ``hk_shape[2]`` so Metal compiles once per ``CHUNK`` rather than per bank bucket.
    When ``MTPLX_INKLING_EXP_BFLOAT_MMA=1`` on a GPU passing ``attend_nax.bfloat_mma_supported()``
    with BF16 streams, dispatches the native ``simdgroup_bfloat8x8 -> float8x8`` experiment.
    """
    from . import attend_nax
    from .routes import count as _count_route

    _, hq, rows, dim = q.shape
    hk, slots = keys.shape[1], keys.shape[2]
    group = hq // hk
    qv = group * rows
    if (dim != 128 or qv % 8 or q.dtype not in (mx.bfloat16, mx.float16)
            or keys.dtype != q.dtype or values.dtype != q.dtype):
        raise ValueError("draft_attention_long: requires D=128, (G*R)%8==0, bf16/f16")
    chunk = int(chunk or _long_chunk(slots))
    if chunk % 8:
        raise ValueError("draft_attention_long: chunk must be a multiple of 8")
    nhist = -(-slots // chunk)
    chunks = nhist + 1
    qblocks = qv // 8
    qb = min(qblocks, 4)
    z_groups = -(-qblocks // qb)
    cnt_a = count.astype(mx.uint32).reshape(1) if isinstance(count, mx.array) else mx.array([int(count)], mx.uint32)
    partials, merge = _attend_long_kernels()

    use_bf16_mma = False
    if attend_nax.exp_bfloat_mma_enabled():
        if q.dtype == mx.bfloat16 and attend_nax.bfloat_mma_supported():
            use_bf16_mma = True
            _count_route("exp.inkling.bfloat_mma.draft_long_attend")
        else:
            _count_route("exp.inkling.bfloat_mma.draft_long_attend.fallback")

    if use_bf16_mma:
        pm, pl, pacc = _attend_long_bf16_mma_kernel()(
            inputs=[q, keys, values, own_k if own_k.dtype == keys.dtype else own_k.astype(keys.dtype),
                    own_v if own_v.dtype == values.dtype else own_v.astype(values.dtype), cnt_a],
            template=[
                ("G", group), ("R", rows), ("HK", hk),
                ("CHUNK", chunk), ("QB", qb), ("OV_ROWS", bool(ov_rows)), ("SCALE", _SCALE_128_BITS),
            ],
            grid=(32 * qb * chunks, hk, z_groups),
            threadgroup=(32 * qb, 1, 1),
            output_shapes=[(hk, chunks, qv), (hk, chunks, qv), (hk, chunks, qv, 128)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
    else:
        pm, pl, pacc = partials(
            inputs=[q, keys, values, own_k if own_k.dtype == keys.dtype else own_k.astype(keys.dtype),
                    own_v if own_v.dtype == values.dtype else own_v.astype(values.dtype), cnt_a],
            template=[
                ("T", q.dtype), ("G", group), ("R", rows), ("HK", hk),
                ("CHUNK", chunk), ("QB", qb), ("OV_ROWS", bool(ov_rows)), ("SCALE", _SCALE_128_BITS),
            ],
            grid=(32 * qb * chunks, hk, z_groups),
            threadgroup=(32 * qb, 1, 1),
            output_shapes=[(hk, chunks, qv), (hk, chunks, qv), (hk, chunks, qv, 128)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
    out_shape = (1, rows, hq * dim) if out_rows else q.shape
    (out,) = merge(
        inputs=[pm, pl, pacc, cnt_a],
        template=[
            ("T", q.dtype), ("G", group), ("R", rows), ("HK", hk),
            ("CHUNK", chunk), ("OUT_ROWS", bool(out_rows)),
        ],
        grid=(qv * 128, hk, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[q.dtype],
    )
    return out


@lru_cache(maxsize=None)
def _attend_kernels():
    partials = launch_limits.kernel(
        name="mtplx_inkling_l7_draft_attend",
        input_names=["q", "hk", "hv", "ok", "ov", "meta"],
        output_names=["pm", "pl", "pacc"],
        source=_ATTEND,
    )
    merge = launch_limits.kernel(
        name="mtplx_inkling_l7_draft_merge",
        input_names=["pm", "pl", "pacc"],
        output_names=["out"],
        source=_MERGE,
    )
    return partials, merge


def draft_attention(q, keys, values, own_k, own_v, count, newest, *, ring: bool, chunk: int | None = None):
    """Softmax attention of a drafter block: ``q`` (1, Hq, R, D) against the history ``keys``,
    ``values`` (1, Hk, S, D) (a ring when ``ring``, else a bank) and the block's own rows
    ``own_k``, ``own_v`` (1, Hk, R, D), scale ``D ** -0.5``. Float32 inside; bfloat16 or float16
    in and out (the drafter's own type: the FP16 siblings for M1 and M2 keep float16)."""
    _, hq, rows, dim = q.shape
    hk, slots = keys.shape[1], keys.shape[2]
    group = hq // hk
    qps = group * rows // 8
    if (group * rows % 8 or dim % 32 or q.dtype not in (mx.bfloat16, mx.float16) or keys.dtype != q.dtype
            or values.dtype != q.dtype):
        raise ValueError("draft_attention: 8 simdgroups share the query vectors (bf16 or f16, D a multiple of 32)")
    if (
        not ring
        and chunk is None
        and draft_long_attend_enabled()
        and slots >= DRAFT_LONG_ATTEND_FROM
        and dim == 128
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
    ):
        return draft_attention_long(q, keys, values, own_k, own_v, count, ov_rows=False, out_rows=False)
    chunk = int(chunk or _chunk(slots, ring))
    if chunk % _TILE:
        raise ValueError("draft_attention: the chunk is a whole number of tiles")
    chunks = -(-slots // chunk) + 1
    template = [("T", q.dtype), ("G", group), ("R", rows), ("D", dim), ("S", slots), ("CHUNK", chunk),
                ("TK", _TILE), ("QPS", qps), ("RING", bool(ring))]
    meta = mx.stack([count.astype(mx.uint32).reshape(()), newest.astype(mx.uint32).reshape(())])
    partials, merge = _attend_kernels()
    pm, pl, pacc = partials(
        inputs=[q, keys, values, own_k.astype(keys.dtype), own_v.astype(values.dtype), meta],
        template=template,
        grid=(256 * chunks, hk, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(hk * chunks * group * rows,), (hk * chunks * group * rows,),
                       (hk * chunks * group * rows * dim,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    (out,) = merge(
        inputs=[pm, pl, pacc],
        template=template,
        grid=(group * rows * dim, hk, 1),
        threadgroup=(dim, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )
    return out


def _block(block, hidden, residual, view: DraftView, index: int):
    """``DraftBlock.__call__`` with its attention read in place (see the module docstring)."""
    summed = hidden if residual is None else hidden.astype(mx.float32) + residual.astype(mx.float32)
    x = block.normalize(summed, "input_layernorm").astype(hidden.dtype)
    q_rows, k_rows, v_rows = block.project_qkv(x)
    q = block.rotate(block.normalize(q_rows.transpose(0, 2, 1, 3), "self_attn.q_norm"), view.offset)
    k = block.rotate(block.normalize(k_rows.transpose(0, 2, 1, 3), "self_attn.k_norm"), view.offset)
    v = v_rows.transpose(0, 2, 1, 3)
    window = view.windows[index]
    if draft_kernel_on():
        out = draft_attention(q, view.keys[index], view.values[index], k, v,
                              view.count if window else view.length, view.newest, ring=bool(window))
    else:
        out = mx.fast.scaled_dot_product_attention(
            q,
            mx.concatenate([view.keys[index], k], axis=2),
            mx.concatenate([view.values[index], v], axis=2),
            scale=block.cfg["head_dim"] ** -0.5,
            mask=_valid(view, index, x.shape[1]),
        )
    from ..model import linear

    attn = linear(out.transpose(0, 2, 1, 3).reshape(*x.shape[:2], -1), block.w["self_attn.o_proj.weight"])
    summed = summed.astype(hidden.dtype).astype(mx.float32) + attn.astype(mx.float32)
    y = block.normalize(summed, "post_attention_layernorm").astype(hidden.dtype)
    gate, up = block.project_gate_up(y)
    return linear((nn.silu(gate.astype(mx.float32)) * up.astype(mx.float32)).astype(y.dtype),
                  block.w["mlp.down_proj.weight"]), summed.astype(hidden.dtype)


def propose(drafter, target, anchor, view: DraftView, count_: int, *, position, seed, temperature=1.0,
            sample=True, cap=None, params=None, filters=None):
    """``fast.draft.propose`` on the fixed-layout drafter: (ids (count,) int32, DraftLaw).
    ``params`` (``round.law_params(1, temperature, cap)``) gives a sampled law's temperature
    as data."""
    from ..model import linear

    if not 1 <= count_ < drafter.width:
        raise ValueError("DSpark proposal count exceeds its trained block")
    greedy = (not sample) or (not temperature or temperature <= 0)
    if cap is None:
        cap = target.config.get("final_logit_softcapping") or 0.0
    anchor_ids = anchor.astype(mx.int32).reshape(1, 1)
    embed = fast_embed(target, anchor_ids)
    dtype = embed.dtype
    masks = mx.broadcast_to(drafter.mask, (1, drafter.width - 1, embed.shape[-1]))
    h, residual = mx.concatenate([embed, masks], axis=1), None
    for i, block in enumerate(drafter.blocks):
        h, residual = _block(block, h, residual, view, i)
    h = mx.fast.rms_norm(
        h.astype(mx.float32) + residual.astype(mx.float32),
        drafter.output_norm,
        drafter.cfg["rms_norm_eps"],
    ).astype(dtype)[:, 1 : count_ + 1]
    from ..precision import AffineWeight

    from . import draft_table

    table = draft_table.bind(drafter, target)       # class B, MTPLX_INKLING_DRAFT_TABLE (off by default)
    draft_head = drafter.draft_head(target) if hasattr(drafter, "draft_head") else target.unembed
    head = draft_head if table is None else table.head
    base = None
    if isinstance(head, AffineWeight):
        # A packed head (Bare Speed, Optimized Speed): lane L1's launch, one read of the codes for
        # all the proposal rows (MLX's 2-to-24-row product reads them per row block, 2.7 against
        # 1.9 ms at 8 rows); fed float32, as the verify's head is (a bf16 row widened inside the
        # launch: the same values, no cast launch). Where it refuses (a stored form it does not take,
        # a failed first-use proof on this Mac), MLX's product, counted.
        from .qproduct import STREAM_TYPES, affine_product

        width = drafter.vocab if table is None else None
        try:
            if h.dtype in STREAM_TYPES:
                base = affine_product(h, head, widen=True)[..., :width]
            else:
                base = affine_product(h.astype(mx.float32), head)[..., :width]
        except RuntimeError:
            count("fallback.draft_head.affine_launch_refused")
    if base is None:
        base = linear(h, head)[..., : (drafter.vocab if table is None else None)]
    rank = drafter.cfg["markov_rank"]
    weights = drafter.markov["rnn_proj.weight"].astype(mx.float32)
    inputs = mx.concatenate([h, mx.broadcast_to(view.last, h.shape)], axis=-1)
    conditioned = linear(inputs.astype(mx.float32), weights[:, 2 * rank :]) + drafter.markov[
        "rnn_proj.bias"
    ].astype(mx.float32)
    packed_fold = (
        drafter.fold_packed(target.unembed)
        if table is None and hasattr(drafter, "fold_packed")
        else None
    )
    folded = None if packed_fold is not None else (drafter.fold(target.unembed) if table is None else table.folded)
    from .matvec import matvec

    start = position.astype(mx.uint32).reshape(())
    # Kept constants, not fresh host scalars, anywhere in the program (see round.commit_count):
    # the same values, so the same bits.
    state = fast_round._const([[0.0] * rank], dtype)
    one = fast_round._const(1.0, dtype)
    prev = anchor_ids.reshape(1)
    picks, laws, stats, confidence = [], [], [], []
    for i in range(count_):
        step_in = mx.concatenate([state, drafter.markov["markov_w1.weight"][prev]], axis=-1)
        # The drafter's products as the library's mat-vec in launches of ours (fast/matvec.py), bit for bit.
        update = (matvec(step_in.astype(mx.float32), weights, cols=2 * rank) + conditioned[:, i]).astype(dtype)
        gate, candidate, output = mx.split(update, 3, axis=-1)
        gate = mx.sigmoid(gate.astype(mx.float32)).astype(dtype)
        state = gate * state + (one - gate) * mx.tanh(candidate.astype(mx.float32)).astype(dtype)
        signal = mx.tanh(output.astype(mx.float32)).astype(dtype)
        if packed_fold is not None:
            fq, fb = packed_fold
            bias = fq.product(signal) + fb
        else:
            bias = matvec(signal, folded, cols=folded.shape[1] - 1, bias_col=folded.shape[1] - 1)
        scores = base[:, i] + bias
        if table is not None:
            scores = draft_table.expand(table, scores)
        if greedy:
            law, st = fast_round.law_rows(scores, temperature=None, cap=0.0, write=True)
        else:
            law, st, _ = fast_round.sampled_rows(scores, temperature=temperature, cap=cap,
                                                 params=params, filters=filters)
        token, lse = fast_round.sample_rows(law, st, positions=(start + fast_round._const(i, mx.uint32)).reshape(1), seed=seed,
                                            purpose=fast_round.PURPOSE_DRAFT, greedy=greedy)
        prev = token
        picks.append(token)
        laws.append(law)
        stats.append(st)
        if not greedy:
            confidence.append((mx.take_along_axis(law, token[:, None], axis=1)[:, 0] - lse[:, 0]) - lse[:, 1])
    ids = mx.concatenate(picks)
    law = fast_round.DraftLaw(mx.concatenate(laws), mx.concatenate(stats), point_mass=greedy,
                              log_q=mx.concatenate(confidence) if confidence else None)
    return ids, law


# ------------------------------------------------------------------------------- a round
def round_function(rt, anchor, position, seed, view: DraftView, round_state, proposals: int, *,
                   temperature: float, draft_temperature: float, stages, params=None, draft_params=None,
                   stops=None, remaining=None, filters=None, draft_filters=None, zero_undo=None):
    """The round as MLX builds it (lazy): [packet, ids (W,), logits, captures..., deltas...].
    What the program records and what serves when no program is live. ``params`` and
    ``draft_params`` carry the sampled temperatures as data (``round.law_params``).

    With ``stops`` ((S,) int32, padded with -2) and ``remaining`` ((1,) int32) the round also
    commits. In zero-undo mode (default when native ``commit_kv_pair`` is available), returns
    ``[packet, ids, [kept, emitted] (2,) uint32, logits, captures..., target_new..., draft_new...,
    last]`` with zero undo buffers and zero delta outputs; otherwise returns the legacy undo layout."""
    model = rt.model
    # Lane F1: the drafter's glue in launches of ours (fast/draft_glue.py, the same bits);
    # MTPLX_INKLING_DRAFT_GLUE=0 serves propose below.
    from . import commit_launches, draft_glue

    proposer = draft_glue.propose if draft_glue.enabled() and draft_kernel_on() else propose
    ids, law = proposer(rt.drafter, model, anchor, view, proposals, position=position, seed=seed,
                        temperature=draft_temperature, params=draft_params, filters=draft_filters)
    block = mx.concatenate([anchor.astype(mx.int32).reshape(1), ids])
    logits, captures, deltas = decode_panel(model, block, round_state, stages=stages)
    packet = fast_round.decide(logits[0], ids, position=position, seed=seed,
                               temperature=temperature, draft=law, params=params, filters=filters)
    if stops is None:
        return [packet, block, *engine_site.flatten(logits, captures, deltas)]
    rows = proposals + 1
    use_zu = zero_undo_commit_enabled() if zero_undo is None else bool(zero_undo)
    if use_zu:
        kept_emitted, max_keep = commit_launches.commit_bounds(packet, rows, stops, remaining)
        kept = kept_emitted[:1]
        target_new = _commit_target_inplace(round_state, deltas, kept, max_keep, rows)
        draft_new, last = _observe_draft_inplace(rt.drafter, view, captures, kept, max_keep, rows)
        return [packet, block, kept_emitted, logits, *captures, *target_new, *draft_new, last]
    # Legacy undo committing path (MTPLX_INKLING_ROUND_COMMIT_ZERO_UNDO=0 rollback).
    kept, emitted = fast_round.commit_count(packet, rows, stops=stops, remaining=remaining)
    kept = mx.where(packet[1] == fast_round._const(0, packet.dtype), kept, mx.zeros_like(kept))
    target_new, target_undo = _commit_target(round_state, deltas, kept, rows)
    draft_new, last, draft_undo = _observe_draft(rt.drafter, view, captures, kept, rows)
    return [packet, block, mx.stack([kept, emitted]), *engine_site.flatten(logits, captures, deltas),
            *target_new, *draft_new, last, *target_undo, *draft_undo]


# --------------------------------------------------------------------- the commit inside
_TAILS = """
    uint gid = thread_position_in_grid.x;
    const uint n0 = KEEP * W0, n1 = KEEP * W1, n2 = KEEP * W2, n3 = KEEP * W3;
    if (gid >= n0 + n1 + n2 + n3) return;
    const uint k = kept[0];
    if (gid < n0) { uint r = gid / W0, c = gid % W0, s = r + k;
        o0[gid] = s < KEEP ? t0[s * W0 + c] : p0[(s - KEEP) * W0 + c]; return; }
    gid -= n0;
    if (gid < n1) { uint r = gid / W1, c = gid % W1, s = r + k;
        o1[gid] = s < KEEP ? t1[s * W1 + c] : p1[(s - KEEP) * W1 + c]; return; }
    gid -= n1;
    if (gid < n2) { uint r = gid / W2, c = gid % W2, s = r + k;
        o2[gid] = s < KEEP ? t2[s * W2 + c] : p2[(s - KEEP) * W2 + c]; return; }
    gid -= n2;
    { uint r = gid / W3, c = gid % W3, s = r + k;
        o3[gid] = s < KEEP ? t3[s * W3 + c] : p3[(s - KEEP) * W3 + c]; }
"""

# Per ring slot the round writes: the panel's row where it is kept, the slot's own row where
# it is not (so a rejected row never touches state), and the slot's old row for an undo.
_RING_ROWS = """
    uint gid = thread_position_in_grid.x;
    const uint per = HEADS * ROWS * DIM;
    if (gid >= per) return;
    uint d = gid % DIM, i = (gid / DIM) % ROWS, h = gid / (DIM * ROWS);
    uint slot = (newest[0] + 1 + i) % SLOTS;
    uint src = (h * SLOTS + slot) * DIM + d;
    auto ok = old_k_in[src]; auto ov = old_v_in[src];
    bool keep = i < kept[0];
    upd_k[gid] = keep ? new_k[gid] : ok;
    upd_v[gid] = keep ? new_v[gid] : ov;
    old_k[gid] = ok;
    old_v[gid] = ov;
"""


@lru_cache(maxsize=None)
def _tails_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_l7_tails",
        input_names=["t0", "t1", "t2", "t3", "p0", "p1", "p2", "p3", "kept"],
        output_names=["o0", "o1", "o2", "o3"],
        source=_TAILS,
    )


@lru_cache(maxsize=None)
def _ring_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_l7_ring_rows",
        input_names=["old_k_in", "old_v_in", "new_k", "new_v", "newest", "kept"],
        output_names=["upd_k", "upd_v", "old_k", "old_v"],
        source=_RING_ROWS,
    )


def _ring_slots(newest, slots: int, rows: int):
    """Ring slots of the round's rows, (1, 1, rows, 1) int32 (index layout of put_along_axis)."""
    i = fast_round._const(list(range(rows)), mx.uint32)
    at = (newest.astype(mx.uint32).reshape(()) + fast_round._const(1, mx.uint32) + i) % fast_round._const(slots, mx.uint32)
    return at.astype(mx.int32).reshape(1, 1, rows, 1)


def _write_ring(ring_k, ring_v, new_k, new_v, newest, kept, at):
    """The kept rows into a ring in place (``put_along_axis`` takes the ring's buffer once
    nothing else holds it): (ring_k', ring_v', old_k, old_v)."""
    heads, slots, dim = ring_k.shape[1], ring_k.shape[2], ring_k.shape[3]
    rows = new_k.shape[2]
    upd_k, upd_v, old_k, old_v = _ring_kernel()(
        inputs=[ring_k, ring_v, new_k, new_v, newest.astype(mx.uint32).reshape(1), kept.reshape(1)],
        template=[("HEADS", heads), ("ROWS", rows), ("DIM", dim), ("SLOTS", slots)],
        grid=(heads * rows * dim, 1, 1),
        threadgroup=(min(256, heads * rows * dim), 1, 1),
        output_shapes=[new_k.shape, new_v.shape, new_k.shape, new_v.shape],
        output_dtypes=[ring_k.dtype, ring_v.dtype, ring_k.dtype, ring_v.dtype],
    )
    index = mx.broadcast_to(at, new_k.shape)
    return (mx.put_along_axis(ring_k, index, upd_k, axis=2), mx.put_along_axis(ring_v, index, upd_v, axis=2),
            old_k, old_v)


def _commit_target(st, deltas, kept, rows: int):
    """``DecodeState.commit`` of ``kept`` rows (an array), as a function of the round's arrays.

    Window rings: the kept rows at their slots, other slots unchanged (old rows kept for an
    undo). Global banks: every row at the committed length (rows past ``kept`` lie past the
    new length, where nothing reads them; the bank has room, ``serve`` grows it first).
    Convolution tails: the last three rows of tail + kept rows. Same bytes as the stock commit.
    Returns (per visit [keys, values, tail0..3], per window visit [old keys, old values])."""
    at = _ring_slots(st.newest, st.window, rows)
    start = st.pos.astype(mx.int32).reshape(1)
    kept_u = kept.astype(mx.uint32)
    new, undo = [], []
    for visit, local in enumerate(st.local):
        delta = deltas[visit]
        if local:
            keys, values, newest, _count = st.window_view(visit)
            keys, values, old_k, old_v = _write_ring(keys, values, delta.keys, delta.values, newest, kept_u, at)
            undo += [old_k, old_v]
        else:
            keys, values, _count = st.global_view(visit)
            keys = mx.slice_update(keys, delta.keys, start, axes=(2,))
            values = mx.slice_update(values, delta.values, start, axes=(2,))
        tails = [st.tail(visit, slot) for slot in range(4)]
        widths = [int(t.shape[-1]) for t in tails]
        new_tails = _tails_kernel()(
            inputs=[*tails, *delta.taps, kept_u.reshape(1)],
            template=[("KEEP", int(tails[0].shape[1])), ("W0", widths[0]), ("W1", widths[1]), ("W2", widths[2]),
                      ("W3", widths[3])],
            grid=(int(tails[0].shape[1]) * sum(widths), 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[t.shape for t in tails],
            output_dtypes=[t.dtype for t in tails],
        )
        new += [keys, values, *new_tails]
    return new, undo


# ---------------------------------------------------------------------------
# Toggleable Inkling Round-Program Experiment: Cached Residual Mix
# Single-pass multi-output residual blend + RMSNorm with explicit TG scratch vs
# occupancy checks and strict padded-row WAW safety. W8 `_mix` stays untouched
# as the B1 bit-parity oracle.
# ---------------------------------------------------------------------------

CACHED_RESIDUAL_MIX_ENV = "MTPLX_INKLING_EXP_CACHED_RESIDUAL_MIX"
CACHED_RESIDUAL_MIX_ALIAS_ENV = "MTPLX_INKLING_CACHED_RESIDUAL_MIX"
CACHED_RESIDUAL_MIX_MAX_TG_BYTES = 16 * 1024
CACHED_RESIDUAL_MIX_MAX_SOURCES = 8
CACHED_RESIDUAL_MIX_MAX_OUTPUTS = 8
CACHED_RESIDUAL_MIX_MAX_REGS_PER_THREAD = 64


def cached_residual_mix_enabled() -> bool:
    """Whether the single-pass cached residual mix experiment is opted in (default OFF).

    Honors both ``MTPLX_INKLING_EXP_CACHED_RESIDUAL_MIX`` (primary / scoped override)
    and ``MTPLX_INKLING_CACHED_RESIDUAL_MIX`` (overnight qualification harness alias).
    """
    raw = os.environ.get(CACHED_RESIDUAL_MIX_ENV)
    if raw is None or not raw.strip():
        raw = os.environ.get(CACHED_RESIDUAL_MIX_ALIAS_ENV, "0")
    return raw.strip().lower() in ("1", "on", "true", "yes")


def cached_residual_mix_tg_bytes(n_outputs: int, n_simdgroups: int = 8) -> int:
    """Exact threadgroup scratch bytes for ``cached_residual_mix`` (``sg_sq + inv_rms``)."""
    return int(n_outputs) * (int(n_simdgroups) + 1) * 4


def cached_residual_mix_occupancy_ok(n_sources: int, n_outputs: int, hidden_dim: int) -> tuple[bool, str | None]:
    """Verify TG scratch & per-thread register footprint stay within high-occupancy bounds."""
    ns = int(n_sources)
    no = int(n_outputs)
    d = int(hidden_dim)
    if not (1 <= ns <= CACHED_RESIDUAL_MIX_MAX_SOURCES):
        return False, "sources_bound"
    if not (1 <= no <= CACHED_RESIDUAL_MIX_MAX_OUTPUTS):
        return False, "outputs_bound"
    tg_bytes = cached_residual_mix_tg_bytes(no, 8)
    if tg_bytes > CACHED_RESIDUAL_MIX_MAX_TG_BYTES:
        return False, "tg_scratch_exceeded"
    elems_per_thread = (d + 255) // 256
    if no * elems_per_thread > CACHED_RESIDUAL_MIX_MAX_REGS_PER_THREAD:
        return False, "register_pressure"
    return True, None


def _cached_residual_mix_source(n_sources: int) -> str:
    pick_lines = []
    for i in range(n_sources):
        cond = "if" if i == 0 else "else if"
        pick_lines.append(f"            {cond} (s == {i}u) sv = float(s{i}[row_in + c]);")
    pick_body = "\n".join(pick_lines)
    return f"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint r = threadgroup_position_in_grid.y;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    constexpr uint ELEMS = (uint(D) + 255u) / 256u;

    if (!HAS_ROW_MAP) {{
        (void)row_map;
    }}
    if (r >= uint(LOGICAL_ROWS)) {{
        // Padded row past logical_rows: zero-fill only when unmapped (exclusive row ownership);
        // when HAS_ROW_MAP is active, never write anything (zero WAW hazard!).
        if (!HAS_ROW_MAP) {{
            if (r < uint(OUT_ROWS)) {{
                for (uint o = 0u; o < uint(R_OUT); ++o) {{
                    const size_t row_off = (size_t(o) * size_t(OUT_ROWS) + size_t(r)) * size_t(D);
                    for (uint k = 0u; k < ELEMS; ++k) {{
                        const uint c = tid + k * 256u;
                        if (c < uint(D)) out[row_off + size_t(c)] = T(0);
                    }}
                }}
            }}
        }}
        return;
    }}
    const int dst_r = HAS_ROW_MAP ? int(row_map[r]) : int(r);
    if (dst_r < 0 || dst_r >= OUT_ROWS) {{
        return;
    }}

    float acc[R_OUT][ELEMS];
    #pragma clang loop unroll(full)
    for (uint o = 0u; o < uint(R_OUT); ++o) {{
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < ELEMS; ++k) acc[o][k] = 0.0f;
    }}

    const size_t row_in = size_t(r) * size_t(D);
    // Single DRAM pass over each source s0..s(S-1), reused across all R_OUT outputs in registers.
    for (uint s = 0u; s < uint(S); ++s) {{
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < ELEMS; ++k) {{
            const uint c = tid + k * 256u;
            if (c < uint(D)) {{
                float sv = 0.0f;
{pick_body}
                #pragma clang loop unroll(full)
                for (uint o = 0u; o < uint(R_OUT); ++o) {{
                    acc[o][k] = metal::fma(sv, float(blend[o * uint(S) + s]), acc[o][k]);
                }}
            }}
        }}
    }}

    threadgroup float sg_sq[R_OUT][8];
    threadgroup float inv_rms[R_OUT];
    const float eps = as_type<float>(uint(EPS_BITS));
    for (uint o = 0u; o < uint(R_OUT); ++o) {{
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < ELEMS; ++k) {{
            const uint c = tid + k * 256u;
            if (c < uint(D)) sq = metal::fma(acc[o][k], acc[o][k], sq);
        }}
        sq = simd_sum(sq);
        if (lane == 0u) sg_sq[o][sg] = sq;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {{
        for (uint o = 0u; o < uint(R_OUT); ++o) {{
            float total = (lane < 8u) ? sg_sq[o][lane] : 0.0f;
            total = simd_sum(total);
            if (lane == 0u) inv_rms[o] = metal::precise::rsqrt(total / float(D) + eps);
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint o = 0u; o < uint(R_OUT); ++o) {{
        const float scale = inv_rms[o];
        const size_t row_off = (size_t(o) * size_t(OUT_ROWS) + size_t(dst_r)) * size_t(D);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < ELEMS; ++k) {{
            const uint c = tid + k * 256u;
            if (c < uint(D)) {{
                const float w = float(weights[size_t(o) * size_t(D) + size_t(c)]);
                out[row_off + size_t(c)] = static_cast<T>(acc[o][k] * scale * w);
            }}
        }}
    }}
"""


@lru_cache(maxsize=None)
def _cached_residual_mix_kernel(n_sources: int):
    src_names = [f"s{i}" for i in range(n_sources)]
    return launch_limits.kernel(
        name=f"mtplx_inkling_exp_cached_residual_mix_s{n_sources}",
        input_names=[*src_names, "blend", "weights", "row_map"],
        output_names=["out"],
        source=_cached_residual_mix_source(n_sources),
    )


def cached_residual_mix(
    sources: list[mx.array] | tuple[mx.array, ...],
    blend: mx.array,
    weights: list[mx.array] | tuple[mx.array, ...] | mx.array,
    eps: float,
    *,
    logical_rows: int | None = None,
    out_row_map: mx.array | list[int] | None = None,
    out_rows: int | None = None,
) -> mx.array:
    """Single-launch multi-output residual blend + RMSNorm reading each source once from DRAM.

    Args:
        sources: sequence of ``S`` tensors of shape ``(1, W_pad, D)`` (all matching shape/dtype).
        blend: ``(R_out, S)`` blend coefficients.
        weights: sequence of ``R_out`` norm weight vectors ``(D,)`` or stacked ``(R_out, D)``.
        eps: RMSNorm epsilon.
        logical_rows: active logical rows ``<= W_pad`` (padded rows past this never cause WAW).
        out_row_map: optional ``(W_pad,)`` ``int32`` destination map (``< 0`` = padded/skip;
            all non-negative destinations MUST be unique to guarantee zero WAW races!).
        out_rows: destination row count (default ``W_pad`` when unmapped, else ``max(map) + 1``).

    Returns:
        ``(R_out, out_rows, D)`` in ``sources[0].dtype``.
    """
    n_sources = len(sources)
    if n_sources == 0:
        raise ValueError("cached_residual_mix requires at least one source tensor")
    dtype = sources[0].dtype
    w_pad = int(sources[0].shape[1])
    dim = int(sources[0].shape[2])
    if any(tuple(s.shape) != (1, w_pad, dim) or s.dtype != dtype for s in sources):
        raise ValueError("cached_residual_mix: all sources must share shape (1, W_pad, D) and dtype")
    w_stack = (
        mx.contiguous(weights)
        if isinstance(weights, mx.array)
        else mx.contiguous(mx.stack([w.reshape(dim) for w in weights], axis=0))
    )
    n_outputs = int(w_stack.shape[0])
    blend_f32 = mx.contiguous(blend.astype(mx.float32).reshape(n_outputs, n_sources))
    l_rows = w_pad if logical_rows is None else max(0, min(int(logical_rows), w_pad))

    has_row_map = out_row_map is not None
    if has_row_map:
        rm_list = (
            [int(x) for x in out_row_map.reshape(-1).tolist()]
            if isinstance(out_row_map, mx.array)
            else [int(x) for x in out_row_map]
        )
        if len(rm_list) != w_pad:
            raise ValueError(f"out_row_map length {len(rm_list)} != W_pad {w_pad}")
        active_dsts = [d for d in rm_list[:l_rows] if d >= 0]
        if len(active_dsts) != len(set(active_dsts)):
            count("exp.inkling.cached_residual_mix.declined.waw_duplicate_row")
            raise ValueError(f"cached_residual_mix detected duplicate non-negative out_row_map targets: {active_dsts}")
        dest_rows = int(out_rows) if out_rows is not None else (max(active_dsts) + 1 if active_dsts else 0)
        row_map_arr = mx.array(rm_list, dtype=mx.int32)
    else:
        dest_rows = int(out_rows) if out_rows is not None else w_pad
        row_map_arr = mx.zeros((1,), dtype=mx.int32)

    if dest_rows == 0:
        return mx.zeros((n_outputs, 0, dim), dtype=dtype)

    ok_occ, occ_reason = cached_residual_mix_occupancy_ok(n_sources, n_outputs, dim)
    if (not ok_occ) or mx.default_device() != mx.gpu or not mx.metal.is_available():
        count(f"exp.inkling.cached_residual_mix.fallback.{occ_reason or 'cpu'}")
        out_list = []
        for o in range(n_outputs):
            acc = mx.zeros((1, w_pad, dim), dtype=mx.float32)
            for i, s in enumerate(sources):
                acc = acc + s.astype(mx.float32) * blend_f32[o, i]
            normed = mx.fast.rms_norm(acc, w_stack[o], float(eps)).astype(dtype)[0]  # (W_pad, D)
            if has_row_map:
                out_o = mx.zeros((dest_rows, dim), dtype=dtype)
                for r_i in range(l_rows):
                    d_r = rm_list[r_i]
                    if 0 <= d_r < dest_rows:
                        out_o[d_r] = normed[r_i]
                out_list.append(out_o)
            else:
                if l_rows < dest_rows:
                    out_o = mx.concatenate(
                        [normed[:l_rows], mx.zeros((dest_rows - l_rows, dim), dtype=dtype)], axis=0
                    )
                else:
                    out_o = normed[:dest_rows]
                out_list.append(out_o)
        return mx.stack(out_list, axis=0)

    count(f"exp.inkling.cached_residual_mix.dispatched.s{n_sources}_o{n_outputs}")
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    (out,) = _cached_residual_mix_kernel(n_sources)(
        inputs=[*[mx.contiguous(s) for s in sources], blend_f32, w_stack, row_map_arr],
        template=[
            ("T", dtype),
            ("S", n_sources),
            ("R_OUT", n_outputs),
            ("D", dim),
            ("LOGICAL_ROWS", l_rows),
            ("OUT_ROWS", dest_rows),
            ("HAS_ROW_MAP", bool(has_row_map)),
            ("EPS_BITS", eps_bits),
        ],
        grid=(256, w_pad, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_outputs, dest_rows, dim)],
        output_dtypes=[dtype],
    )
    return out


def _mix(drafter, features, row, weight):
    """``Drafter.mix`` with its sum started from a kept 0.0 (``sum()`` starts from a Python 0, a
    fresh host scalar each call); the same operations in the same order, so the same bits."""
    dtype = features[0].dtype
    mixed = fast_round._const(0.0, mx.float32)
    for i, h in enumerate(features):
        mixed = mixed + h.astype(mx.float32) * drafter.blend[row, i].astype(mx.float32)
    return mx.fast.rms_norm(mixed, weight, drafter.cfg["rms_norm_eps"]).astype(dtype)


def _observe_draft(drafter, view, captures, kept, rows: int):
    """``Drafter.observe`` of the first ``kept`` capture rows, as a function of arrays.

    Every row's context keys and values are projected (one product of ``rows`` rows) and the
    kept ones written: a window block's ring at its slots, the global block's bank at the
    committed length. The projection's row count can change the product's last bits against
    a ``kept``-row product, so the drafter's history may differ from the stock observe in the
    last place: it changes which tokens are proposed, never the output law (class B, as the
    drafter of this program already is). The last mixed feature is the kept rows' last one,
    the same bytes as the stock observe. Returns ([keys, values] per block, last, undo rows)."""
    kept_u = kept.astype(mx.uint32)
    at = _ring_slots(view.newest, max((w for w in view.windows if w), default=1), rows)
    start = view.length.astype(mx.int32).reshape(1)
    cached_all = None
    if cached_residual_mix_enabled() and mx.default_device() == mx.gpu and mx.metal.is_available():
        block_ws = [b.w["dflare_norm.weight"] for b in drafter.blocks] + [drafter.markov["dflare_norm.weight"]]
        n_b = len(drafter.blocks)
        blend_rows = mx.stack([drafter.blend[i] for i in range(n_b)] + [drafter.blend[-1]], axis=0)
        cached_all = cached_residual_mix(captures, blend_rows, block_ws, drafter.cfg["rms_norm_eps"])
    new, undo = [], []
    for index, block in enumerate(drafter.blocks):
        features = (
            cached_all[index : index + 1]
            if cached_all is not None
            else _mix(drafter, captures, index, block.w["dflare_norm.weight"])
        )
        k_heads, values = block.project_kv_ctx(features)
        keys = block.rotate(block.normalize(k_heads, "self_attn.k_norm_ctx"), view.offset)
        ring_k, ring_v = view.keys[index], view.values[index]
        if block.window:
            ring_k, ring_v, old_k, old_v = _write_ring(ring_k, ring_v, keys.astype(ring_k.dtype),
                                                      values.astype(ring_v.dtype), view.newest, kept_u, at)
            undo += [old_k, old_v]
        else:
            ring_k = mx.slice_update(ring_k, keys.astype(ring_k.dtype), start, axes=(2,))
            ring_v = mx.slice_update(ring_v, values.astype(ring_v.dtype), start, axes=(2,))
        new += [ring_k, ring_v]
    mixed = (
        cached_all[-1:]
        if cached_all is not None
        else _mix(drafter, captures, -1, drafter.markov["dflare_norm.weight"])
    )
    last_row = mx.maximum(kept.astype(mx.int32), fast_round._const(1, mx.int32)) - fast_round._const(1, mx.int32)
    last = mx.take(mixed, last_row.reshape(1), axis=1)
    last = mx.where(kept > fast_round._const(0, kept.dtype), last, view.last)
    return new, last, undo


def _commit_kv_inplace(keys, values, new_k, new_v, base_idx, kept, max_keep, *, is_ring: bool):
    """Single-launch C++/Metal in-place KV commit for either a window ring or a global bank."""
    native = engine_site._native_module()
    return native.commit_kv_pair(
        keys,
        values,
        new_k if new_k.dtype == keys.dtype else new_k.astype(keys.dtype),
        new_v if new_v.dtype == values.dtype else new_v.astype(values.dtype),
        base_idx.astype(mx.uint32).reshape(1) if base_idx.dtype != mx.uint32 or base_idx.ndim != 1 else base_idx,
        kept.astype(mx.uint32).reshape(1) if kept.dtype != mx.uint32 or kept.ndim != 1 else kept,
        max_keep.astype(mx.uint32).reshape(1) if max_keep.dtype != mx.uint32 or max_keep.ndim != 1 else max_keep,
        bool(is_ring),
    )


def _commit_target_inplace(st, deltas, kept, max_keep, rows: int):
    """Zero-undo in-place commit of all target visits inside the single round command buffer.

    Each visit's K/V pair is committed in ONE native ``commit_kv_pair`` launch writing ONLY
    ``i < min(kept, max_keep)`` rows (zero undo copies, zero ``put_along_axis``, zero
    ``slice_update``). Consecutive visits' convolution tails are paired into 1 launch per
    2 visits (24 launches instead of 48).
    """
    from . import commit_launches

    kept_u = kept.astype(mx.uint32).reshape(1)
    max_u = max_keep.astype(mx.uint32).reshape(1)
    start_u = st.pos.astype(mx.uint32).reshape(1)
    newest_u = st.newest.astype(mx.uint32).reshape(1)
    visits = len(st.local)
    kv_out = []
    for visit, local in enumerate(st.local):
        delta = deltas[visit]
        if local:
            keys, values, _newest, _count = st.window_view(visit)
            keys, values = _commit_kv_inplace(keys, values, delta.keys, delta.values, newest_u, kept_u, max_u, is_ring=True)
        else:
            keys, values, _count = st.global_view(visit)
            keys, values = _commit_kv_inplace(keys, values, delta.keys, delta.values, start_u, kept_u, max_u, is_ring=False)
        kv_out.append((keys, values))
    tails_out = [None] * visits
    visit = 0
    while visit + 1 < visits:
        ta = [st.tail(visit, slot) for slot in range(4)]
        tb = [st.tail(visit + 1, slot) for slot in range(4)]
        oa, ob = commit_launches.tails_pair(ta, deltas[visit].taps, tb, deltas[visit + 1].taps, kept_u)
        tails_out[visit] = oa
        tails_out[visit + 1] = ob
        visit += 2
    if visit < visits:
        tails = [st.tail(visit, slot) for slot in range(4)]
        widths = [int(t.shape[-1]) for t in tails]
        keep = int(tails[0].shape[1])
        tails_out[visit] = _tails_kernel()(
            inputs=[*tails, *deltas[visit].taps, kept_u],
            template=[("KEEP", keep), ("W0", widths[0]), ("W1", widths[1]), ("W2", widths[2]), ("W3", widths[3])],
            grid=(keep * sum(widths), 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[t.shape for t in tails],
            output_dtypes=[t.dtype for t in tails],
        )
    new = []
    for visit in range(visits):
        keys, values = kv_out[visit]
        new += [keys, values, *tails_out[visit]]
    return new


def _observe_draft_inplace(drafter, view, captures, kept, max_keep, rows: int):
    """Zero-undo in-place drafter observation inside the single round command buffer.

    Uses fused 1-launch ``commit_launches.mix_norm`` (4 launches instead of ~64),
    or single-launch ``cached_residual_mix`` when ``MTPLX_INKLING_EXP_CACHED_RESIDUAL_MIX=1``,
    1-launch ``commit_kv_pair`` per block (3 launches instead of 8, zero undo), and
    1-launch ``commit_launches.select_last_row`` (1 launch instead of 5).
    """
    from . import commit_launches

    kept_u = kept.astype(mx.uint32).reshape(1)
    max_u = max_keep.astype(mx.uint32).reshape(1)
    newest_u = view.newest.astype(mx.uint32).reshape(1)
    start_u = view.length.astype(mx.uint32).reshape(1)
    eps = drafter.cfg["rms_norm_eps"]
    cached_all = None
    if cached_residual_mix_enabled() and mx.default_device() == mx.gpu and mx.metal.is_available():
        block_ws = [b.w["dflare_norm.weight"] for b in drafter.blocks] + [drafter.markov["dflare_norm.weight"]]
        n_b = len(drafter.blocks)
        blend_rows = mx.stack([drafter.blend[i] for i in range(n_b)] + [drafter.blend[-1]], axis=0)
        cached_all = cached_residual_mix(captures, blend_rows, block_ws, eps)
    new = []
    for index, block in enumerate(drafter.blocks):
        w_norm = block.w["dflare_norm.weight"]
        if cached_all is not None:
            features = cached_all[index : index + 1]
        else:
            features = (
                commit_launches.mix_norm(captures, drafter.blend, index, w_norm, eps)
                if mx.default_device() == mx.gpu and mx.metal.is_available()
                else None
            )
            if features is None:
                features = _mix(drafter, captures, index, w_norm)
        k_heads, values = block.project_kv_ctx(features)
        keys = block.rotate(block.normalize(k_heads, "self_attn.k_norm_ctx"), view.offset)
        ring_k, ring_v = view.keys[index], view.values[index]
        ring_k, ring_v = _commit_kv_inplace(
            ring_k, ring_v, keys, values, newest_u if block.window else start_u,
            kept_u, max_u, is_ring=bool(block.window),
        )
        new += [ring_k, ring_v]
    markov_w = drafter.markov["dflare_norm.weight"]
    if cached_all is not None:
        mixed = cached_all[-1:]
    else:
        mixed = (
            commit_launches.mix_norm(captures, drafter.blend, -1, markov_w, eps)
            if mx.default_device() == mx.gpu and mx.metal.is_available()
            else None
        )
        if mixed is None:
            mixed = _mix(drafter, captures, -1, markov_w)
    last = commit_launches.select_last_row(mixed, view.last, kept_u)
    return new, last


class Round:
    """What one served round hands the generation loop (the same objects a stock round has).

    A committing round (``serve(..., stops=..., remaining=...)``) has already written its
    kept rows: ``committed`` is True, ``kept`` and ``emitted`` are the device's walk over the
    packet, and the loop calls ``rewind(kept)`` only when its own walk keeps another count
    (a cancellation, the opt-in repetition guard): the round's writes are undone and the
    stock commit writes that count instead."""

    __slots__ = ("block", "rows", "features", "pending", "packet", "native", "route", "committed", "kept",
                 "emitted", "_rewind", "draft_share", "verify_forward_share", "decoded_packet")

    def __init__(self, block, rows, features, pending, packet, native, route, committed=False, kept=None,
                 emitted=None, rewind=None, draft_share=None, verify_forward_share=None, decoded_packet=None):
        self.block, self.rows, self.features, self.pending = block, rows, features, pending
        self.packet, self.native, self.route = packet, native, route
        self.committed, self.kept, self.emitted, self._rewind = committed, kept, emitted, rewind
        self.draft_share, self.verify_forward_share = draft_share, verify_forward_share
        self.decoded_packet = decoded_packet

    def rewind(self, kept: int) -> None:
        """Undo this round's commit and commit ``kept`` rows the stock way (rare, counted)."""
        if not self.committed:
            raise ValueError("only a committing round can be rewound")
        if kept != self.kept:
            self._rewind(kept)
            self.kept = kept


_LAST: dict[str, Any] = {"route": None, "reason": None, "proposals": 0}
#: geometry -> the stage-path counts its record call took, counted again on each native replay
#: (a replayed round runs no stage function; review 2, finding 11).
_PATHS: dict = {}
#: Stop ids a committing round takes as data (padded with -2).
MAX_STOPS = 32


def last_route() -> dict[str, Any]:
    return dict(_LAST)


def _note(route: str, reason: str | None, proposals: int) -> None:
    _LAST["route"], _LAST["reason"], _LAST["proposals"] = route, reason, proposals
    _LAST.pop("refusal", None)


def reset_route() -> None:
    """A round this program did not serve records no program route (not the last one)."""
    _note(None, None, 0)


def _decline_program(replay, reason: str, proposals: int):
    """A program that will not serve or record this round: the loop's pieces serve it, counted
    ``round.decline.program_<reason>``; the route carries the program's last refusal (its code
    and the launch where its recordings differed)."""
    out = _decline("program_" + reason.replace(":", "_"), proposals)
    if replay.last_refusal is not None:
        _LAST["refusal"] = dict(replay.last_refusal)
    return out


def _decline(reason: str, proposals: int):
    count(f"round.decline.{reason}")
    _note("declined", reason, proposals)
    return None


def _view_from(drafter, arrays) -> DraftView:
    """The drafter view of a round from its inputs (``draft_inputs``' order)."""
    offset, newest, count_rows, length, last = arrays[:5]
    rest = arrays[5:]
    return DraftView(list(rest[0::2]), list(rest[1::2]), offset, newest, count_rows, length, last,
                     [b.window for b in drafter.blocks])


def _grow_bank(entry, need: int) -> None:
    """A global drafter bank with room for ``need`` rows (whole ``BANK_STEP`` steps)."""
    cap = round_up(need, BANK_STEP)
    length = int(entry.offset)
    shape = (entry.keys.shape[0], entry.keys.shape[1], cap, entry.keys.shape[3])
    keys, values = mx.zeros(shape, entry.keys.dtype), mx.zeros(shape, entry.values.dtype)
    keys[:, :, :length, :] = entry.keys[:, :, :length, :]
    values[:, :, :length, :] = entry.values[:, :, :length, :]
    mx.eval(keys, values)
    entry.keys, entry.values = keys, values


def _has_live_entry(replay: Any, geometry: tuple) -> bool:
    """True when ``replay`` already holds a live compiled program for ``geometry`` (capacity-agnostic)."""
    entries = getattr(replay, "_entries", None)
    if not isinstance(entries, dict):
        return False
    for (geom, _layout), entry in entries.items():
        if geom == geometry and entry.state == "live" and entry.program is not None:
            return True
    return False


def experiment_geometry_tags() -> tuple[tuple[str, Any], ...]:
    """Active W2-4 toggleable experiment tags for program-key isolation (empty when all OFF)."""
    from . import attend_nax, draft_ring

    tags: list[tuple[str, Any]] = []
    if attend_nax.exp_21row_enabled():
        tags.append(("exp_21row_attend", True))
    if attend_nax.exp_bfloat_mma_enabled():
        tags.append(("exp_bfloat_mma", True))
    if draft_ring.split_wrap_enabled():
        tags.append(("exp_draft_ring_sw", True))
    if cached_residual_mix_enabled():
        tags.append(("exp_cached_residual_mix", True))
    return tuple(tags)


def _save_ring_slice(arr, newest: int, save_rows: int):
    """Copy the ``save_rows`` ring slots starting at ``(newest + 1) % window`` into host bytes
    without dispatching any GPU kernel or retaining any view reference on ``arr``."""
    import numpy as np

    window = int(arr.shape[2])
    n = min(int(save_rows), window)
    if n <= 0:
        return None
    mv = memoryview(arr)
    try:
        if not mv.c_contiguous:
            return None
        raw_mv = mv.cast("B")
        try:
            bpe = int(arr.dtype.size)
            buf = np.frombuffer(raw_mv, dtype=np.uint8).reshape(
                *arr.shape[:-1], int(arr.shape[-1]) * bpe
            )
            start = (int(newest) + 1) % window
            head = min(n, window - start)
            tail = n - head
            if tail > 0:
                saved = np.concatenate(
                    (buf[:, :, start : start + head, :], buf[:, :, :tail, :]),
                    axis=2,
                )
            else:
                saved = buf[:, :, start : start + head, :].copy()
            del buf
            return saved
        finally:
            raw_mv.release()
    finally:
        mv.release()


def _restore_ring_slice(arr, saved, newest: int, devices: int) -> None:
    """Restore ``min(devices, saved.shape[2])`` displaced ring slots bit-exact into ``arr``."""
    import numpy as np

    window = int(arr.shape[2])
    n = min(int(devices), int(saved.shape[2]), window)
    if n <= 0:
        return
    bpe = int(arr.dtype.size)
    raw_dtype = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[bpe]
    chunk = np.ascontiguousarray(saved[:, :, :n, :]).view(raw_dtype)
    raw_mx = mx.array(chunk).view(arr.dtype)
    start = (int(newest) + 1) % window
    head = min(n, window - start)
    tail = n - head
    arr[:, :, start : start + head, :] = raw_mx[:, :, :head, :]
    if tail > 0:
        arr[:, :, :tail, :] = raw_mx[:, :, head:, :]


def _try_fast_step(replay: Any, geometry: tuple, inputs: list, rows: int, commit: bool, started: float):
    """Execute a live round program via C++ ``Engine.step_round`` in one nanobind crossing,
    decoding packet + commit counts straight from unified memory with zero NumPy overhead.

    Returns ``(outputs, pkt_tuple, commit_tuple)`` on hit, or ``None`` to fall through cleanly
    to the standard ``replay.begin`` path (warming, recording, verifying, shadow check, or refusal).
    """
    if not engine_site.fast_step_enabled():
        return None
    if engine_runtime.mode() in ("0", "shadow"):
        return None
    if getattr(replay, "_open", None) is not None or getattr(replay, "_declined", False):
        return None
    mixed_fn = getattr(replay, "_mixed_declines", None)
    if callable(mixed_fn) and mixed_fn():
        return None
    engine = getattr(replay, "_engine", None)
    if engine is None:
        return None
    native = getattr(engine, "_native", None)
    if native is None:
        return None
    # Engine.step_round is part of REQUIRED_ENGINE_METHODS (NATIVE_API >= 2).
    step_fn = native.step_round
    entries = getattr(replay, "_entries", None)
    if not isinstance(entries, dict):
        return None
    # Match ReplaySite's (geometry, _layout_key) key without re-evaluating available GPU state buffers.
    layout_fn = getattr(replay, "_layout_key", None)
    layout = layout_fn(engine, inputs) if callable(layout_fn) else (len(inputs), engine.layout_key(inputs))
    key = (geometry, layout)
    entry = entries.get(key)
    if entry is None or getattr(entry, "state", None) != "live" or entry.program is None:
        return None
    # Honor site shadow-check schedule if enabled.
    shadow_every = int(getattr(replay, "_shadow_every", 0) or 0)
    if shadow_every > 0 and (entry.native_runs + 1) % shadow_every == 0:
        return None
    _ensure_spin_lead(engine)
    dispatch_code, barriers_code = engine._form(entry.program)
    reason, outputs, pkt_tuple, commit_tuple = step_fn(
        entry.program.native,
        inputs,
        0,
        rows,
        2 if commit else -1,
        engine._program_split(entry.program),
        1,
        dispatch_code,
        barriers_code,
        engine.min_run,
        bool(getattr(engine, "encode_early", False)),
    )
    if reason:
        if reason.startswith("failed:"):
            from mtplx.engine.runtime import _failure

            replay._refuse(entry, f"replay_lost_{reason.split(':', 2)[1]}", reason)
            _dec, lost = _failure(reason, entry.program)
            if lost is not None:
                raise lost
        return None
    if hasattr(entries, "move_to_end"):
        entries.move_to_end(key)
    counters = replay.counters
    if "calls" in counters:
        counters["calls"] += 1
    counters["native"] += 1
    if hasattr(entry, "calls"):
        entry.calls += 1
    entry.native_runs += 1
    dispatched = counters.get("cut_dispatches")
    if isinstance(dispatched, dict):
        for cut, n_cut in entry.cut_dispatches.items():
            dispatched[cut] = dispatched.get(cut, 0) + n_cut
    try:
        last = engine.last_run()
    except Exception:
        last = None
    now = time.perf_counter()
    if last:
        for name in ("launches", "command_buffers", "encode_ns", "gpu_ns", "cpu_ns"):
            counters[name] += int(last.get(name, 0) or 0)
        counters["inputs_grown"] += int(last.get("grown", 0) or 0)
        counters["inputs_grown_bytes"] += int(last.get("grown_bytes", 0) or 0)
    counters["native_wall_s"] += now - started
    return list(outputs), pkt_tuple, commit_tuple


def _read_kept_emitted(arr, commit_tuple=None) -> tuple[int, int]:
    if commit_tuple is not None:
        return int(commit_tuple[0]), int(commit_tuple[1])
    if engine_runtime.available():
        # read_u32_pair is part of REQUIRED_NATIVE_SYMBOLS (NATIVE_API >= 2).
        k, e = engine_site._native_module().read_u32_pair(arr)
        return int(k), int(e)
    import numpy as np

    vals = np.asarray(arr).tolist()
    return int(vals[0]), int(vals[1])


def serve(rt, anchor, cache, proposals: int, *, position, seed, temperature, draft_temperature,
          stages=None, spec=None, state=None, stops=None, remaining=None, filters=None, draft_filters=None,
          rewind_possible: bool = True):
    """One DSpark round (proposals, verify, decision): a ``Round``, or None (counted) when
    the stock round must serve it, with nothing changed.

    ``anchor`` is the last emitted token, ``position`` the absolute position of the first
    proposal (``len(prompt) + len(tokens)``), ``seed`` the request's 64-bit round seed,
    ``temperature`` the target's and ``draft_temperature`` the drafter's (0: greedy).
    The caller reads ``Round.packet`` (``fast.round.read_packet``), walks it as for a stock
    round and commits with ``rt.commit(cache, Round.features, Round.pending, kept, W)``.

    With ``stops`` (the request's stop ids) and ``remaining`` (tokens it may still emit) the
    round also commits, inside the same program: the loop then skips ``rt.commit`` and calls
    ``Round.rewind(kept)`` only if its own walk keeps a count other than ``Round.kept``.
    """
    from .decoder import CommittedPending, FastPending, fast_mode, stage_spec
    from .step import stages_for

    k = int(proposals)
    commit = stops is not None
    if fast_mode() in ("off", "0", "stock", "reference"):
        return _decline("fast_off", k)
    if engine_runtime.mode() == "0":
        return _decline("disabled", k)
    if rt.drafter is None:
        return _decline("no_drafter", k)
    if not 1 <= k <= MAX_PROPOSALS:
        return _decline("proposals", k)
    stop_ids = []
    if commit:
        stop_ids = sorted({int(t) for t in stops})
        if len(stop_ids) > MAX_STOPS or remaining is None or int(remaining) < 1:
            # More stop ids than the program takes: the round is served without its commit
            # (the caller commits, as for a deciding round), counted.
            count("round.commit_declined.stops" if len(stop_ids) > MAX_STOPS else "round.commit_declined.remaining")
            commit = False
            stops = remaining = None
    use_zu = commit and zero_undo_commit_enabled()
    decoder = rt.fast
    if spec is None:
        spec = stage_spec() if mx.default_device() == mx.gpu and mx.metal.is_available() else ""
    unfit = engine_site._unfit(spec)
    if unfit:
        return _decline(unfit, k)
    if stages is None:
        stages = decoder._stages.get(spec) or stages_for(spec)
    reason = decoder.decline(k + 1, cache)
    if reason is not None:
        return _decline(f"step_{reason}", k)
    replay = site(rt)
    if replay.declined():
        return _decline("unavailable", k)
    _buffer_limits.decode_enter()
    if state is None:
        state = DecodeState(rt.model, cache[: rt.trunk_entries])
        state.prepare()
    model, drafter = rt.model, rt.drafter
    dcache = cache[rt.trunk_entries :]
    rows = k + 1
    if commit:
        # Ensure room for the round's rows in BOTH target and drafter global banks up front,
        # before building state/draft inputs or evaluating live replay status.
        for visit, local in enumerate(state.local):
            kv = state.cache[2 * visit]
            if not local and state.length + rows > kv.keys.shape[2]:
                state._grow(kv, state.length + rows)
        for i, block in enumerate(drafter.blocks):
            entry = dcache[i]
            if (not block.window) and entry.keys is not None and state.length + rows > entry.keys.shape[2]:
                _grow_bank(entry, state.length + rows)
    t_target, t_draft = float(temperature or 0.0), float(draft_temperature or 0.0)
    greedy, draft_greedy = t_target <= 0, t_draft <= 0
    geometry = ("round", k, "greedy" if greedy else "sampled", "greedy" if draft_greedy else "sampled",
                ("commit_zu" if use_zu else "commit") if commit else "decide",
                "dattn" if draft_kernel_on() else "sdpa", spec,
                tuple(model.capture_ids), engine_site.identity(rt))
    if filters is not None or draft_filters is not None:
        geometry += (("filtered", filters is not None, draft_filters is not None),)
    draft_unembed = getattr(drafter, "draft_unembed", None)
    if draft_unembed is not None:
        geometry += (("draft_head", int(draft_unembed.bits), int(draft_unembed.group_size)),)
    draft_quant = getattr(drafter, "draft_quant", None)
    if draft_quant is not None:
        geometry += (("draft_quant", int(draft_quant)),)
    if not draft_long_attend_enabled():
        geometry += (("draft_long_attend", False),)
    exp_tags = experiment_geometry_tags()
    if exp_tags:
        geometry += exp_tags
    reference = os.environ.get("MTPLX_INKLING_ROUND_REFERENCE", "").strip() == "1"
    # Reuse sole-owned scalar buffers on steady-state live replays without baking bank capacity
    # into program identity (ReplaySite._layout_key already resolves exact buffer layouts).
    scalar_cache = None
    if (
        not reference
        and engine_runtime.mode() != "shadow"
        and engine_site.fast_step_enabled()
        and _has_live_entry(replay, geometry)
    ):
        scalar_cache = getattr(replay, "_mtplx_round_scalars", None)
        if scalar_cache is None:
            scalar_cache = {}
            replay._mtplx_round_scalars = scalar_cache
    round_state, target_inputs = engine_site.state_inputs(state, scalar_cache=scalar_cache)
    if round_state is None:
        return _decline(target_inputs, k)
    view, draft_in = draft_inputs(drafter, dcache, state.length, scalar_cache=scalar_cache)
    if view is None:
        return _decline(draft_in, k)
    seed_lo, seed_hi = fast_round.seed_pair(seed) if seed is not None else fast_round.seed_pair(0)
    anchor_a = position_a = seed_a = None
    if scalar_cache is not None and seed is not None and engine_runtime.available():
        writer = engine_site._native_module().write_scalar_inplace
        cached_h = scalar_cache.get("head_scalars")
        if cached_h is not None:
            a0, p0, s0 = cached_h
            if writer(a0, (int(anchor),)) and writer(p0, (int(position),)) and writer(s0, (seed_lo, seed_hi)):
                anchor_a, position_a, seed_a = a0, p0, s0
    fresh_eval = []
    if anchor_a is None:
        anchor_a = mx.array([int(anchor)], mx.int32)
        position_a = mx.array(int(position), mx.uint32)
        seed_a = fast_round._seed_words(seed)
        fresh_eval += [anchor_a, position_a, seed_a]
        if scalar_cache is not None and seed is not None:
            scalar_cache["head_scalars"] = (anchor_a, position_a, seed_a)
    cap = model.config.get("final_logit_softcapping") or 0.0
    # The temperatures are data: one program per greedy/sampled pair serves every temperature.
    params_a = None if greedy else fast_round.law_params(k + 1, t_target)
    draft_params_a = None if draft_greedy else fast_round.law_params(1, t_draft, cap)
    if params_a is not None:
        fresh_eval.append(params_a)
    if draft_params_a is not None:
        fresh_eval.append(draft_params_a)
    head = [anchor_a, position_a, seed_a, *(a for a in (params_a, draft_params_a) if a is not None)]
    head.extend(a for a in (filters, draft_filters) if a is not None)
    stops_a = remaining_a = None
    if commit:
        padded_stops = stop_ids + [-2] * (MAX_STOPS - len(stop_ids))
        if scalar_cache is not None and engine_runtime.available():
            writer = engine_site._native_module().write_scalar_inplace
            cached_c = scalar_cache.get("commit_scalars")
            if cached_c is not None:
                st0, rm0, last_stops = cached_c
                ok_s = (last_stops == padded_stops) or writer(st0, padded_stops)
                if ok_s and writer(rm0, (int(remaining),)):
                    stops_a, remaining_a = st0, rm0
                    if last_stops != padded_stops:
                        scalar_cache["commit_scalars"] = (st0, rm0, padded_stops)
        if stops_a is None:
            stops_a = mx.array(padded_stops, mx.int32)
            remaining_a = mx.array([int(remaining)], mx.int32)
            fresh_eval += [stops_a, remaining_a]
            if scalar_cache is not None:
                scalar_cache["commit_scalars"] = (stops_a, remaining_a, padded_stops)
        head += [stops_a, remaining_a]
    if scalar_cache is not None and fresh_eval:
        mx.eval(*fresh_eval)
    first_draft = len(head)
    inputs = [*head, *draft_in, *target_inputs]
    first_target = first_draft + len(draft_in)
    n_draft = len(draft_in)
    del target_inputs, draft_in, head
    n_cap = len(model.capture_ids)
    visits = len(state.local)
    windows = None
    before = None
    delta_count = 0 if use_zu else 6 * visits
    if commit:
        # Nothing but the cache containers and ``inputs`` may hold an array the program writes:
        # the engine writes it in place, and MLX takes its buffer when recording.
        del view
        # The banks the round writes only its own rows of, checked in place (the rings are
        # read before they are written, so their checks run on private copies).
        out_state = 3 + 1 + n_cap + delta_count
        out_draft = out_state + 6 * visits
        windows = []
        for visit, local in enumerate(state.local):
            if not local:
                at = first_target + 3 + 6 * visit
                windows += [(at, 2, first_target, rows, out_state + 6 * visit),
                            (at + 1, 2, first_target, rows, out_state + 6 * visit + 1)]
        for i, block in enumerate(drafter.blocks):
            if not block.window:
                at = first_draft + 5 + 2 * i
                windows += [(at, 2, first_draft + 3, rows, out_draft + 2 * i),
                            (at + 1, 2, first_draft + 3, rows, out_draft + 2 * i + 1)]
        # What a rewind needs: the counters and tails the round starts from.
        before = {
            "length": state.length,
            "target_idx": [state.cache[2 * v]._idx if local else None for v, local in enumerate(state.local)],
            "tails": [list(state.cache[2 * v + 1].cache) for v in range(visits)],
            "draft_idx": [dcache[i]._idx if b.window else None for i, b in enumerate(drafter.blocks)],
            "draft_last": dcache[len(drafter.blocks)][0],
            "newest": int((state.cache[2 * state.local.index(True)]._idx - 1) % state.window)
            if True in state.local else 0,
            "draft_newest": None,
        }
        for i, b in enumerate(drafter.blocks):
            if b.window:
                before["draft_newest"] = int((dcache[i]._idx - 1) % b.window)
                break
        # When zero-undo runs with host-side rewind possible (cancellation, thinking guard,
        # repetition guard), save ONLY the small displaced sliding-ring slices on host memory
        # before the round overwrites them (zero GPU dispatches, zero retained buffer views;
        # global banks append past ``length`` and need no undo copy).
        target_ring_undo = None
        draft_ring_undo = None
        if use_zu and rewind_possible:
            if state.length + rows > state.window and True in state.local:
                target_ring_undo = {}
                for visit, local in enumerate(state.local):
                    if not local:
                        continue
                    kv = state.cache[2 * visit]
                    sk = _save_ring_slice(kv.keys, before["newest"], rows)
                    sv = _save_ring_slice(kv.values, before["newest"], rows)
                    if sk is None or sv is None:
                        target_ring_undo = None
                        break
                    target_ring_undo[visit] = (sk, sv)
            else:
                target_ring_undo = {}
            draft_ring_undo = {}
            for i, b in enumerate(drafter.blocks):
                if b.window and state.length + rows > b.window:
                    entry = dcache[i]
                    b_newest = int((before["draft_idx"][i] - 1) % b.window)
                    sk = _save_ring_slice(entry.keys, b_newest, rows)
                    sv = _save_ring_slice(entry.values, b_newest, rows)
                    if sk is None or sv is None:
                        draft_ring_undo = None
                        break
                    draft_ring_undo[i] = (b_newest, sk, sv)

    def run_mlx(arrays):
        view_ = _view_from(drafter, arrays[first_draft:first_draft + n_draft])
        return round_function(rt, anchor_a, position_a, seed_a, view_, round_state, k,
                              temperature=t_target, draft_temperature=t_draft, stages=stages,
                              params=params_a, draft_params=draft_params_a, stops=stops_a, remaining=remaining_a,
                              filters=filters, draft_filters=draft_filters, zero_undo=use_zu)

    def install(outputs):
        base = 3 + 1 + n_cap + delta_count
        cache_list = state.cache
        for visit in range(visits):
            kv, conv = cache_list[2 * visit], cache_list[2 * visit + 1]
            off = base + 6 * visit
            kv.keys, kv.values = outputs[off], outputs[off + 1]
            conv[0] = outputs[off + 2]
            conv[1] = outputs[off + 3]
            conv[2] = outputs[off + 4]
            conv[3] = outputs[off + 5]
        base += 6 * visits
        n_dblocks = len(drafter.blocks)
        for i in range(n_dblocks):
            dcache[i].keys, dcache[i].values = outputs[base + 2 * i], outputs[base + 2 * i + 1]
        dcache[n_dblocks][0] = outputs[base + 2 * n_dblocks]

    started = time.perf_counter()
    pkt_tuple = commit_tuple = None
    fast_hit = None
    if not reference and scalar_cache is not None:
        fast_hit = _try_fast_step(replay, geometry, inputs, rows, commit, started)
    if fast_hit is not None:
        outputs, pkt_tuple, commit_tuple = fast_hit
        if commit:
            install(outputs)
            inputs = None
        native, route = True, ("native", None)
        for name, n in _PATHS.get(geometry, {}).items():
            count(name, n)
    elif reference or not replay.plan(geometry, family=geometry):
        why = "reference" if reference else (replay.last_decline or "declined")
        if not reference and why not in (WARMING, KEY_NEW):
            # Refused, record-only or strided: the round function on MLX would run the step on
            # MLX too; the loop's pieces run the replayed step (counted).
            return _decline_program(replay, why, k)
        outputs = run_mlx(inputs)
        if commit:
            install(outputs)
            inputs = None
            mx.eval(outputs)
        native, route = False, ("mlx", why)
    else:
        extra = {"extra_refs": 1, "admit": room_for_check_copies, "windows": windows} if commit else {}
        ticket = replay.begin(geometry, inputs, planned=True, started=started, **extra)
        if ticket.kind == "fallback":
            # Resting after recordings that disagreed, or a call the executor would not take:
            # the pieces serve it with the replayed step, not the round function on MLX.
            return _decline_program(replay, ticket.reason or "fallback", k)
        if ticket.native:
            outputs = ticket.outputs
            if commit:
                install(outputs)
                inputs = None
            ticket.finish(outputs)
            native, route = True, ("native", None)
            for name, n in _PATHS.get(geometry, {}).items():
                count(name, n)
        else:
            with capture_counts() as box:
                outputs = run_mlx(inputs)
            if ticket.kind == "record":
                _PATHS[geometry] = stage_paths(box)
            if commit:
                # Every container holds the round's outputs before anything is evaluated, so
                # the graph is the last holder of each written input and MLX writes in place.
                install(outputs)
                inputs = None
                mx.eval(outputs)
            ticket.finish(outputs)
            why = ticket.reason or ticket.kind
            native = False
            route = ({"record": "recording", "verify": "verifying"}.get(ticket.kind, "mlx"), why)
    inputs = None
    packet, block = outputs[0], outputs[1]
    offset = 3 if commit else 2
    if use_zu:
        logits = outputs[offset]
        captures = list(outputs[offset + 1 : offset + 1 + n_cap])
        deltas = ()
        pending = CommittedPending(state, visits, rows)
    else:
        logits, captures, deltas = engine_site.unflatten(outputs[offset : offset + 1 + n_cap + 6 * visits], n_cap)
        pending = FastPending(state, deltas, rows)
    count(f"round.native.k{k}" if native else f"round.mlx.{route[1]}")
    _note(route[0], route[1], k)
    draft_share, verify_forward_share = stage_shares(rt, k, committed=commit)
    if not commit:
        return Round(block, logits[0], captures, pending, packet, native, route[0],
                     draft_share=draft_share, verify_forward_share=verify_forward_share,
                     decoded_packet=pkt_tuple)
    kept, emitted = _read_kept_emitted(outputs[2], commit_tuple)
    length = before["length"]
    for visit, local in enumerate(state.local):
        kv = state.cache[2 * visit]
        if local:
            kv._idx = (before["target_idx"][visit] + kept - 1) % state.window + 1 if kept else kv._idx
        kv.offset = length + kept
    for i, b in enumerate(drafter.blocks):
        entry = dcache[i]
        if b.window and kept:
            entry._idx = (before["draft_idx"][i] + kept - 1) % b.window + 1
        entry.offset = length + kept
    count("round.commit")
    if use_zu:
        count("round.commit.zero_undo")

        def rewind(kept_host):
            count("round.rewind")
            # Restore displaced sliding-ring slots BEFORE resetting cursors and recomputing.
            # When kept == 0 (e.g. nucleus refusal / non-finite), zero bytes of cache were written;
            # global banks append past ``length`` and need no undo restore.
            if kept > 0:
                if any(local and length + kept > state.window for local in state.local):
                    if target_ring_undo is None:
                        raise RuntimeError(
                            "Cannot rewind zero-undo round after sliding-ring overwrite without saved undo slices"
                        )
                    for visit, (old_k, old_v) in target_ring_undo.items():
                        kv = state.cache[2 * visit]
                        _restore_ring_slice(kv.keys, old_k, before["newest"], kept)
                        _restore_ring_slice(kv.values, old_v, before["newest"], kept)
                if any(b.window and length + kept > b.window for b in drafter.blocks):
                    if draft_ring_undo is None:
                        raise RuntimeError(
                            "Cannot rewind zero-undo round after draft sliding-ring overwrite without saved undo slices"
                        )
                    for i, (b_newest, old_k, old_v) in draft_ring_undo.items():
                        entry = dcache[i]
                        _restore_ring_slice(entry.keys, old_k, b_newest, kept)
                        _restore_ring_slice(entry.values, old_v, b_newest, kept)
            for visit, local in enumerate(state.local):
                kv = state.cache[2 * visit]
                if local:
                    kv._idx = before["target_idx"][visit]
                kv.offset = length
                conv = state.cache[2 * visit + 1]
                for slot in range(4):
                    conv[slot] = before["tails"][visit][slot]
            for i, b in enumerate(drafter.blocks):
                entry = dcache[i]
                if b.window:
                    entry._idx = before["draft_idx"][i]
                entry.offset = length
            dcache[len(drafter.blocks)][0] = before["draft_last"]
            mx.eval([c.state for c in cache])
            if kept_host > 0:
                fresh_state = DecodeState(rt.model, cache[: rt.trunk_entries])
                fresh_state.prepare()
                _logits, fresh_caps, fresh_deltas = rt.fast.step(block.reshape(-1).astype(mx.int32), fresh_state)
                mx.eval(fresh_caps, [d.arrays() for d in fresh_deltas])
                rt.commit(cache, fresh_caps, FastPending(fresh_state, fresh_deltas, rows), kept_host, rows)
    else:
        undo = outputs[3 + 1 + n_cap + 6 * visits + 6 * visits + 2 * len(drafter.blocks) + 1:]

        def rewind(kept_host):
            count("round.rewind")
            devices = kept
            windows_t = [v for v, local in enumerate(state.local) if local]
            for j, visit in enumerate(windows_t):
                kv = state.cache[2 * visit]
                old_k, old_v = undo[2 * j], undo[2 * j + 1]
                for i in range(devices):
                    slot = (before["newest"] + 1 + i) % state.window
                    kv.keys[:, :, slot : slot + 1, :] = old_k[:, :, i : i + 1, :]
                    kv.values[:, :, slot : slot + 1, :] = old_v[:, :, i : i + 1, :]
                kv._idx = before["target_idx"][visit]
            for visit in range(visits):
                state.cache[2 * visit].offset = length
                conv = state.cache[2 * visit + 1]
                for slot in range(4):
                    conv[slot] = before["tails"][visit][slot]
            draft_undo = undo[2 * len(windows_t):]
            j = 0
            for i, b in enumerate(drafter.blocks):
                entry = dcache[i]
                if b.window:
                    old_k, old_v = draft_undo[2 * j], draft_undo[2 * j + 1]
                    for r in range(devices):
                        slot = (before["draft_newest"] + 1 + r) % b.window
                        entry.keys[:, :, slot : slot + 1, :] = old_k[:, :, r : r + 1, :]
                        entry.values[:, :, slot : slot + 1, :] = old_v[:, :, r : r + 1, :]
                    entry._idx = before["draft_idx"][i]
                    j += 1
                entry.offset = length
            dcache[len(drafter.blocks)][0] = before["draft_last"]
            mx.eval([c.state for c in cache])
            rt.commit(cache, captures, FastPending(state, deltas, rows), kept_host, rows)

    return Round(block, logits[0], captures, pending, packet, native, route[0], committed=True, kept=kept,
                 emitted=emitted, rewind=rewind, draft_share=draft_share,
                 verify_forward_share=verify_forward_share, decoded_packet=pkt_tuple)


# ------------------------------------------------------------------------------- warm-up
def _synthetic_draft_cache(rt, length: int, seed: int):
    drafter = rt.drafter
    cfg = drafter.cfg
    cache = drafter.make_cache()
    heads, head_dim = cfg["num_key_value_heads"], cfg["head_dim"]
    dtype = rt.model.embed_tokens.weight.dtype
    key = mx.random.key(seed)
    arrays = []
    for i, block in enumerate(drafter.blocks):
        entry = cache[i]
        rows = block.window if block.window else round_up(max(length, 1), BANK_STEP)
        key, k1, k2 = mx.random.split(key, 3)
        entry.keys = (mx.random.normal((1, heads, rows, head_dim), key=k1) * 0.5).astype(dtype)
        entry.values = (mx.random.normal((1, heads, rows, head_dim), key=k2) * 0.5).astype(dtype)
        entry.offset = length
        if block.window:
            entry._idx = (length - 1) % block.window + 1 if length >= block.window else length
        else:
            entry.step = BANK_STEP
        arrays += [entry.keys, entry.values]
    key, k3 = mx.random.split(key)
    cache[-1][0] = (mx.random.normal((1, 1, cfg["hidden_size"]), key=k3)).astype(dtype)
    arrays.append(cache[-1][0])
    mx.eval(arrays)
    return cache


def _calibrate_stage_shares(rt, live, round_ms, cache, *, length: int, seed: int, temperature: float,
                            commit: bool) -> dict[int, dict[str, float]]:
    """Measure standalone native verify-step and decision time once at load to split fused rounds.

    Runs only when the runtime's fast step is installed and synthetic cache is populated;
    any failure returns {} so model loading is never blocked.
    """
    fast_decoder = getattr(rt, "fast", None)
    if not live or not round_ms or not cache or fast_decoder is None or not callable(getattr(fast_decoder, "step", None)):
        return {}
    widths = [k for k in live if round_ms.get(k) and round_ms[k] > 0]
    if not widths:
        return {}
    try:
        cal_state = DecodeState(rt.model, cache[: rt.trunk_entries])
        cal_state.prepare()
        vocab = rt.model.embed_tokens.weight.shape[0]
        ids_by_k = {
            k: mx.array([(seed + 104729 * i + k) % vocab for i in range(k + 1)], mx.int32)
            for k in widths
        }
        step_samples: dict[int, list[float]] = {k: [] for k in widths}
        decide_ms: dict[int, float] = {}
        for p in range(_CALIBRATION_PASSES):
            for k in widths:
                mx.synchronize()
                t0 = time.perf_counter()
                logits, captures, deltas = fast_decoder.step(ids_by_k[k], cal_state)
                mx.eval(logits, captures, [d.arrays() for d in deltas])
                mx.synchronize()
                elapsed_ms = (time.perf_counter() - t0) * 1e3
                if engine_site.last_route().get("route") == "native":
                    step_samples[k].append(elapsed_ms)
                if p == 0:
                    mx.synchronize()
                    td = time.perf_counter()
                    pkt = fast_round.decide(logits[0], ids_by_k[k][1:], position=length + 1,
                                            seed=seed + k, temperature=temperature)
                    fast_round.read_packet(pkt, k + 1)
                    mx.synchronize()
                    decide_ms[k] = (time.perf_counter() - td) * 1e3
                del logits, captures, deltas
        shares: dict[int, dict[str, float]] = {}
        for k in widths:
            if not step_samples[k]:
                continue
            vf_ms = min(step_samples[k])
            d_share, vf_share = _compute_stage_shares(
                round_ms[k], vf_ms, decide_ms=decide_ms.get(k), committed=commit,
            )
            shares[k] = {
                "draft": d_share,
                "verify_forward": vf_share,
                "decide": round(max(0.0, 1.0 - d_share - vf_share), 4),
                "verify_forward_ms": _seconds(vf_ms / 1e3) * 1e3,
            }
        return shares
    except Exception:  # noqa: BLE001 - calibration must never block model load
        return {}


def warm(rt, proposals=None, *, length: int = 1100, seed: int = 20261121, temperature: float = 1.0,
         draft_temperature: float | None = None, commit: bool = False) -> dict:
    """Record and check the round program for each proposal count before the first request
    (synthetic state, nothing of a request touched). ``commit`` warms the committing round
    (each warm round then commits its rows into the synthetic state, which only grows)."""
    report: dict[str, Any] = {"counts": {}, "mode": engine_runtime.mode()}
    if engine_runtime.mode() == "0" or not engine_runtime.available() or rt.drafter is None:
        report["skipped"] = engine_runtime.unavailable() or ("no_drafter" if rt.drafter is None else "disabled")
        return report
    proposals_explicit = proposals is not None
    proposals = tuple(range(1, MAX_PROPOSALS + 1)) if proposals is None else tuple(proposals)
    draft_temperature = temperature if draft_temperature is None else draft_temperature
    started = time.perf_counter()
    target = engine_site._synthetic_cache(rt, length, seed)
    draft = _synthetic_draft_cache(rt, length, seed + 7)
    cache = target + draft
    state = DecodeState(rt.model, cache[: rt.trunk_entries])
    state.prepare()
    replay = site(rt)
    vocab = rt.model.embed_tokens.weight.shape[0]
    extra = {"stops": [], "remaining": 1 << 30} if commit else {}
    round_ms: dict[int, float] = {}
    live: list[int] = []
    for k in proposals:
        entry_started = time.perf_counter()
        native = tries = 0
        while tries < _WARM_TRIES and native < 1:
            tries += 1
            # Every call differs in what is an input (anchor, position, seed), so the check call
            # after the recordings fails at load on any value a recording froze as a constant.
            served = serve(rt, (seed + tries * 7919 + k) % vocab, cache, k, position=length + 1 + 5 * tries,
                           seed=seed + k + 1009 * tries, temperature=temperature,
                           draft_temperature=draft_temperature, state=None if commit else state, **extra)
            if served is None:
                break
            mx.eval(served.packet, served.rows, served.features, [d.arrays() for d in served.pending.deltas])
            native += int(served.native)
            del served
        seconds = time.perf_counter() - entry_started
        if native:
            live.append(k)
        report["counts"][k] = {"calls": tries, "live": native > 0, "seconds": _seconds(seconds),
                               "round_ms": None}
    # The timings the depth table is fitted from: every live width timed in turn, one call per
    # width a pass, and the fastest native call of each width kept. Timed width by width (a median
    # of three), a busy GPU near the end of the warm-up raised only the widest rounds (83 and 86 ms
    # at 6 and 7 proposals on the native pack in the release candidate's gate), and the table fitted
    # through them served every round at one proposal; interleaved, a burst reaches every width
    # alike, and the minimum is the round's cost when the GPU is the model's.
    samples: dict[int, list[float]] = {k: [] for k in live}
    declined: set[int] = set()
    for t in range(_TIMING_PASSES):
        for k in live:
            if k in declined:
                continue
            mx.synchronize()
            t0 = time.perf_counter()
            served = serve(rt, (seed + 31 * t + k) % vocab, cache, k, position=length + 2 + 3 * t,
                           seed=seed + k + 17 * t, temperature=temperature, draft_temperature=draft_temperature,
                           state=None if commit else state, **extra)
            if served is None:
                # A call the program declined (busy, shared state, a layout it does not take):
                # no more timing for this width, and the load carries on (the loop's pieces serve
                # such rounds).
                report.setdefault("timing_declined", {})[k] = last_route().get("reason")
                declined.add(k)
                continue
            fast_round.read_packet(served.packet, k + 1)
            mx.eval(served.rows, served.features, [d.arrays() for d in served.pending.deltas])
            if served.native:
                samples[k].append((time.perf_counter() - t0) * 1e3)
            del served
    for k in live:
        if samples[k]:
            round_ms[k] = _seconds(min(samples[k]) / 1e3) * 1e3
            report["counts"][k]["round_ms"] = round_ms[k]
            report["counts"][k]["timed_ms"] = [_seconds(v / 1e3) * 1e3 for v in samples[k]]
    calibrated = _calibrate_stage_shares(
        rt, live, round_ms, cache, length=length, seed=seed, temperature=temperature, commit=commit,
    )
    for k in calibrated:
        if k in report["counts"]:
            report["counts"][k]["verify_forward_ms"] = calibrated[k]["verify_forward_ms"]

    # Also pre-warm the two other production geometries:
    #   1. Filtered sampled (top_p/top_k nucleus words: data-driven, one program serves every
    #      filtered sampled request regardless of temperature/top_p/top_k/min_p values),
    #   2. Greedy (temperature=0.0).
    # Without this, the very first greedy and very first filtered-sampled request each pay
    # ~15-21 cold MLX record/verify rounds (~650-1100 ms) before switching to 1-CB native replay.
    if proposals_explicit is False and live:
        from . import nucleus as fast_nucleus

        extra_widths = tuple(live)
        if (getattr(rt, "dflash2", None) is not None
                and getattr(rt, "dflash2_verifier", None) is not None
                and len(live) == MAX_PROPOSALS):
            # The block drafter owns normal traffic. All sampled depths above
            # still calibrate the fallback. Exercise the shortest and widest
            # filtered/greedy programs for the tail and the pool high-water mark.
            # Intermediate depths retain the normal record and first-use checks.
            extra_widths = (1, MAX_PROPOSALS)
            report["deferred_extra_widths"] = live[1:-1]
        extra_modes = [
            ("filtered", 1.0, 1.0, True),
            ("greedy", 0.0, 0.0, False),
        ]
        max_k = max(1, vocab - 1)
        extra_report: dict[str, dict[int, bool]] = {}
        for mode_name, t_tgt, t_dft, use_filters in extra_modes:
            mode_live: dict[int, bool] = {}
            for k in extra_widths:
                m_native = m_tries = 0
                while m_tries < _WARM_TRIES and m_native < 1:
                    m_tries += 1
                    if use_filters:
                        # Allocate TWO distinct filter arrays with separate backing buffers and
                        # varying valid parameters so ReplaySite never records an input_alias
                        # between target and draft filters (or folds filter constants).
                        tgt_top_p = 0.95 if (m_tries % 2 == 1) else 0.90
                        tgt_top_k = min(20 if (m_tries % 2 == 1) else 16, max_k)
                        dft_top_p = 0.92 if (m_tries % 2 == 1) else 0.88
                        dft_top_k = min(18 if (m_tries % 2 == 1) else 14, max_k)
                        flt = mx.array(
                            fast_nucleus.words(
                                top_p=tgt_top_p, top_k=tgt_top_k, temperature=t_tgt, min_p=0.0
                            ),
                            mx.uint32,
                        )
                        dflt = mx.array(
                            fast_nucleus.words(
                                top_p=dft_top_p, top_k=dft_top_k, temperature=t_dft, min_p=0.0
                            ),
                            mx.uint32,
                        )
                    else:
                        flt = dflt = None
                    served = serve(
                        rt,
                        (seed + m_tries * 7919 + k * 13 + (101 if mode_name == "greedy" else 211)) % vocab,
                        cache,
                        k,
                        position=length + 1 + 5 * m_tries,
                        seed=seed + k + 1009 * m_tries,
                        temperature=t_tgt,
                        draft_temperature=t_dft,
                        filters=flt,
                        draft_filters=dflt,
                        state=None if commit else state,
                        **extra,
                    )
                    if served is None:
                        break
                    mx.eval(served.packet, served.rows, served.features, [d.arrays() for d in served.pending.deltas])
                    m_native += int(served.native)
                    del served
                mode_live[k] = m_native > 0
            extra_report[mode_name] = mode_live
        report["extra_modes"] = extra_report

    del state, cache, target, draft
    report["round_ms"] = round_ms
    if calibrated:
        report["stage_shares"] = calibrated
    report["context_tokens"] = length
    report["seconds"] = _seconds(time.perf_counter() - started)
    report["site"] = replay.report()
    return report


def _seconds(value: float) -> float:
    return float(f"{value:.3f}")


def round_program_metal_sources_for_syntax_check() -> dict[str, tuple[str, str]]:
    """Return experimental W2-4 round_program Metal sources for offline compiler checks."""
    return {
        "draft_attend_long_bf16_mma": ("#include <metal_simdgroup_matrix>\n", _ATTEND_LONG_BF16_MMA),
        "cached_residual_mix_s4": ("", _cached_residual_mix_source(4)),
    }


__all__ = [
    "CACHED_RESIDUAL_MIX_ENV",
    "CACHED_RESIDUAL_MIX_MAX_OUTPUTS",
    "CACHED_RESIDUAL_MIX_MAX_REGS_PER_THREAD",
    "CACHED_RESIDUAL_MIX_MAX_SOURCES",
    "CACHED_RESIDUAL_MIX_MAX_TG_BYTES",
    "DRAFT_LONG_ATTEND_FROM",
    "DraftView",
    "MAX_PROPOSALS",
    "NAME",
    "Round",
    "cached_residual_mix",
    "cached_residual_mix_enabled",
    "cached_residual_mix_occupancy_ok",
    "cached_residual_mix_tg_bytes",
    "draft_attention_long",
    "draft_inputs",
    "draft_long_attend_enabled",
    "experiment_geometry_tags",
    "last_route",
    "propose",
    "round_function",
    "round_program_metal_sources_for_syntax_check",
    "serve",
    "site",
    "stage_shares",
    "warm",
    "zero_undo_commit_enabled",
]
