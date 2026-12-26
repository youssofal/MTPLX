"""Fixed-capacity circular ring and compiled/native-replayed block drafter runtime.

``StaticContextRing`` keeps per-layer context keys and values in fixed-shape
circular buffers ``[1, num_kv_heads, ring_cap, head_dim]`` with scalar
``start``/``end`` bounds, eliminating ``mx.concatenate`` reallocations and
graph shape churn across long sessions.

``FastBlockDrafterRuntime`` compiles ``observe()`` updates into in-place
circular writes and executes ``propose()`` through ``mx.compile`` + native
Metal ``ReplaySite("block_draft.propose")`` single command-buffer replay (with
automatic compiled MLX and eager fallbacks and full telemetry counters).
"""

from __future__ import annotations

import os
import time
import weakref
from collections.abc import Callable, Sequence
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from ..engine import runtime as _engine_runtime
from ..engine import sites as _engine_sites
from ..engine.site import ReplaySite, StateWindow, Ticket, load_early
from .kernels import (
    gated_conv_causal,
    greedy_chain_walk,
    kv_split_norm_rope,
    metal_propose_kernels_available,
    qkv_split_norm_rope,
    ring_gqa_attention,
    sampled_chain_walk,
)
from .model import BlockDrafter, BlockProposal, TargetHead
from .quantize import drafter_quantization_info
from .spec import DrafterSpecError, ProposalHead

PROPOSE_SITE = "block_draft.propose"
NATIVE_SWITCH = "MTPLX_BLOCK_DRAFTER_NATIVE"
COMPILED_SWITCH = "MTPLX_BLOCK_DRAFTER_COMPILED"
FUSED_KERNELS_SWITCH = "MTPLX_BLOCK_DRAFTER_FUSED_KERNELS"

_FALSY = frozenset({"0", "off", "false", "no"})
_DEFAULT_UNBOUNDED_MIN_CAP = 256
_UNBOUNDED_STEP_CAP = 65536
#: The most rows a round of copied words checks, and the pieces the draft head reads such a round in.
MAX_COPIED_ROWS = 128
_COPIED_PIECES = (64, 32, 16)

_LAYOUT_MISMATCH_REASONS = frozenset(
    {
        "input_count",
        "input_dtype",
        "input_shape",
        "input_strides",
        "input_alias",
        "input_not_evaluated",
    }
)


def _write_i32_slot(
    slots: dict[Any, mx.array],
    key: Any,
    shape: tuple[int, ...],
    values: Sequence[int],
) -> tuple[mx.array, bool]:
    """Update a sole-owned evaluated int32 slot in place when safe.

    Returns ``(array, is_dirty)`` where ``is_dirty`` is ``False`` when the
    existing evaluated Metal buffer was updated in place with zero allocation.
    """

    buf = slots.get(key)
    if buf is not None and tuple(buf.shape) == shape and buf.dtype == mx.int32:
        try:
            native_mod = _engine_runtime._NATIVE
            writer = getattr(native_mod, "write_scalar_inplace", None) if native_mod is not None else None
            if writer is not None and writer(buf, values):
                return buf, False
        except Exception:
            pass
    if len(shape) == 2:
        fresh = mx.array([list(values)], dtype=mx.int32)
    elif len(shape) == 1:
        fresh = mx.array(list(values), dtype=mx.int32)
    else:
        fresh = mx.array(int(values[0]), dtype=mx.int32)
    slots[key] = fresh
    return fresh, True


class FastLayoutCache:
    """Bounded per-geometry cache for live ``ReplaySite`` entries.

    Skips per-round ``layout_key()`` hashing across ~250 steady-state inputs
    when the caller certifies no external cache reallocation occurred since the
    previous live native replay. Every hit is still validated in C++ inside
    ``Engine::can_run_locked`` (status, dtype, shape, strides, offset, alias,
    buffer bounds, sole-holder); any mismatch invalidates immediately and
    recomputes the full ``layout_key``.
    """

    def __init__(self, *, max_entries: int = 16) -> None:
        self._max_entries = max(1, int(max_entries))
        self._entries: dict[
            Any,
            tuple[Any, Any, int, int, tuple[tuple[tuple[int, ...], Any], ...]],
        ] = {}
        self.hits: int = 0
        self.misses: int = 0
        self.invalidations: int = 0

    def invalidate(self, geometry: Any | None = None) -> None:
        if geometry is None:
            if self._entries:
                self.invalidations += len(self._entries)
                self._entries.clear()
        elif geometry in self._entries:
            del self._entries[geometry]
            self.invalidations += 1

    def lookup(
        self,
        geometry: Any,
        entries: dict[Any, Any],
        inputs: Sequence[mx.array],
        *,
        generation: int,
        prefix_check_count: int = 0,
    ) -> tuple[Any, Any] | None:
        slot = self._entries.get(geometry)
        if slot is None:
            self.misses += 1
            return None
        full_key, entry, n_inputs, cached_gen, prefix_sig = slot
        k = min(max(0, int(prefix_check_count)), n_inputs)
        if (
            cached_gen != int(generation)
            or len(inputs) != n_inputs
            or len(prefix_sig) != k
            or entries.get(full_key) is not entry
            or getattr(entry, "state", None) != "live"
            or getattr(entry, "program", None) is None
        ):
            del self._entries[geometry]
            self.invalidations += 1
            self.misses += 1
            return None
        for i in range(k):
            arr = inputs[i]
            exp_shape, exp_dtype = prefix_sig[i]
            if tuple(arr.shape) != exp_shape or arr.dtype != exp_dtype:
                del self._entries[geometry]
                self.invalidations += 1
                self.misses += 1
                return None
        self.hits += 1
        return full_key, entry

    def record(
        self,
        geometry: Any,
        full_key: Any,
        entry: Any,
        inputs: Sequence[mx.array],
        *,
        generation: int,
        prefix_check_count: int = 0,
    ) -> None:
        if len(self._entries) >= self._max_entries and geometry not in self._entries:
            self._entries.pop(next(iter(self._entries)))
        k = min(max(0, int(prefix_check_count)), len(inputs))
        prefix_sig = tuple((tuple(inputs[i].shape), inputs[i].dtype) for i in range(k))
        self._entries[geometry] = (
            full_key,
            entry,
            len(inputs),
            int(generation),
            prefix_sig,
        )


def begin_site_with_overlap(
    site: ReplaySite,
    geometry: Any,
    inputs: list[mx.array],
    *,
    extra_refs: int,
    quiet: bool,
    planned: bool,
    windows: list[StateWindow] | None,
    kin: Any,
    should_stop: Callable[[], bool] | None = None,
    on_submitted: Callable[[], None] | None = None,
    before_fallback: Callable[[], None] | None = None,
    fast_cache: FastLayoutCache | None = None,
    layout_trusted: bool = False,
    layout_gen: int = 0,
    prefix_check_count: int = 0,
    dirty_inputs: Sequence[mx.array] | None = None,
) -> Ticket:
    """Invoke ``site.begin``, overlapping ``on_submitted`` under GPU replay when live.

    Uses ``engine.run_patient(..., then_prepare=on_submitted)`` (which issues
    ``submit()`` -> host callback -> ``collect()`` in ``try/finally``) so post-round
    SSE emission, cache rebind, and host bookkeeping overlap with Metal command-buffer
    execution without touching ``inputs`` or leaving an uncollected flight on error.
    Also runs ``before_fallback`` prior to any non-live fallback or recording path
    so unjoined async SSD staging buffers are always joined before MLX reads them.
    """

    def _fallback_site_begin(
        *,
        started_at: float | None = None,
    ) -> Ticket:
        if before_fallback is not None:
            before_fallback()
        kw: dict[str, Any] = {
            "extra_refs": extra_refs,
            "quiet": quiet,
            "planned": planned,
            "windows": windows,
            "kin": kin,
            "should_stop": should_stop,
        }
        if started_at is not None:
            kw["started"] = started_at
            kw["entered"] = started_at
        return site.begin(geometry, inputs, **kw)

    want_fast_path = (
        on_submitted is not None
        or before_fallback is not None
        or (fast_cache is not None and layout_trusted)
    )
    if not want_fast_path:
        return site.begin(
            geometry,
            inputs,
            extra_refs=extra_refs,
            quiet=quiet,
            planned=planned,
            windows=windows,
            kin=kin,
            should_stop=should_stop,
        )

    mode = _engine_runtime.mode()
    if mode in ("0", "shadow") or getattr(site, "_open", None) is not None:
        return _fallback_site_begin()

    resolve_engine = getattr(site, "_resolve_engine", None)
    layout_key_fn = getattr(site, "_layout_key", None)
    mixed_declines_fn = getattr(site, "_mixed_declines", None)
    entries = getattr(site, "_entries", None)
    engine = resolve_engine() if callable(resolve_engine) else None
    run_patient = getattr(engine, "run_patient", None) if engine is not None else None
    if (
        engine is None
        or not callable(run_patient)
        or not callable(layout_key_fn)
        or not callable(mixed_declines_fn)
        or not isinstance(entries, dict)
    ):
        return _fallback_site_begin()

    can_trust_engine = isinstance(engine, _engine_runtime.Engine) or bool(
        getattr(engine, "_validates_layouts_in_submit", False)
    )
    started = time.perf_counter()
    before_inputs = started
    full_key: Any = None
    entry: Any = None
    used_fast = False

    try:
        if fast_cache is not None and layout_trusted and can_trust_engine:
            hit = fast_cache.lookup(
                geometry,
                entries,
                inputs,
                generation=layout_gen,
                prefix_check_count=prefix_check_count,
            )
            if hit is not None:
                if dirty_inputs:
                    mx.eval(*dirty_inputs)
                full_key, entry = hit
                used_fast = True
        if not used_fast:
            if dirty_inputs is not None and layout_trusted:
                if dirty_inputs:
                    mx.eval(*dirty_inputs)
            else:
                mx.eval(*inputs)
            full_key = (geometry, layout_key_fn(engine, inputs))
            entry = entries.get(full_key)
        inputs_s = time.perf_counter() - before_inputs
    except Exception:
        if fast_cache is not None:
            fast_cache.invalidate(geometry)
        return _fallback_site_begin()

    if (
        entry is None
        or getattr(entry, "state", None) != "live"
        or getattr(entry, "program", None) is None
        or mixed_declines_fn()
    ):
        if fast_cache is not None:
            fast_cache.invalidate(geometry)
        return _fallback_site_begin(started_at=started)

    def _run_entry(target_key: Any, target_entry: Any) -> tuple[Any, str | None, Ticket | None]:
        counters = site.counters
        counters["calls"] += 1
        move_to_end = getattr(entries, "move_to_end", None)
        if callable(move_to_end):
            move_to_end(target_key)
        target_entry.calls += 1
        if planned:
            geometries = getattr(site, "_geometries", None)
            known = geometries.get(geometry) if isinstance(geometries, dict) else None
            if known is not None:
                known.fenced_run = 0
        cb_exc_box: list[BaseException] = []
        if on_submitted is not None:

            def _guarded_on_submitted() -> None:
                try:
                    on_submitted()
                except BaseException as cb_exc:
                    cb_exc_box.append(cb_exc)

            prep_cb: Callable[[], None] | None = _guarded_on_submitted
        else:
            prep_cb = None
        try:
            outputs, illegal = run_patient(
                target_entry.program,
                inputs,
                extra_refs=extra_refs,
                slice_ms=2000,
                limit_ms=30_000,
                should_stop=should_stop,
                then_prepare=prep_cb,
            )
        except _engine_runtime.ReplayLost as exc:
            site._refuse(target_entry, f"replay_lost_{exc.code}", repr(exc))
            if exc.wrote_inputs:
                site._count("replay_lost")
                raise
            reason = f"refused:{target_entry.refused}"
            site._count(reason)
            if cb_exc_box:
                raise cb_exc_box[0] from exc
            return None, None, Ticket(site, target_entry, "fallback", reason)
        except Exception as exc:
            site._refuse(target_entry, "run_error", repr(exc))
            reason = f"refused:{target_entry.refused}"
            site._count(reason)
            if cb_exc_box:
                raise cb_exc_box[0] from exc
            return None, None, Ticket(site, target_entry, "fallback", reason)
        if cb_exc_box:
            raise cb_exc_box[0]
        return outputs, illegal, None

    outputs, illegal, err_ticket = _run_entry(full_key, entry)
    if err_ticket is not None:
        if fast_cache is not None:
            fast_cache.invalidate(geometry)
        if before_fallback is not None:
            before_fallback()
        return err_ticket

    if used_fast and illegal in _LAYOUT_MISMATCH_REASONS:
        # Layout, stride, alias, or evaluation status drifted out-of-band:
        # evict fast slot, evaluate all inputs, recompute exact layout_key, retry once.
        if fast_cache is not None:
            fast_cache.invalidate(geometry)
        re_t0 = time.perf_counter()
        try:
            mx.eval(*inputs)
            new_key = (geometry, layout_key_fn(engine, inputs))
        except Exception:
            return _fallback_site_begin()
        inputs_s += time.perf_counter() - re_t0
        new_entry = entries.get(new_key)
        if (
            new_entry is None
            or getattr(new_entry, "state", None) != "live"
            or getattr(new_entry, "program", None) is None
        ):
            return _fallback_site_begin(started_at=started)
        full_key = new_key
        entry = new_entry
        outputs, illegal, err_ticket = _run_entry(full_key, entry)
        if err_ticket is not None:
            if before_fallback is not None:
                before_fallback()
            return err_ticket

    if illegal:
        if fast_cache is not None and illegal in _LAYOUT_MISMATCH_REASONS:
            fast_cache.invalidate(geometry)
        site._count(illegal)
        if illegal == "input_buffer_small":
            detail = getattr(engine, "last_short_detail", None)
            site._say(
                "short",
                f"program {entry.digest}: a written input arrived in a "
                f"buffer shorter than the program needs "
                f"({detail() if detail is not None else 'no detail'}); MLX serves",
                limit=3,
            )
        if before_fallback is not None:
            before_fallback()
        return Ticket(site, entry, "fallback", illegal)

    if fast_cache is not None and can_trust_engine:
        fast_cache.record(
            geometry,
            full_key,
            entry,
            inputs,
            generation=layout_gen,
            prefix_check_count=prefix_check_count,
        )

    counters = site.counters
    ticket = Ticket(site, entry, "native", "")
    ticket.outputs = outputs if isinstance(outputs, list) else list(outputs)
    counters["native"] += 1
    counters["native_calls"] += 1
    entry.native_runs += 1
    dispatched = counters["cut_dispatches"]
    for cut, count in entry.cut_dispatches.items():
        dispatched[cut] = dispatched.get(cut, 0) + count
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
        wall = int(last.get("wall_ns", 0) or 0)
        gpu = int(last.get("gpu_ns", 0) or 0)
        encode = int(last.get("encode_ns", 0) or 0)
        inputs_ns = int(inputs_s * 1e9)
        ticket._sample = (
            wall,
            gpu,
            encode,
            max(0, wall - gpu - encode),
            0,
            inputs_ns,
            max(0, int((now - started) * 1e9) - wall - inputs_ns),
        )
    counters["native_wall_s"] += now - started
    ticket._started = started
    ticket._returned = now
    return ticket


def _env_enabled(name: str, *, default: bool = True) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw not in _FALSY


def _next_pow2(n: int) -> int:
    value = max(1, int(n))
    return 1 << (value - 1).bit_length()


def unbounded_ring_capacity(needed: int, *, min_cap: int = _DEFAULT_UNBOUNDED_MIN_CAP) -> int:
    """Rounded capacity for an unbounded full-attention drafter layer.

    Uses powers of two up to 64K tokens and 64K-token steps above 64K so
    full-context prompts (256K-1M) avoid doubling to 2M slots on small
    headroom margins while keeping steady-state reallocation frequency low.
    """
    value = max(int(needed), int(min_cap), 1)
    if value <= _UNBOUNDED_STEP_CAP:
        return _next_pow2(value)
    return ((value + _UNBOUNDED_STEP_CAP - 1) // _UNBOUNDED_STEP_CAP) * _UNBOUNDED_STEP_CAP


def _collect_arrays(obj: Any, seen: set[int], out: list[mx.array]) -> None:
    if obj is None:
        return
    if isinstance(obj, mx.array):
        ident = id(obj)
        if ident not in seen:
            seen.add(ident)
            out.append(obj)
        return
    if isinstance(obj, (tuple, list)):
        for item in obj:
            _collect_arrays(item, seen, out)
        return
    if isinstance(obj, dict):
        for value in obj.values():
            _collect_arrays(value, seen, out)
        return
    if hasattr(obj, "pinned_arrays") and callable(obj.pinned_arrays):
        for value in obj.pinned_arrays():
            _collect_arrays(value, seen, out)
        return
    if hasattr(obj, "parameters") and callable(obj.parameters):
        for _name, value in tree_flatten(obj.parameters()):
            _collect_arrays(value, seen, out)
        return
    for attr in ("weight", "scales", "biases", "bias", "table", "_embed", "_head"):
        val = getattr(obj, attr, None)
        if val is not None and val is not obj:
            _collect_arrays(val, seen, out)


def _fuse_linear_projections(mods: Sequence[Any]) -> Any | None:
    """Concatenate bias-free homogeneous ``Linear`` or ``QuantizedLinear`` modules along rows."""

    if not mods:
        return None
    first = mods[0]
    if all(isinstance(m, nn.QuantizedLinear) and "bias" not in m for m in mods):
        bits = int(first.bits)
        gs = int(first.group_size)
        mode = str(getattr(first, "mode", "affine"))
        has_biases = getattr(first, "biases", None) is not None
        if any(
            int(m.bits) != bits
            or int(m.group_size) != gs
            or str(getattr(m, "mode", "affine")) != mode
            or (getattr(m, "biases", None) is not None) != has_biases
            for m in mods[1:]
        ):
            return None
        w = mx.concatenate([m.weight for m in mods], axis=0)
        s = mx.concatenate([m.scales for m in mods], axis=0)
        b = mx.concatenate([m.biases for m in mods], axis=0) if has_biases else None
        in_dims = int(w.shape[1]) * 32 // bits
        out_dims = int(w.shape[0])
        fused = nn.QuantizedLinear(in_dims, out_dims, bias=False, group_size=gs, bits=bits, mode=mode)
        fused.weight = w
        fused.scales = s
        if b is not None:
            fused.biases = b
        fused.freeze()
        mx.eval(fused.weight, fused.scales, *( [fused.biases] if b is not None else [] ))
        return fused

    if all(type(m) is nn.Linear and "bias" not in m for m in mods):
        w = mx.concatenate([m.weight for m in mods], axis=0)
        fused = nn.Linear(int(w.shape[1]), int(w.shape[0]), bias=False)
        fused.weight = w
        fused.freeze()
        mx.eval(fused.weight)
        return fused

    return None


def _slice_linear_projection(fused: Any, start: int, end: int) -> Any | None:
    """Return a zero-copy row slice of a bias-free fused ``Linear`` or ``QuantizedLinear``."""

    s = int(start)
    e = int(end)
    if s < 0 or e <= s:
        return None
    if isinstance(fused, nn.QuantizedLinear) and "bias" not in fused:
        total_rows = int(fused.weight.shape[0])
        if e > total_rows:
            return None
        bits = int(fused.bits)
        gs = int(fused.group_size)
        mode = str(getattr(fused, "mode", "affine"))
        in_dims = int(fused.weight.shape[1]) * 32 // bits
        view = nn.QuantizedLinear(
            in_dims, e - s, bias=False, group_size=gs, bits=bits, mode=mode
        )
        view.weight = fused.weight[s:e]
        view.scales = fused.scales[s:e]
        has_biases = getattr(fused, "biases", None) is not None
        if has_biases:
            view.biases = fused.biases[s:e]
        view.freeze()
        mx.eval(view.weight, view.scales, *([view.biases] if has_biases else []))
        return view
    if type(fused) is nn.Linear and "bias" not in fused:
        if e > int(fused.weight.shape[0]):
            return None
        view = nn.Linear(int(fused.weight.shape[1]), e - s, bias=False)
        view.weight = fused.weight[s:e]
        view.freeze()
        mx.eval(view.weight)
        return view
    return None


def _quantized_linear_call(mod: Any, x: mx.array) -> mx.array:
    """Call bias-free ``nn.QuantizedLinear``, routing eligible layers to NAX matmul.

    Routes winning 4-bit drafter projections (wide gate/up, ``compact_head``, and
    measured winning narrow projections) through ``nax_q4_matmul``, and wide 8-bit
    ``compact_head`` projections (``N >= 16384``) through ``nax_q8_matmul``.
    Leaves ``Had32QuantizedLinear`` (not an ``nn.QuantizedLinear`` subclass),
    biased layers, and ``bits in (2, 3)`` or narrow ``bits == 8`` untouched on
    their original paths. Safe inside ``mx.compile`` for 2D ``[M, K]`` and 3D
    ``[1, R, K]`` inputs.
    """

    if isinstance(mod, nn.QuantizedLinear) and "bias" not in mod:
        bits = int(getattr(mod, "bits", 4) or 4)
        gs = int(getattr(mod, "group_size", 64) or 64)
        mode = str(getattr(mod, "mode", "affine") or "affine")
        biases = getattr(mod, "biases", None)
        if bits == 4 and biases is not None:
            from ..kernels.nax_verify_qmm import (
                ENV_NAX_MIN_N,
                ENV_NAX_MIN_ROWS,
                drafter_nax_q4_wins,
                nax_q4_matmul,
                nax_q4_supported,
            )

            rows = 1
            for dim in x.shape[:-1]:
                rows *= int(dim)
            k_dim = int(x.shape[-1])
            out_n = int(mod.weight.shape[0])
            env_pinned = (
                os.environ.get(ENV_NAX_MIN_N) is not None
                or os.environ.get(ENV_NAX_MIN_ROWS) is not None
            )
            eff_min_n = None
            eff_min_rows = None
            if not env_pinned:
                if drafter_nax_q4_wins(rows, k_dim, out_n, dtype=x.dtype):
                    eff_min_n = out_n
                else:
                    # Keep M <= 4 (incl. gu_mod 12288 / compact_head) on faster scalar qmm4.
                    eff_min_rows = max(5, rows + 1)
            if nax_q4_supported(
                x,
                mod.weight,
                mod.scales,
                biases,
                group_size=gs,
                bits=4,
                mode=mode,
                min_n=eff_min_n,
                min_rows=eff_min_rows,
            ):
                return nax_q4_matmul(
                    x, mod.weight, mod.scales, biases, group_size=gs
                )
        if bits == 8 and biases is not None:
            out_n = int(mod.weight.shape[0])
            if out_n >= 16384 and mod.scales.dtype == x.dtype and biases.dtype == x.dtype:
                from ..kernels import nax_q8_matmul as _nq8

                rows = 1
                for dim in x.shape[:-1]:
                    rows *= int(dim)
                k_dim = int(x.shape[-1])
                if _nq8.smode_enabled() and _nq8.wins_smode_fence(
                    rows, k_dim, out_n, bits=8, group_size=gs, mode=mode, dtype=x.dtype
                ):
                    return _nq8.nax_q8_matmul(
                        mx.contiguous(x),
                        mod.weight,
                        mod.scales,
                        biases,
                        group_size=gs,
                        nontemporal_w=(out_n >= 65536),
                    )
        return mx.quantized_matmul(
            x,
            mod.weight,
            mod.scales,
            biases,
            transpose=True,
            group_size=gs,
            bits=bits,
            mode=mode,
        )
    return mod(x)


class StaticContextRing:
    """Fixed-capacity circular ring buffer for one conversation's drafter context.

    Stores each committed position ``p`` at physical slot ``p % cap_i`` inside
    static ``[1, num_kv_heads, cap_i, head_dim]`` arrays per drafter layer.
    Bounded sliding-window layers allocate once at ``window + headroom`` and
    never grow across the session; unbounded full-attention layers grow in
    amortized buckets (powers of two up to 64K, 64K steps above 64K).
    """

    def __init__(
        self,
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        capacity: int,
        bounded: bool,
        dtype: mx.Dtype,
        window: int | None = None,
        layer_capacities: Sequence[int] | None = None,
        layer_windows: Sequence[int | None] | None = None,
    ) -> None:
        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.bounded = bool(bounded)
        self.window: int | None = (
            max(1, int(window))
            if window is not None
            else (max(1, int(capacity)) if self.bounded else None)
        )
        if layer_capacities is not None:
            if len(layer_capacities) != self.num_layers:
                raise ValueError(
                    f"layer_capacities length {len(layer_capacities)} != num_layers {self.num_layers}"
                )
            self.layer_capacities: tuple[int, ...] = tuple(
                max(1, int(c)) for c in layer_capacities
            )
        else:
            self.layer_capacities = (max(1, int(capacity)),) * self.num_layers
        if layer_windows is not None:
            if len(layer_windows) != self.num_layers:
                raise ValueError(
                    f"layer_windows length {len(layer_windows)} != num_layers {self.num_layers}"
                )
            self.layer_windows: tuple[int | None, ...] = tuple(
                None if w is None else max(1, int(w)) for w in layer_windows
            )
        else:
            self.layer_windows = (self.window,) * self.num_layers
        self.capacity = self._effective_capacity(self.layer_capacities) if self.layer_capacities else max(1, int(capacity))
        self.dtype = dtype
        self.start = 0
        self.end = 0
        self.initialized = False
        self._producer_identity: str | None = None
        self.allocations = 0
        self.keys: list[mx.array] = []
        self.values: list[mx.array] = []
        self._allocate(self.layer_capacities, self.dtype)

    def _effective_capacity(self, caps: Sequence[int]) -> int:
        if not caps:
            return 1
        if not self.bounded:
            unbounded_caps = [
                int(c) for c, win in zip(caps, self.layer_windows) if win is None
            ]
            if unbounded_caps:
                return min(unbounded_caps)
        return max(int(c) for c in caps)

    @property
    def unbounded_capacity(self) -> int:
        return self._effective_capacity(self.layer_capacities)

    def fits_fused_observe(self, prev_pos: int, n_rows: int) -> bool:
        """True when writing ``n_rows`` starting at ``prev_pos`` cannot wrap live full-layer history."""
        if self.bounded:
            return True
        return (int(prev_pos) + int(n_rows) - int(self.start)) <= self.unbounded_capacity

    def _allocate(self, capacities: int | Sequence[int], dtype: mx.Dtype) -> None:
        if isinstance(capacities, int):
            caps = (max(1, int(capacities)),) * self.num_layers
        else:
            caps = tuple(max(1, int(c)) for c in capacities)
        self.layer_capacities = caps
        self.capacity = self._effective_capacity(caps)
        self.dtype = dtype
        self.keys = [
            mx.zeros((1, self.num_kv_heads, cap, self.head_dim), dtype=dtype)
            for cap in caps
        ]
        self.values = [
            mx.zeros((1, self.num_kv_heads, cap, self.head_dim), dtype=dtype)
            for cap in caps
        ]
        mx.eval(*self.keys, *self.values)
        self.allocations += 1

    @property
    def has_mixed_capacities(self) -> bool:
        return len(set(self.layer_capacities)) > 1

    @property
    def nbytes(self) -> int:
        return sum(int(k.nbytes) + int(v.nbytes) for k, v in zip(self.keys, self.values))

    def ensure_dtype(self, dtype: mx.Dtype) -> None:
        """Align ring storage dtype before the first write (zero copy once settled)."""

        if self.dtype == dtype:
            return
        if not self.initialized:
            self._allocate(self.layer_capacities, dtype)
            return
        self.dtype = dtype
        self.keys = [k.astype(dtype) for k in self.keys]
        self.values = [v.astype(dtype) for v in self.values]
        mx.eval(*self.keys, *self.values)
        self.allocations += 1

    @property
    def held(self) -> int:
        return max(0, self.end - self.start)

    def reset(self) -> None:
        """Clear logical bounds while retaining the pre-allocated static buffers."""

        self.start = 0
        self.end = 0
        self.initialized = False
        self._producer_identity: str | None = None

    def clone(self) -> "StaticContextRing":
        """Return an isolated private-buffer clone safe for in-place Metal replay."""

        from ..engine.site import private_copy

        out = StaticContextRing.__new__(StaticContextRing)
        out.num_layers = self.num_layers
        out.num_kv_heads = self.num_kv_heads
        out.head_dim = self.head_dim
        out.capacity = self.capacity
        out.layer_capacities = tuple(self.layer_capacities)
        out.layer_windows = tuple(self.layer_windows)
        out.bounded = self.bounded
        out.window = self.window
        out.dtype = self.dtype
        out.start = self.start
        out.end = self.end
        out.initialized = self.initialized
        out.allocations = self.allocations
        out._producer_identity = getattr(self, "_producer_identity", None)
        out.keys = [private_copy(k) for k in self.keys]
        out.values = [private_copy(v) for v in self.values]
        if out.keys or out.values:
            mx.eval(*out.keys, *out.values)
        return out

    def grow_to(self, needed: int) -> None:
        """Grow unbounded full-attention layers to at least ``needed`` slots.

        Sliding layers stay fixed at their bounded window capacity.
        """

        if self.bounded:
            raise RuntimeError("bounded sliding-window ring must never grow")
        needed = int(needed)
        unbounded_indices = [
            i for i, win in enumerate(self.layer_windows) if win is None
        ]
        if not unbounded_indices:
            return
        min_unbounded_cap = min(self.layer_capacities[i] for i in unbounded_indices)
        if needed <= min_unbounded_cap:
            return
        new_caps = list(self.layer_capacities)
        new_keys = list(self.keys)
        new_values = list(self.values)
        grown_arrays: list[mx.array] = []
        for i in unbounded_indices:
            old_cap = self.layer_capacities[i]
            if needed <= old_cap:
                continue
            grow_target = max(needed, old_cap * 2 if old_cap < _UNBOUNDED_STEP_CAP else needed)
            new_cap = unbounded_ring_capacity(grow_target)
            shape = (1, self.num_kv_heads, new_cap, self.head_dim)
            nk = mx.zeros(shape, dtype=self.dtype)
            nv = mx.zeros(shape, dtype=self.dtype)
            if self.initialized and self.end > self.start:
                if self.start == 0 and self.end <= old_cap:
                    nk[:, :, : self.end, :] = self.keys[i][:, :, : self.end, :]
                    nv[:, :, : self.end, :] = self.values[i][:, :, : self.end, :]
                else:
                    positions = mx.arange(self.start, self.end, dtype=mx.int32)
                    old_slots = mx.remainder(positions, old_cap)
                    new_slots = mx.remainder(positions, new_cap)
                    nk[:, :, new_slots, :] = self.keys[i][:, :, old_slots, :]
                    nv[:, :, new_slots, :] = self.values[i][:, :, old_slots, :]
            new_caps[i] = new_cap
            new_keys[i] = nk
            new_values[i] = nv
            grown_arrays.append(nk)
            grown_arrays.append(nv)
        if grown_arrays:
            mx.eval(*grown_arrays)
            self.layer_capacities = tuple(new_caps)
            self.capacity = self._effective_capacity(self.layer_capacities)
            self.keys = new_keys
            self.values = new_values
            self.allocations += 1


class FastBlockDrafterRuntime:
    """Compiled + native-replayed serving runtime for a ``BlockDrafter``."""

    def __init__(
        self,
        drafter: BlockDrafter,
        target: TargetHead | Any,
        *,
        compact_head: Any | None = None,
        compact_ids: mx.array | None = None,
        native_enabled: bool | None = None,
        compiled_enabled: bool | None = None,
        site_name: str = PROPOSE_SITE,
    ) -> None:
        if (compact_head is None) != (compact_ids is None):
            raise ValueError("compact_head and compact_ids must either both be set or both be None")
        self.drafter = drafter
        self.spec = drafter.spec
        self.target = target
        self._compact_head = compact_head
        self._compact_ids = compact_ids
        self._native_enabled = (
            _env_enabled(NATIVE_SWITCH, default=True)
            if native_enabled is None
            else bool(native_enabled)
        )
        self._compiled_enabled = (
            _env_enabled(COMPILED_SWITCH, default=True)
            if compiled_enabled is None
            else bool(compiled_enabled)
        )
        self._fused_kernels_enabled = _env_enabled(FUSED_KERNELS_SWITCH, default=True)
        self._site_name = str(site_name)

        self._extra_pins: list[mx.array] = []
        self._extra_pin_ids: set[int] = set()
        self._shared_pins: dict[tuple[Any, ...], mx.array] = {}
        self._fused_qkv: list[Any | None] = []
        self._fused_kv: list[Any | None] = []
        self._fused_gu: list[Any | None] = []
        if self._fused_kernels_enabled:
            for layer in drafter.layers:
                attn = layer.self_attn
                fused_qkv = _fuse_linear_projections(
                    (attn.q_proj, attn.k_proj, attn.v_proj)
                )
                fused_kv = None
                if fused_qkv is not None:
                    q_rows = int(attn.q_proj.weight.shape[0])
                    k_rows = int(attn.k_proj.weight.shape[0])
                    v_rows = int(attn.v_proj.weight.shape[0])
                    total_rows = q_rows + k_rows + v_rows
                    if int(fused_qkv.weight.shape[0]) == total_rows:
                        fused_kv = _slice_linear_projection(fused_qkv, q_rows, total_rows)
                        q_view = _slice_linear_projection(fused_qkv, 0, q_rows)
                        k_view = _slice_linear_projection(fused_qkv, q_rows, q_rows + k_rows)
                        v_view = _slice_linear_projection(
                            fused_qkv, q_rows + k_rows, total_rows
                        )
                        if q_view is not None and k_view is not None and v_view is not None:
                            attn.q_proj = q_view
                            attn.k_proj = k_view
                            attn.v_proj = v_view
                if fused_kv is None:
                    fused_kv = _fuse_linear_projections((attn.k_proj, attn.v_proj))
                    if fused_kv is not None:
                        k_rows = int(attn.k_proj.weight.shape[0])
                        v_rows = int(attn.v_proj.weight.shape[0])
                        if int(fused_kv.weight.shape[0]) == k_rows + v_rows:
                            k_view = _slice_linear_projection(fused_kv, 0, k_rows)
                            v_view = _slice_linear_projection(
                                fused_kv, k_rows, k_rows + v_rows
                            )
                            if k_view is not None and v_view is not None:
                                attn.k_proj = k_view
                                attn.v_proj = v_view
                self._fused_qkv.append(fused_qkv)
                self._fused_kv.append(fused_kv)
                mlp = layer.mlp
                fused_gu = _fuse_linear_projections((mlp.gate_proj, mlp.up_proj))
                if fused_gu is not None:
                    g_rows = int(mlp.gate_proj.weight.shape[0])
                    u_rows = int(mlp.up_proj.weight.shape[0])
                    if int(fused_gu.weight.shape[0]) == g_rows + u_rows:
                        g_view = _slice_linear_projection(fused_gu, 0, g_rows)
                        u_view = _slice_linear_projection(
                            fused_gu, g_rows, g_rows + u_rows
                        )
                        if g_view is not None and u_view is not None:
                            mlp.gate_proj = g_view
                            mlp.up_proj = u_view
                self._fused_gu.append(fused_gu)
        else:
            self._fused_qkv = [None] * len(drafter.layers)
            self._fused_kv = [None] * len(drafter.layers)
            self._fused_gu = [None] * len(drafter.layers)

        self._observe_fns: dict[tuple[Any, ...], Any] = {}
        self._propose_fns: dict[tuple[Any, ...], Any] = {}
        self._propose_chain_fns: dict[tuple[Any, ...], Any] = {}
        self._obs_propose_fns: dict[tuple[Any, ...], Any] = {}
        self._obs_propose_chain_fns: dict[tuple[Any, ...], Any] = {}
        self._scalar_i32_slots: dict[str, mx.array] = {}
        self._fast_layout_cache = FastLayoutCache(max_entries=16)
        self._last_native_ring_id: int = 0
        self._layout_gen: int = 0
        self._site: ReplaySite | None = None
        if self._native_enabled:
            load_early()
            self._site = self._build_site()

        # Explicit telemetry counters
        self.propose_native: int = 0
        self.propose_compiled: int = 0
        self.propose_eager: int = 0
        self.propose_ms_total: float = 0.0
        self.observe_compiled: int = 0
        self.observe_eager: int = 0
        self.observe_ms_total: float = 0.0

    def _register_pins(self, arrays: Sequence[mx.array]) -> None:
        fresh: list[mx.array] = []
        for arr in arrays:
            if isinstance(arr, mx.array) and id(arr) not in self._extra_pin_ids:
                self._extra_pin_ids.add(id(arr))
                self._extra_pins.append(arr)
                fresh.append(arr)
        if fresh:
            mx.eval(*fresh)

    def _get_or_pin(
        self,
        key: tuple[Any, ...],
        factory: Callable[[], mx.array],
    ) -> mx.array:
        """Share geometry-dependent constant pins across compiled programs (bounded pins)."""
        cached = self._shared_pins.get(key)
        if cached is not None:
            return cached
        arr = factory()
        self._shared_pins[key] = arr
        self._register_pins([arr])
        return arr

    def _all_pins(self) -> list[mx.array]:
        arrays: list[mx.array] = []
        seen: set[int] = set()
        for mod in self._fused_qkv:
            if mod is not None:
                _collect_arrays(mod, seen, arrays)
        for mod in self._fused_gu:
            if mod is not None:
                _collect_arrays(mod, seen, arrays)
        _collect_arrays(self.drafter, seen, arrays)
        _collect_arrays(self.target, seen, arrays)
        if self._compact_head is not None:
            _collect_arrays(self._compact_head, seen, arrays)
        if self._compact_ids is not None:
            _collect_arrays(self._compact_ids, seen, arrays)
        for mod in self._fused_kv:
            if mod is not None:
                _collect_arrays(mod, seen, arrays)
        for arr in self._extra_pins:
            _collect_arrays(arr, seen, arrays)
        if arrays:
            mx.eval(*arrays)
        return arrays

    def _live_pins(self) -> list[mx.array]:
        arrays: list[mx.array] = []
        seen: set[int] = set()
        for arr in _engine_sites.persistent_operands():
            _collect_arrays(arr, seen, arrays)
        for arr in self._extra_pins:
            _collect_arrays(arr, seen, arrays)
        return arrays

    def _build_site(self) -> ReplaySite:
        ref = weakref.ref(self)

        def pins() -> list[mx.array]:
            owner = ref()
            return [] if owner is None else owner._all_pins()

        def live_pins() -> list[mx.array]:
            owner = ref()
            return [] if owner is None else owner._live_pins()

        def output_name(index: int) -> str:
            if index == 0:
                return "candidate_ids"
            if index == 1:
                return "transitions"
            return f"block_draft_propose_out[{index}]"

        site = ReplaySite(
            self._site_name,
            output_names=output_name,
            split=0,
            settle_copies=True,
            fence_strided=False,
        )
        site.pin_from(pins)
        site.pin_before_each_recording(live_pins)
        _engine_sites.SITES.add(site)
        return site

    def pinned_arrays(self) -> list[mx.array]:
        return self._all_pins()

    def live_pinned_arrays(self) -> list[mx.array]:
        return self._live_pins()

    @property
    def site(self) -> ReplaySite | None:
        return self._site

    @property
    def quantization_info(self) -> dict[str, Any] | None:
        return drafter_quantization_info(self.drafter)

    def reset_telemetry(self) -> None:
        self.propose_native = 0
        self.propose_compiled = 0
        self.propose_eager = 0
        self.propose_ms_total = 0.0
        self.observe_compiled = 0
        self.observe_eager = 0
        self.observe_ms_total = 0.0

    def telemetry(self) -> dict[str, Any]:
        total_proposes = self.propose_native + self.propose_compiled + self.propose_eager
        return {
            "propose_native": int(self.propose_native),
            "propose_compiled": int(self.propose_compiled),
            "propose_eager": int(self.propose_eager),
            "propose_total": int(total_proposes),
            "propose_ms_total": round(float(self.propose_ms_total), 3),
            "propose_ms_per_round": round(
                float(self.propose_ms_total) / max(1, total_proposes), 3
            ),
            "observe_compiled": int(self.observe_compiled),
            "observe_eager": int(self.observe_eager),
            "observe_ms_total": round(float(self.observe_ms_total), 3),
            "quantization": self.quantization_info,
            "site_report": self._site.report() if self._site is not None else None,
        }

    def _default_ring_dtype(self) -> mx.Dtype:
        return self.drafter.hidden_norm.weight.dtype

    def new_ring(
        self,
        *,
        initial_capacity: int | None = None,
        dtype: mx.Dtype | None = None,
        headroom: int = 0,
    ) -> StaticContextRing:
        """Allocate a ``StaticContextRing`` with per-layer bounded sliding storage."""

        window = self.spec.context_window
        bounded = window is not None
        eff_headroom = max(0, int(headroom))
        layer_windows = tuple(layer.window for layer in self.spec.layers)
        if bounded:
            win = int(window)
            layer_caps = tuple(
                int(layer.window) + eff_headroom
                for layer in self.spec.layers
                if layer.window is not None
            )
            cap = max(layer_caps) if layer_caps else (win + eff_headroom)
        else:
            win = None
            req = int(initial_capacity or _DEFAULT_UNBOUNDED_MIN_CAP)
            unbounded_cap = unbounded_ring_capacity(req)
            layer_caps = tuple(
                (int(layer.window) + eff_headroom)
                if layer.window is not None
                else unbounded_cap
                for layer in self.spec.layers
            )
            cap = unbounded_cap
        ring_dtype = self._default_ring_dtype() if dtype is None else dtype
        ring = StaticContextRing(
            num_layers=self.spec.num_layers,
            num_kv_heads=self.spec.num_kv_heads,
            head_dim=self.spec.head_dim,
            capacity=cap,
            bounded=bounded,
            dtype=ring_dtype,
            window=win,
            layer_capacities=layer_caps,
            layer_windows=layer_windows,
        )
        ring._producer_identity = getattr(self, "producer_identity", None)
        return ring

    def _normalize_ring_caps(self, ring_cap: int | Sequence[int]) -> tuple[int, ...]:
        if isinstance(ring_cap, int):
            return (max(1, int(ring_cap)),) * self.spec.num_layers
        caps = tuple(max(1, int(c)) for c in ring_cap)
        if len(caps) != self.spec.num_layers:
            raise ValueError(
                f"ring_cap length {len(caps)} != num_layers {self.spec.num_layers}"
            )
        return caps

    @staticmethod
    def _ring_cap_key(caps: tuple[int, ...]) -> int | tuple[int, ...]:
        return caps[0] if len(set(caps)) == 1 else caps

    def _infer_kv_dtype(self, taps_dtype: mx.Dtype) -> mx.Dtype:
        """Keep ring KV in the drafter's native stream dtype (never promote fp16+bf16 to fp32)."""

        norm_dtype = self.drafter.hidden_norm.weight.dtype
        if norm_dtype in (mx.bfloat16, mx.float16):
            return norm_dtype
        fc = self.drafter.fc
        fc_has_scales = hasattr(fc, "scales")
        fc_dtype = (
            fc.scales.dtype
            if (fc_has_scales and mx.issubdtype(fc.scales.dtype, mx.floating))
            else (taps_dtype if fc_has_scales else fc.weight.dtype)
        )
        norm_dtype = self.drafter.hidden_norm.weight.dtype
        k_proj = self.drafter.layers[0].self_attn.k_proj
        k_has_scales = hasattr(k_proj, "scales")
        k_dtype = (
            k_proj.scales.dtype
            if (k_has_scales and mx.issubdtype(k_proj.scales.dtype, mx.floating))
            else (taps_dtype if k_has_scales else k_proj.weight.dtype)
        )
        ctx_dtype = taps_dtype if fc_has_scales else mx.result_type(taps_dtype, fc_dtype)
        ctx_dtype = mx.result_type(ctx_dtype, norm_dtype)
        out_dtype = ctx_dtype if k_has_scales else mx.result_type(ctx_dtype, k_dtype)
        return out_dtype

    def _get_observe_fn(
        self,
        rows: int,
        ring_cap: int | Sequence[int],
        ring_dtype: mx.Dtype,
        taps_dtype: mx.Dtype,
    ):
        layer_caps = self._normalize_ring_caps(ring_cap)
        cap_key = self._ring_cap_key(layer_caps)
        key = (int(rows), cap_key, str(ring_dtype), str(taps_dtype))
        fn = self._observe_fns.get(key)
        if fn is not None:
            return fn

        drafter = self.drafter
        n_layers = self.spec.num_layers
        row_offsets = self._get_or_pin(
            ("arange_i32", int(rows)),
            lambda r=int(rows): mx.arange(r, dtype=mx.int32),
        )
        cap_arrs = {
            c: self._get_or_pin(("scalar_i32", c), lambda rc=c: mx.array(rc, dtype=mx.int32))
            for c in set(layer_caps)
        }
        use_fused_kv = (
            self._fused_kernels_enabled
            and metal_propose_kernels_available(int(self.spec.head_dim), ring_dtype)
        )
        fused_kv = tuple(self._fused_kv)

        def observe_step(taps_3d: mx.array, pos_arr: mx.array, *flat_kv: mx.array):
            if ring_dtype in (mx.bfloat16, mx.float16) and taps_3d.dtype != ring_dtype:
                taps_3d = taps_3d.astype(ring_dtype)
            fc_out = _quantized_linear_call(drafter.fc, taps_3d)
            context = drafter.hidden_norm(fc_out)
            slots_by_cap = {
                c: mx.remainder(pos_arr + row_offsets, c_arr).reshape(1, 1, int(rows), 1)
                for c, c_arr in cap_arrs.items()
            }
            updated: list[mx.array] = []
            for idx in range(n_layers):
                kv_mod = fused_kv[idx] if use_fused_kv else None
                if kv_mod is not None:
                    attn = drafter.layers[idx].self_attn
                    kv_out = _quantized_linear_call(kv_mod, context)
                    k_new, v_new = kv_split_norm_rope(
                        kv_out,
                        attn.k_norm.weight,
                        pos_arr,
                        num_kv_heads=attn.kv_heads,
                        head_dim=attn.head_dim,
                        rms_eps=float(attn.k_norm.eps),
                        rope_base=float(attn.rope_base),
                        use_rope=bool(getattr(attn, "use_rope", True)),
                    )
                else:
                    k_new, v_new = drafter.layers[idx].self_attn.key_value(context, pos_arr)
                k_buf = flat_kv[2 * idx]
                v_buf = flat_kv[2 * idx + 1]
                if k_new.dtype != ring_dtype:
                    k_new = k_new.astype(ring_dtype)
                if v_new.dtype != ring_dtype:
                    v_new = v_new.astype(ring_dtype)
                slots_4d = slots_by_cap[layer_caps[idx]]
                updated.append(mx.put_along_axis(k_buf, slots_4d, k_new, axis=2))
                updated.append(mx.put_along_axis(v_buf, slots_4d, v_new, axis=2))
            return tuple(updated)

        fn = mx.compile(observe_step)
        self._observe_fns[key] = fn
        return fn

    def observe(
        self,
        ring: StaticContextRing,
        taps: mx.array,
        position: int,
        *,
        sync: bool = False,
    ) -> None:
        """Project committed ``taps`` at ``position ..`` into ``ring``'s circular buffers."""

        started = time.perf_counter()
        if taps.ndim == 2:
            taps_3d = taps.reshape(1, int(taps.shape[0]), int(taps.shape[1]))
        elif taps.ndim == 3:
            taps_3d = taps
        else:
            raise ValueError(f"expected 2D or 3D taps, got shape {tuple(taps.shape)}")
        n_rows = int(taps_3d.shape[1])
        if n_rows == 0:
            return
        compiled = n_rows <= self.spec.block_size or (ring.initialized and n_rows in _COPIED_PIECES)
        if self._compiled_enabled and ring.initialized and not compiled and n_rows <= MAX_COPIED_ROWS:
            # A round of many copied words: in pieces whose steps are compiled once.
            at = 0
            for size in (*_COPIED_PIECES, self.spec.block_size):
                while n_rows - at >= size:
                    self.observe(ring, taps_3d[:, at : at + size], position + at, sync=sync)
                    at += size
            if at < n_rows:
                self.observe(ring, taps_3d[:, at:], position + at, sync=sync)
            return
        if id(ring) == self._last_native_ring_id:
            self._last_native_ring_id = 0
            self._layout_gen += 1
        pos = int(position)
        if ring.initialized and pos != ring.end:
            raise ValueError(
                f"context ring holds positions up to {ring.end}, got rows at {pos}"
            )
        limit = ring.window if (ring.bounded and ring.window is not None) else ring.capacity
        if ring.bounded and n_rows > limit:
            drop = n_rows - limit
            taps_3d = taps_3d[:, drop:, :]
            pos += drop
            n_rows = limit
        if not ring.bounded:
            start_pos = ring.start if ring.initialized else pos
            needed = (pos + n_rows) - start_pos
            unbounded_caps = [
                cap for cap, win in zip(ring.layer_capacities, ring.layer_windows) if win is None
            ]
            if unbounded_caps and needed > min(unbounded_caps):
                ring.grow_to(needed)

        kv_dtype = self._infer_kv_dtype(taps_3d.dtype)
        ring.ensure_dtype(kv_dtype)

        if self._compiled_enabled and compiled:
            fn = self._get_observe_fn(n_rows, ring.layer_capacities, ring.dtype, taps_3d.dtype)
            pos_arr = mx.array([pos], dtype=mx.int32)
            flat_kv = [arr for pair in zip(ring.keys, ring.values) for arr in pair]
            # Drop ring references before invocation so MLX donates static buffers in place.
            ring.keys = []
            ring.values = []
            updated = fn(taps_3d, pos_arr, *flat_kv)
            del flat_kv
            ring.keys = [updated[2 * i] for i in range(ring.num_layers)]
            ring.values = [updated[2 * i + 1] for i in range(ring.num_layers)]
            if sync:
                mx.eval(*ring.keys, *ring.values)
            else:
                mx.async_eval(*ring.keys, *ring.values)
            self.observe_compiled += 1
        else:
            if ring.dtype in (mx.bfloat16, mx.float16) and taps_3d.dtype != ring.dtype:
                taps_3d = taps_3d.astype(ring.dtype)
            context = self.drafter.hidden_norm(self.drafter.fc(taps_3d))
            for idx, layer in enumerate(self.drafter.layers):
                cap_i = int(ring.layer_capacities[idx])
                win_i = ring.layer_windows[idx]
                if win_i is not None and n_rows > cap_i:
                    drop_i = n_rows - cap_i
                    ctx_i = context[:, drop_i:, :]
                    pos_i = pos + drop_i
                    rows_i = cap_i
                else:
                    ctx_i = context
                    pos_i = pos
                    rows_i = n_rows
                k_new, v_new = layer.self_attn.key_value(ctx_i, pos_i)
                if k_new.dtype != ring.dtype:
                    k_new = k_new.astype(ring.dtype)
                if v_new.dtype != ring.dtype:
                    v_new = v_new.astype(ring.dtype)
                k_buf = ring.keys[idx]
                v_buf = ring.values[idx]
                start_slot = pos_i % cap_i
                end_slot = start_slot + rows_i
                if end_slot <= cap_i:
                    k_buf[:, :, start_slot:end_slot, :] = k_new
                    v_buf[:, :, start_slot:end_slot, :] = v_new
                else:
                    first = cap_i - start_slot
                    second = rows_i - first
                    k_buf[:, :, start_slot:cap_i, :] = k_new[:, :, :first, :]
                    v_buf[:, :, start_slot:cap_i, :] = v_new[:, :, :first, :]
                    k_buf[:, :, :second, :] = k_new[:, :, first:, :]
                    v_buf[:, :, :second, :] = v_new[:, :, first:, :]
                ring.keys[idx] = k_buf
                ring.values[idx] = v_buf
            mx.eval(*ring.keys, *ring.values)
            self.observe_eager += 1

        if not ring.initialized:
            ring.start = pos
            ring.initialized = True
        ring.end = pos + n_rows
        if ring.bounded and (ring.end - ring.start) > limit:
            ring.start = ring.end - limit
        self.observe_ms_total += 1000.0 * (time.perf_counter() - started)

    def observe_path(
        self,
        ring: StaticContextRing,
        taps: mx.array,
        path_row_indices: Sequence[int],
        position: int,
        *,
        sync: bool = False,
    ) -> None:
        """Add tree-verified committed rows ``path_row_indices`` to ``ring``."""

        if not path_row_indices:
            return
        idx = mx.array([int(r) for r in path_row_indices], dtype=mx.int32)
        selected = mx.take(taps, idx, axis=0)
        self.observe(ring, selected, position, sync=sync)

    def _effective_vocab_size(self) -> int:
        if self._compact_ids is not None:
            return int(self._compact_ids.shape[0])
        return int(self.spec.vocab_size)

    def _resolve_width(self, candidates: int | None) -> int:
        spec = self.spec
        width = candidates if spec.head is ProposalHead.INDEPENDENT else spec.candidates
        if not width:
            raise DrafterSpecError(
                "an independent head needs the request's top-k as its candidate count"
            )
        return min(int(width), self._effective_vocab_size())

    def _build_propose_callable(
        self,
        ring_cap: int | Sequence[int],
        width: int,
        ring_dtype: mx.Dtype,
        *,
        block_size_override: int | None = None,
        output_drafts: int | None = None,
    ):
        spec = self.spec
        drafter = self.drafter
        target = self.target
        compact_head = self._compact_head
        compact_ids = self._compact_ids
        layer_caps = self._normalize_ring_caps(ring_cap)
        if block_size_override is None or int(block_size_override) == int(spec.block_size):
            block_size = int(spec.block_size)
            drafts_per_block = int(spec.drafts_per_block)
        else:
            block_size = int(block_size_override)
            if block_size < 2 or block_size > int(spec.block_size):
                raise ValueError(
                    f"block_size_override={block_size} out of range [2, {spec.block_size}]"
                )
            if not all(layer.causal for layer in spec.layers):
                raise ValueError("block_size_override requires a causal block drafter")
            drafts_per_block = block_size - 1
        out_drafts = drafts_per_block if output_drafts is None else int(output_drafts)
        if out_drafts < 1 or out_drafts > drafts_per_block:
            raise ValueError(
                f"output_drafts={out_drafts} out of range [1, {drafts_per_block}]"
            )
        vocab_size = self._effective_vocab_size()

        mask_ids = self._get_or_pin(
            ("mask_ids", drafts_per_block, int(spec.mask_token_id)),
            lambda d=drafts_per_block, mid=int(spec.mask_token_id): mx.full(
                (1, d), mid, dtype=mx.int32
            ),
        )
        slot_aranges = {
            c: self._get_or_pin(("arange_i32", c), lambda rc=c: mx.arange(rc, dtype=mx.int32))
            for c in set(layer_caps)
        }
        block_arange = self._get_or_pin(
            ("arange_i32", block_size),
            lambda bs=block_size: mx.arange(bs, dtype=mx.int32),
        )
        ring_cap_arrs = {
            c: self._get_or_pin(("scalar_i32", c), lambda rc=c: mx.array(rc, dtype=mx.int32))
            for c in set(layer_caps)
        }
        sees_block_per_layer = tuple(
            self._get_or_pin(
                ("sees_block", block_size, bool(layer.causal)),
                (
                    (lambda ba=block_arange: ba[None, :] <= ba[:, None])
                    if layer.causal
                    else (lambda bs=block_size: mx.ones((bs, bs), dtype=mx.bool_))
                ),
            )
            for layer in spec.layers
        )
        window_arrs = tuple(
            self._get_or_pin(
                ("scalar_i32", int(layer.window)),
                lambda w=int(layer.window): mx.array(w, dtype=mx.int32),
            )
            if layer.window is not None
            else None
            for layer in spec.layers
        )
        full_vocab_arange = (
            self._get_or_pin(
                ("arange_u32", vocab_size),
                lambda vs=vocab_size: mx.arange(vs, dtype=mx.uint32),
            )
            if width >= vocab_size
            else None
        )

        _metal_topk_ready = False
        _metal_topk_mod = None
        if mx.metal.is_available() and mx.default_device() == mx.gpu:
            try:
                from ..kernels import metal_topk_logprobs as _mtk

                if _mtk.probe_supported():
                    _metal_topk_ready = True
                    _metal_topk_mod = _mtk
            except Exception:
                _metal_topk_ready = False

        use_metal_kernels = (
            self._fused_kernels_enabled
            and metal_propose_kernels_available(int(spec.head_dim), ring_dtype)
        )
        fused_qkv = tuple(self._fused_qkv)
        fused_gu = tuple(self._fused_gu)
        # Keep residual stream + post-sublayer gated_conv(side=1) in float32
        # whenever the drafter runs in float16 (e.g. M1/M2 non-BF16 hardware),
        # preventing >65,504 residual overflow while keeping all linear/Q4/attn
        # ops in native hardware float16.
        f32_res = ring_dtype == mx.float16
        post_norm_w_f32 = (
            tuple(
                self._get_or_pin(
                    ("post_norm_w_f32", index, id(layer.post_attention_layernorm.weight)),
                    lambda w=layer.post_attention_layernorm.weight: w.astype(mx.float32),
                )
                for index, layer in enumerate(drafter.layers)
            )
            if f32_res
            else ()
        )
        next_norm_w_f32 = (
            tuple(
                self._get_or_pin(
                    ("next_norm_w_f32", index, id(nn_mod.weight)),
                    lambda w=nn_mod.weight: w.astype(mx.float32),
                )
                for index, nn_mod in enumerate(
                    [*(layer.input_layernorm for layer in drafter.layers[1:]), drafter.norm]
                )
            )
            if f32_res
            else ()
        )

        def _run_layer_fast(
            index: int,
            layer: Any,
            x: mx.array,
            residual: mx.array,
            ctx_k: mx.array,
            ctx_v: mx.array,
            pos_arr: mx.array,
            ring_start_arr: mx.array,
            ring_end_arr: mx.array,
        ) -> mx.array:
            layer_spec = spec.layers[index]
            attn = layer.self_attn
            attn_conv = getattr(layer, "attention_conv", None)
            if attn_conv is not None:
                a_kerns = attn_conv.kernels(x)
                attn_in = gated_conv_causal(
                    x,
                    attn_conv.base,
                    a_kerns,
                    side=0,
                    kernel_size=attn_conv.kernel,
                    group_size=attn_conv.group,
                )
            else:
                a_kerns = None
                attn_in = x

            qkv_mod = fused_qkv[index]
            if qkv_mod is not None:
                qkv = _quantized_linear_call(qkv_mod, attn_in)
            else:
                qkv = mx.concatenate(
                    [
                        _quantized_linear_call(attn.q_proj, attn_in),
                        _quantized_linear_call(attn.k_proj, attn_in),
                        _quantized_linear_call(attn.v_proj, attn_in),
                    ],
                    axis=-1,
                )
            q_rows, bk_rows, bv_rows = qkv_split_norm_rope(
                qkv,
                attn.q_norm.weight,
                attn.k_norm.weight,
                pos_arr,
                num_heads=attn.heads,
                num_kv_heads=attn.kv_heads,
                head_dim=attn.head_dim,
                rms_eps=float(attn.q_norm.eps),
                rope_base=float(attn.rope_base),
                use_rope=bool(getattr(attn, "use_rope", True)),
            )
            # Only the last attention can drop queries. Every earlier output
            # still feeds bidirectional keys. Keep all block K/V and the anchor
            # for the causal convolutions on the way to the proposal head.
            if (
                index == spec.num_layers - 1
                and spec.head is ProposalHead.PAIRWISE
                and out_drafts < drafts_per_block
            ):
                q_rows = q_rows[:, : out_drafts + 1]
                residual = residual[:, : out_drafts + 1]
            attn_ctx = ring_gqa_attention(
                q_rows,
                ctx_k,
                ctx_v,
                bk_rows,
                bv_rows,
                ring_start_arr,
                ring_end_arr,
                pos_arr,
                window=layer_spec.window,
                causal=bool(layer_spec.causal),
            )
            attn_out = _quantized_linear_call(attn.o_proj, attn_ctx)
            if attn_conv is not None:
                assert a_kerns is not None
                h_mid = gated_conv_causal(
                    attn_out,
                    attn_conv.base,
                    a_kerns,
                    side=1,
                    kernel_size=attn_conv.kernel,
                    group_size=attn_conv.group,
                    residual=residual,
                    out_dtype=(mx.float32 if f32_res else None),
                )
            else:
                h_mid = residual + (attn_out.astype(mx.float32) if f32_res else attn_out)

            if f32_res:
                mlp_normed = mx.fast.rms_norm(
                    h_mid,
                    post_norm_w_f32[index],
                    layer.post_attention_layernorm.eps,
                ).astype(mx.float16)
            else:
                mlp_normed = layer.post_attention_layernorm(h_mid)
            mlp_conv = getattr(layer, "mlp_conv", None)
            if mlp_conv is not None:
                m_kerns = mlp_conv.kernels(mlp_normed)
                mlp_in = gated_conv_causal(
                    mlp_normed,
                    mlp_conv.base,
                    m_kerns,
                    side=0,
                    kernel_size=mlp_conv.kernel,
                    group_size=mlp_conv.group,
                )
            else:
                m_kerns = None
                mlp_in = mlp_normed

            gu_mod = fused_gu[index]
            if gu_mod is not None:
                gu = _quantized_linear_call(gu_mod, mlp_in)
                gate, up = mx.split(gu, 2, axis=-1)
                mlp_out = _quantized_linear_call(layer.mlp.down_proj, nn.silu(gate) * up)
            else:
                mlp_out = layer.mlp(mlp_in)

            if mlp_conv is not None:
                assert m_kerns is not None
                return gated_conv_causal(
                    mlp_out,
                    mlp_conv.base,
                    m_kerns,
                    side=1,
                    kernel_size=mlp_conv.kernel,
                    group_size=mlp_conv.group,
                    residual=h_mid,
                    out_dtype=(mx.float32 if f32_res else None),
                )
            return h_mid + (mlp_out.astype(mx.float32) if f32_res else mlp_out)

        def propose_step(
            anchor_id_arr: mx.array,
            pos_arr: mx.array,
            ring_start_arr: mx.array,
            ring_end_arr: mx.array,
            *flat_kv: mx.array,
        ):
            block = mx.concatenate([anchor_id_arr, mask_ids], axis=1)
            h = target.embed(block)
            if ring_dtype in (mx.bfloat16, mx.float16) and h.dtype != ring_dtype:
                h = h.astype(ring_dtype)
            x = drafter.layers[0].input_layernorm(h)
            residual = h.astype(mx.float32) if f32_res else h
            anchor_id = anchor_id_arr[0, 0]

            stash = None
            if use_metal_kernels:
                for index, layer in enumerate(drafter.layers):
                    ctx_k = flat_kv[2 * index]
                    ctx_v = flat_kv[2 * index + 1]
                    out = _run_layer_fast(
                        index,
                        layer,
                        x,
                        residual,
                        ctx_k,
                        ctx_v,
                        pos_arr,
                        ring_start_arr,
                        ring_end_arr,
                    )
                    next_norm = (
                        drafter.layers[index + 1].input_layernorm
                        if index + 1 < len(drafter.layers)
                        else drafter.norm
                    )
                    if spec.head is ProposalHead.CODE_BRIDGE:
                        x, residual, stash = drafter.bridge(out, index, anchor_id, next_norm)
                    elif f32_res:
                        x = mx.fast.rms_norm(
                            out, next_norm_w_f32[index], next_norm.eps
                        ).astype(mx.float16)
                        residual = out
                    else:
                        x, residual = next_norm(out), out
            else:
                start_s = ring_start_arr[0]
                end_s = ring_end_arr[0]
                pos_s = pos_arr[0]
                row_pos = pos_s + block_arange[:, None]  # [block_size, 1] int32
                ctx_meta_by_cap: dict[int, tuple[mx.array, mx.array]] = {}
                for c, c_arr in ring_cap_arrs.items():
                    eff_start = mx.maximum(start_s, end_s - c_arr)
                    start_mod = mx.remainder(eff_start, c_arr)
                    delta = mx.remainder(slot_aranges[c] - start_mod + c_arr, c_arr)
                    ctx_pos_c = eff_start + delta  # [c] int32
                    valid_ctx_c = ctx_pos_c[None, :] < end_s  # [1, c] bool
                    ctx_meta_by_cap[c] = (ctx_pos_c, valid_ctx_c)

                for index, layer in enumerate(drafter.layers):
                    cap_i = layer_caps[index]
                    ctx_pos, valid_ctx = ctx_meta_by_cap[cap_i]
                    w_arr = window_arrs[index]
                    if w_arr is not None:
                        sees_ctx = valid_ctx & ((row_pos - ctx_pos[None, :]) < w_arr)
                    else:
                        sees_ctx = mx.broadcast_to(valid_ctx, (block_size, cap_i))
                    mask = mx.concatenate([sees_ctx, sees_block_per_layer[index]], axis=1)
                    ctx_k = flat_kv[2 * index]
                    ctx_v = flat_kv[2 * index + 1]
                    out = layer(x, residual, (ctx_k, ctx_v), pos_arr, mask)
                    next_norm = (
                        drafter.layers[index + 1].input_layernorm
                        if index + 1 < len(drafter.layers)
                        else drafter.norm
                    )
                    if spec.head is ProposalHead.CODE_BRIDGE:
                        x, residual, stash = drafter.bridge(out, index, anchor_id, next_norm)
                    elif f32_res:
                        x = mx.fast.rms_norm(
                            out, next_norm_w_f32[index], next_norm.eps
                        ).astype(mx.float16)
                        residual = out
                    else:
                        x, residual = next_norm(out), out

            rows = x[0, 1 : 1 + out_drafts]

            def _select_topk(row_logits: mx.array, k: int) -> tuple[mx.array, mx.array]:
                if _metal_topk_ready and _metal_topk_mod is not None and _metal_topk_mod.supported(row_logits, k):
                    top_ids, _top_lp, top_vals = _metal_topk_mod.fused_topk_logprobs_with_logits(
                        row_logits, k, temperature=1.0
                    )
                    return top_ids, top_vals
                ids = mx.argpartition(
                    -row_logits.astype(mx.float32), kth=k - 1, axis=-1
                )[:, :k]
                vals = mx.take_along_axis(row_logits, ids, axis=-1).astype(mx.float32)
                return ids, vals

            if compact_head is not None and compact_ids is not None:
                c_dt = TargetHead._head_stream_dtype(compact_head, rows.dtype)
                rows_for_compact = rows if rows.dtype == c_dt else rows.astype(c_dt)
                logits = _quantized_linear_call(compact_head, rows_for_compact)
                if int(logits.shape[-1]) != int(compact_ids.shape[0]):
                    raise ValueError(
                        f"compact_head output width {int(logits.shape[-1])} does not match "
                        f"compact_ids length {int(compact_ids.shape[0])}"
                    )
                if full_vocab_arange is not None:
                    local_ids = mx.broadcast_to(
                        full_vocab_arange[None, :], (out_drafts, vocab_size)
                    )
                    unary = mx.take_along_axis(logits, local_ids, axis=-1).astype(mx.float32)
                else:
                    local_ids, unary = _select_topk(logits, width)
                candidate_ids = compact_ids[local_ids]
            elif full_vocab_arange is None and hasattr(target, "topk_candidates"):
                candidate_ids, unary = target.topk_candidates(rows, width)
            else:
                logits = target.logits(rows)
                if full_vocab_arange is not None:
                    candidate_ids = mx.broadcast_to(
                        full_vocab_arange[None, :], (out_drafts, vocab_size)
                    )
                    unary = mx.take_along_axis(logits, candidate_ids, axis=-1).astype(mx.float32)
                else:
                    candidate_ids, unary = _select_topk(logits, width)

            anchor_row = mx.broadcast_to(
                anchor_id_arr.astype(candidate_ids.dtype), (1, width)
            )
            senders = mx.concatenate([anchor_row, candidate_ids[:-1]], axis=0)
            if spec.head is ProposalHead.PAIRWISE:
                table = drafter.selector.transitions(rows, unary, senders, candidate_ids)
            elif spec.head is ProposalHead.CODE_BRIDGE:
                table = drafter.bridge.transitions(
                    stash, senders, target.rows(candidate_ids), drafter.norm
                )
            else:
                table = mx.broadcast_to(unary[:, None, :], (out_drafts, width, width))
            return candidate_ids.astype(mx.int32), table.astype(mx.float32)

        return propose_step

    def build_fused_observe_propose_greedy_callable(
        self,
        *,
        ring_cap: int | Sequence[int],
        width: int,
        ring_dtype: mx.Dtype,
        propose_block_size: int | None = None,
        observe_rows: int | None = None,
        output_drafts: int | None = None,
    ):
        """Pure-MLX fused ``observe(observe_rows) + propose + greedy chain walk``.

        Designed to be composed with target verify inside one single-CB
        ``ReplaySite("block_draft.round")`` program. Requires
        ``ring_cap >= window + observe_rows`` (with ``1 <= observe_rows <= block_size``)
        so writing ``observe_rows`` rows at ``prev_pos .. prev_pos + observe_rows - 1``
        never collides with the valid committed range ``[ring_start, ring_end)``.
        """

        spec = self.spec
        drafter = self.drafter
        n_layers = int(spec.num_layers)
        layer_caps = self._normalize_ring_caps(ring_cap)
        block_size = int(spec.block_size)
        n_obs = block_size if observe_rows is None else int(observe_rows)
        if n_obs < 1 or n_obs > block_size:
            raise ValueError(f"observe_rows={n_obs} out of range [1, {block_size}]")
        p_block_size = (
            block_size if propose_block_size is None else int(propose_block_size)
        )
        drafts_per_block = p_block_size - 1
        out_drafts = drafts_per_block if output_drafts is None else int(output_drafts)

        row_offsets = self._get_or_pin(
            ("arange_i32", n_obs),
            lambda r=n_obs: mx.arange(r, dtype=mx.int32),
        )
        cap_arrs = {
            c: self._get_or_pin(("scalar_i32", c), lambda rc=c: mx.array(rc, dtype=mx.int32))
            for c in set(layer_caps)
        }
        zero_i32 = self._get_or_pin(
            ("scalar_i32", 0),
            lambda: mx.array(0, dtype=mx.int32),
        )

        propose_step = self._build_propose_callable(
            layer_caps,
            width,
            ring_dtype,
            block_size_override=p_block_size,
            output_drafts=out_drafts,
        )
        use_fused_kv = (
            self._fused_kernels_enabled
            and metal_propose_kernels_available(int(spec.head_dim), ring_dtype)
        )
        use_metal_walk = (
            self._fused_kernels_enabled
            and mx.metal.is_available()
            and mx.default_device() == mx.gpu
        )
        fused_kv = tuple(self._fused_kv)

        def observe_propose_greedy(
            prev_taps_3d: mx.array,
            prev_pos_arr: mx.array,
            anchor_id_arr: mx.array,
            pos_arr: mx.array,
            ring_start_arr: mx.array,
            ring_end_arr: mx.array,
            *flat_ring_kv: mx.array,
        ) -> tuple[mx.array, ...]:
            if ring_dtype in (mx.bfloat16, mx.float16) and prev_taps_3d.dtype != ring_dtype:
                prev_taps_3d = prev_taps_3d.astype(ring_dtype)
            fc_out = _quantized_linear_call(drafter.fc, prev_taps_3d)
            context = drafter.hidden_norm(fc_out)
            slots_by_cap = {
                c: mx.remainder(prev_pos_arr + row_offsets, c_arr).reshape(1, 1, n_obs, 1)
                for c, c_arr in cap_arrs.items()
            }
            updated_kv: list[mx.array] = []
            for idx in range(n_layers):
                kv_mod = fused_kv[idx] if use_fused_kv else None
                if kv_mod is not None:
                    attn = drafter.layers[idx].self_attn
                    kv_out = _quantized_linear_call(kv_mod, context)
                    k_new, v_new = kv_split_norm_rope(
                        kv_out,
                        attn.k_norm.weight,
                        prev_pos_arr,
                        num_kv_heads=attn.kv_heads,
                        head_dim=attn.head_dim,
                        rms_eps=float(attn.k_norm.eps),
                        rope_base=float(attn.rope_base),
                        use_rope=bool(getattr(attn, "use_rope", True)),
                    )
                else:
                    k_new, v_new = drafter.layers[idx].self_attn.key_value(context, prev_pos_arr)
                k_buf = flat_ring_kv[2 * idx]
                v_buf = flat_ring_kv[2 * idx + 1]
                if k_new.dtype != ring_dtype:
                    k_new = k_new.astype(ring_dtype)
                if v_new.dtype != ring_dtype:
                    v_new = v_new.astype(ring_dtype)
                slots_4d = slots_by_cap[layer_caps[idx]]
                updated_kv.append(mx.put_along_axis(k_buf, slots_4d, k_new, axis=2))
                updated_kv.append(mx.put_along_axis(v_buf, slots_4d, v_new, axis=2))

            candidate_ids, table = propose_step(
                anchor_id_arr,
                pos_arr,
                ring_start_arr,
                ring_end_arr,
                *updated_kv,
            )

            if spec.head is ProposalHead.INDEPENDENT:
                picks = mx.argmax(table[:, 0, :], axis=-1).astype(mx.int32)
                drafts = mx.take_along_axis(candidate_ids, picks[:, None], axis=-1)[:, 0]
                block_ids = mx.concatenate([anchor_id_arr, drafts[None, :]], axis=1)
            elif use_metal_walk:
                block_ids = greedy_chain_walk(anchor_id_arr, candidate_ids, table)
            else:
                draft_toks: list[mx.array] = []
                sender = zero_i32
                for row in range(out_drafts):
                    table_row = table[row]
                    cand_row = candidate_ids[row]
                    row_logits = table_row[0] if row == 0 else table_row[sender]
                    pick = mx.argmax(row_logits, axis=-1).astype(mx.int32)
                    draft_toks.append(cand_row[pick])
                    sender = pick
                drafts = mx.stack(draft_toks, axis=0)
                block_ids = mx.concatenate([anchor_id_arr, drafts[None, :]], axis=1)
            return (block_ids.astype(mx.int32), *updated_kv)

        return observe_propose_greedy

    def build_fused_observe_propose_sampled_callable(
        self,
        *,
        ring_cap: int | Sequence[int],
        width: int,
        ring_dtype: mx.Dtype,
        propose_block_size: int | None = None,
        observe_rows: int | None = None,
        output_drafts: int | None = None,
    ):
        """Pure-MLX fused ``observe(observe_rows) + propose + sampled chain walk``.

        Returns ``(block_ids [1, p_block_size] int32, candidate_ids [D, W] int32,
        q_probs [D, W] float32, sure [D, 2] float32, *updated_kv)`` for composition with target verify
        inside ONE single-CB ``ReplaySite("block_draft.round")`` program for
        sampled (temperature > 0) requests (Class B distribution-exact).
        """

        spec = self.spec
        drafter = self.drafter
        n_layers = int(spec.num_layers)
        layer_caps = self._normalize_ring_caps(ring_cap)
        block_size = int(spec.block_size)
        n_obs = block_size if observe_rows is None else int(observe_rows)
        if n_obs < 1 or n_obs > block_size:
            raise ValueError(f"observe_rows={n_obs} out of range [1, {block_size}]")
        p_block_size = (
            block_size if propose_block_size is None else int(propose_block_size)
        )

        row_offsets = self._get_or_pin(
            ("arange_i32", n_obs),
            lambda r=n_obs: mx.arange(r, dtype=mx.int32),
        )
        cap_arrs = {
            c: self._get_or_pin(("scalar_i32", c), lambda rc=c: mx.array(rc, dtype=mx.int32))
            for c in set(layer_caps)
        }

        propose_step = self._build_propose_callable(
            layer_caps,
            width,
            ring_dtype,
            block_size_override=p_block_size,
            output_drafts=output_drafts,
        )
        use_fused_kv = (
            self._fused_kernels_enabled
            and metal_propose_kernels_available(int(spec.head_dim), ring_dtype)
        )
        fused_kv = tuple(self._fused_kv)
        is_independent = spec.head is ProposalHead.INDEPENDENT

        def observe_propose_sampled(
            prev_taps_3d: mx.array,
            prev_pos_arr: mx.array,
            anchor_id_arr: mx.array,
            pos_arr: mx.array,
            ring_start_arr: mx.array,
            ring_end_arr: mx.array,
            uniforms_arr: mx.array,
            sampler_params_arr: mx.array,
            *flat_ring_kv: mx.array,
        ) -> tuple[mx.array, ...]:
            if ring_dtype in (mx.bfloat16, mx.float16) and prev_taps_3d.dtype != ring_dtype:
                prev_taps_3d = prev_taps_3d.astype(ring_dtype)
            fc_out = _quantized_linear_call(drafter.fc, prev_taps_3d)
            context = drafter.hidden_norm(fc_out)
            slots_by_cap = {
                c: mx.remainder(prev_pos_arr + row_offsets, c_arr).reshape(1, 1, n_obs, 1)
                for c, c_arr in cap_arrs.items()
            }
            updated_kv: list[mx.array] = []
            for idx in range(n_layers):
                kv_mod = fused_kv[idx] if use_fused_kv else None
                if kv_mod is not None:
                    attn = drafter.layers[idx].self_attn
                    kv_out = _quantized_linear_call(kv_mod, context)
                    k_new, v_new = kv_split_norm_rope(
                        kv_out,
                        attn.k_norm.weight,
                        prev_pos_arr,
                        num_kv_heads=attn.kv_heads,
                        head_dim=attn.head_dim,
                        rms_eps=float(attn.k_norm.eps),
                        rope_base=float(attn.rope_base),
                        use_rope=bool(getattr(attn, "use_rope", True)),
                    )
                else:
                    k_new, v_new = drafter.layers[idx].self_attn.key_value(context, prev_pos_arr)
                k_buf = flat_ring_kv[2 * idx]
                v_buf = flat_ring_kv[2 * idx + 1]
                if k_new.dtype != ring_dtype:
                    k_new = k_new.astype(ring_dtype)
                if v_new.dtype != ring_dtype:
                    v_new = v_new.astype(ring_dtype)
                slots_4d = slots_by_cap[layer_caps[idx]]
                updated_kv.append(mx.put_along_axis(k_buf, slots_4d, k_new, axis=2))
                updated_kv.append(mx.put_along_axis(v_buf, slots_4d, v_new, axis=2))

            candidate_ids, table = propose_step(
                anchor_id_arr,
                pos_arr,
                ring_start_arr,
                ring_end_arr,
                *updated_kv,
            )
            block_ids, q_probs, sure = sampled_chain_walk(
                anchor_id_arr,
                candidate_ids,
                table,
                uniforms_arr,
                sampler_params_arr,
                independent=is_independent,
            )
            return (
                block_ids.astype(mx.int32),
                candidate_ids.astype(mx.int32),
                q_probs.astype(mx.float32),
                sure,
                *updated_kv,
            )

        return observe_propose_sampled

    def _build_observe_propose_callable(
        self,
        *,
        observe_rows: int,
        ring_cap: int | Sequence[int],
        width: int,
        ring_dtype: mx.Dtype,
        propose_block_size: int,
        output_drafts: int | None = None,
    ):
        """Pure-MLX fused ``observe(observe_rows) + propose`` returning ``(cand_ids, table, *ring_kv)``."""

        spec = self.spec
        drafter = self.drafter
        n_layers = int(spec.num_layers)
        layer_caps = self._normalize_ring_caps(ring_cap)
        n_obs = int(observe_rows)
        row_offsets = self._get_or_pin(
            ("arange_i32", n_obs),
            lambda n=n_obs: mx.arange(n, dtype=mx.int32),
        )
        cap_arrs = {
            c: self._get_or_pin(("scalar_i32", c), lambda rc=c: mx.array(rc, dtype=mx.int32))
            for c in set(layer_caps)
        }

        propose_step = self._build_propose_callable(
            layer_caps,
            width,
            ring_dtype,
            block_size_override=int(propose_block_size),
            output_drafts=output_drafts,
        )
        use_fused_kv = (
            self._fused_kernels_enabled
            and metal_propose_kernels_available(int(spec.head_dim), ring_dtype)
        )
        fused_kv = tuple(self._fused_kv)

        def observe_propose_step(
            prev_taps: mx.array,
            prev_pos_arr: mx.array,
            anchor_id_arr: mx.array,
            pos_arr: mx.array,
            ring_start_arr: mx.array,
            ring_end_arr: mx.array,
            *flat_ring_kv: mx.array,
        ) -> tuple[mx.array, ...]:
            prev_taps_3d = prev_taps[None] if prev_taps.ndim == 2 else prev_taps
            if ring_dtype in (mx.bfloat16, mx.float16) and prev_taps_3d.dtype != ring_dtype:
                prev_taps_3d = prev_taps_3d.astype(ring_dtype)
            fc_out = _quantized_linear_call(drafter.fc, prev_taps_3d)
            context = drafter.hidden_norm(fc_out)
            slots_by_cap = {
                c: mx.remainder(prev_pos_arr + row_offsets, c_arr).reshape(1, 1, n_obs, 1)
                for c, c_arr in cap_arrs.items()
            }
            updated_kv: list[mx.array] = []
            for idx in range(n_layers):
                kv_mod = fused_kv[idx] if use_fused_kv else None
                if kv_mod is not None:
                    attn = drafter.layers[idx].self_attn
                    kv_out = _quantized_linear_call(kv_mod, context)
                    k_new, v_new = kv_split_norm_rope(
                        kv_out,
                        attn.k_norm.weight,
                        prev_pos_arr,
                        num_kv_heads=attn.kv_heads,
                        head_dim=attn.head_dim,
                        rms_eps=float(attn.k_norm.eps),
                        rope_base=float(attn.rope_base),
                        use_rope=bool(getattr(attn, "use_rope", True)),
                    )
                else:
                    k_new, v_new = drafter.layers[idx].self_attn.key_value(
                        context, prev_pos_arr
                    )
                k_buf = flat_ring_kv[2 * idx]
                v_buf = flat_ring_kv[2 * idx + 1]
                if k_new.dtype != ring_dtype:
                    k_new = k_new.astype(ring_dtype)
                if v_new.dtype != ring_dtype:
                    v_new = v_new.astype(ring_dtype)
                slots_4d = slots_by_cap[layer_caps[idx]]
                updated_kv.append(mx.put_along_axis(k_buf, slots_4d, k_new, axis=2))
                updated_kv.append(mx.put_along_axis(v_buf, slots_4d, v_new, axis=2))

            candidate_ids, table = propose_step(
                anchor_id_arr,
                pos_arr,
                ring_start_arr,
                ring_end_arr,
                *updated_kv,
            )
            return (candidate_ids, table, *updated_kv)

        return observe_propose_step

    def _get_obs_propose_fn(
        self,
        *,
        observe_rows: int,
        ring_cap: int | Sequence[int],
        width: int,
        ring_dtype: mx.Dtype,
        compiled: bool,
        block_size_override: int | None = None,
        output_drafts: int | None = None,
    ):
        p_block = int(self.spec.block_size if block_size_override is None else block_size_override)
        out_d = p_block - 1 if output_drafts is None else int(output_drafts)
        layer_caps = self._normalize_ring_caps(ring_cap)
        cap_key = self._ring_cap_key(layer_caps)
        key = (
            int(observe_rows),
            cap_key,
            int(width),
            str(ring_dtype),
            bool(compiled),
            p_block,
            out_d,
        )
        fn = self._obs_propose_fns.get(key)
        if fn is None:
            raw = self._build_observe_propose_callable(
                observe_rows=int(observe_rows),
                ring_cap=layer_caps,
                width=int(width),
                ring_dtype=ring_dtype,
                propose_block_size=p_block,
                output_drafts=out_d,
            )
            fn = mx.compile(raw) if compiled else raw
            self._obs_propose_fns[key] = fn
        return fn

    def _get_obs_propose_chain_fn(
        self,
        *,
        greedy: bool,
        observe_rows: int,
        ring_cap: int | Sequence[int],
        width: int,
        ring_dtype: mx.Dtype,
        block_size_override: int | None = None,
        output_drafts: int | None = None,
    ):
        p_block = int(self.spec.block_size if block_size_override is None else block_size_override)
        out_d = p_block - 1 if output_drafts is None else int(output_drafts)
        layer_caps = self._normalize_ring_caps(ring_cap)
        cap_key = self._ring_cap_key(layer_caps)
        mode_tag = "g" if greedy else "s"
        key = (mode_tag, int(observe_rows), cap_key, int(width), str(ring_dtype), p_block, out_d)
        fn = self._obs_propose_chain_fns.get(key)
        if fn is None:
            if greedy:
                inner = self.build_fused_observe_propose_greedy_callable(
                    ring_cap=layer_caps,
                    width=int(width),
                    ring_dtype=ring_dtype,
                    propose_block_size=p_block,
                    observe_rows=int(observe_rows),
                    output_drafts=out_d,
                )

                def _wrap_greedy(prev_taps: mx.array, *rest: mx.array):
                    taps_3d = prev_taps[None] if prev_taps.ndim == 2 else prev_taps
                    return inner(taps_3d, *rest)

                fn = mx.compile(_wrap_greedy) if self._compiled_enabled else _wrap_greedy
            else:
                inner = self.build_fused_observe_propose_sampled_callable(
                    ring_cap=layer_caps,
                    width=int(width),
                    ring_dtype=ring_dtype,
                    propose_block_size=p_block,
                    observe_rows=int(observe_rows),
                    output_drafts=out_d,
                )

                def _wrap_sampled(prev_taps: mx.array, *rest: mx.array):
                    taps_3d = prev_taps[None] if prev_taps.ndim == 2 else prev_taps
                    return inner(taps_3d, *rest)

                fn = mx.compile(_wrap_sampled) if self._compiled_enabled else _wrap_sampled
            self._obs_propose_chain_fns[key] = fn
        return fn

    def _build_propose_chain_callable(
        self,
        *,
        greedy: bool,
        ring_cap: int | Sequence[int],
        width: int,
        ring_dtype: mx.Dtype,
        block_size_override: int | None = None,
        output_drafts: int | None = None,
    ):
        """Pure-MLX ``propose + on-device chain walk`` without ring mutation."""

        spec = self.spec
        layer_caps = self._normalize_ring_caps(ring_cap)
        p_block = int(spec.block_size if block_size_override is None else block_size_override)
        propose_step = self._build_propose_callable(
            layer_caps,
            width,
            ring_dtype,
            block_size_override=p_block,
            output_drafts=output_drafts,
        )
        is_independent = spec.head is ProposalHead.INDEPENDENT

        if greedy:
            def propose_chain_greedy(
                anchor_id_arr: mx.array,
                pos_arr: mx.array,
                ring_start_arr: mx.array,
                ring_end_arr: mx.array,
                *flat_kv: mx.array,
            ) -> tuple[mx.array]:
                candidate_ids, table = propose_step(
                    anchor_id_arr,
                    pos_arr,
                    ring_start_arr,
                    ring_end_arr,
                    *flat_kv,
                )
                if is_independent:
                    picks = mx.argmax(table[:, 0, :], axis=-1).astype(mx.int32)
                    drafts = mx.take_along_axis(candidate_ids, picks[:, None], axis=-1)[:, 0]
                    block_ids = mx.concatenate([anchor_id_arr, drafts[None, :]], axis=1)
                else:
                    block_ids = greedy_chain_walk(anchor_id_arr, candidate_ids, table)
                return (block_ids.astype(mx.int32),)

            return propose_chain_greedy

        def propose_chain_sampled(
            anchor_id_arr: mx.array,
            pos_arr: mx.array,
            ring_start_arr: mx.array,
            ring_end_arr: mx.array,
            uniforms_arr: mx.array,
            sampler_params_arr: mx.array,
            *flat_kv: mx.array,
        ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
            candidate_ids, table = propose_step(
                anchor_id_arr,
                pos_arr,
                ring_start_arr,
                ring_end_arr,
                *flat_kv,
            )
            block_ids, q_probs, sure = sampled_chain_walk(
                anchor_id_arr,
                candidate_ids,
                table,
                uniforms_arr,
                sampler_params_arr,
                independent=is_independent,
            )
            return (
                block_ids.astype(mx.int32),
                candidate_ids.astype(mx.int32),
                q_probs.astype(mx.float32),
                sure,
            )

        return propose_chain_sampled

    def _get_propose_chain_fn(
        self,
        *,
        greedy: bool,
        ring_cap: int | Sequence[int],
        width: int,
        ring_dtype: mx.Dtype,
        compiled: bool,
        block_size_override: int | None = None,
        output_drafts: int | None = None,
    ):
        p_block = int(self.spec.block_size if block_size_override is None else block_size_override)
        out_d = p_block - 1 if output_drafts is None else int(output_drafts)
        layer_caps = self._normalize_ring_caps(ring_cap)
        cap_key = self._ring_cap_key(layer_caps)
        mode_tag = "g" if greedy else "s"
        key = (mode_tag, cap_key, int(width), str(ring_dtype), bool(compiled), p_block, out_d)
        fn = self._propose_chain_fns.get(key)
        if fn is None:
            raw = self._build_propose_chain_callable(
                greedy=greedy,
                ring_cap=layer_caps,
                width=int(width),
                ring_dtype=ring_dtype,
                block_size_override=p_block,
                output_drafts=out_d,
            )
            fn = mx.compile(raw) if compiled else raw
            self._propose_chain_fns[key] = fn
        return fn

    def propose_chain(
        self,
        ring: StaticContextRing,
        anchor: int,
        *,
        greedy: bool,
        uniforms: mx.array | None = None,
        sampler_params: mx.array | None = None,
        candidates: int | None = None,
        quiet: bool = False,
        block_size_override: int | None = None,
        output_drafts: int | None = None,
        on_submitted: Callable[[], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> tuple[mx.array, list[int], mx.array | None, mx.array | None, mx.array | None]:
        """Run ``propose + on-device chain walk`` without ring mutation (0 host ``draft_chain``).

        Returns what ``propose_with_observe_chain`` does.
        """

        started = time.perf_counter()
        width = self._resolve_width(candidates)
        p_block = int(
            self.spec.block_size if block_size_override is None else block_size_override
        )
        out_d = p_block - 1 if output_drafts is None else int(output_drafts)
        if not greedy and (uniforms is None or sampler_params is None):
            raise ValueError("propose_chain(greedy=False) requires uniforms and sampler_params")

        dirty: list[mx.array] = []
        anchor_id_arr, d1 = _write_i32_slot(self._scalar_i32_slots, "anchor", (1, 1), (int(anchor),))
        pos_arr, d2 = _write_i32_slot(self._scalar_i32_slots, "pos", (1,), (int(ring.end),))
        ring_start_arr, d3 = _write_i32_slot(self._scalar_i32_slots, "ring_start", (1,), (int(ring.start),))
        ring_end_arr, d4 = _write_i32_slot(self._scalar_i32_slots, "ring_end", (1,), (int(ring.end),))
        for arr, is_dirty in (
            (anchor_id_arr, d1),
            (pos_arr, d2),
            (ring_start_arr, d3),
            (ring_end_arr, d4),
        ):
            if is_dirty:
                dirty.append(arr)
        flat_kv = [arr for pair in zip(ring.keys, ring.values) for arr in pair]
        if greedy:
            inputs = [anchor_id_arr, pos_arr, ring_start_arr, ring_end_arr, *flat_kv]
            prefix_count = 4
        else:
            assert uniforms is not None and sampler_params is not None
            dirty.append(uniforms)
            inputs = [
                anchor_id_arr,
                pos_arr,
                ring_start_arr,
                ring_end_arr,
                uniforms,
                sampler_params,
                *flat_kv,
            ]
            prefix_count = 6

        can_native = (
            self._native_enabled
            and self._compiled_enabled
            and self._site is not None
            and mx.default_device() == mx.gpu
            and not self._site.declined()
        )
        cap_key = self._ring_cap_key(ring.layer_capacities)
        mode_tag = "prop_g" if greedy else "prop_s"
        geometry = (
            mode_tag,
            cap_key,
            int(width),
            str(ring.dtype),
            bool(self._compact_head is not None),
            p_block,
            *(
                (out_d,)
                if out_d != (p_block - 1)
                else ()
            ),
        )
        family = geometry[:5]
        submitted_ran = False

        def _on_sub_once() -> None:
            nonlocal submitted_ran
            if not submitted_ran and on_submitted is not None:
                submitted_ran = True
                on_submitted()

        sub_cb = _on_sub_once if on_submitted is not None else None
        ticket = None
        if can_native and self._site is not None:
            if self._site.plan(geometry, quiet=bool(quiet), family=family):
                ticket = begin_site_with_overlap(
                    self._site,
                    geometry,
                    inputs,
                    extra_refs=2,
                    quiet=bool(quiet),
                    planned=True,
                    windows=None,
                    kin=geometry,
                    should_stop=should_stop,
                    on_submitted=sub_cb,
                    fast_cache=self._fast_layout_cache,
                    layout_trusted=False,
                    layout_gen=self._layout_gen,
                    prefix_check_count=prefix_count,
                    dirty_inputs=dirty or None,
                )

        if ticket is not None and ticket.native:
            outputs = ticket.outputs
            ticket.finish(outputs)
            self.propose_native += 1
        elif self._compiled_enabled:
            fn = self._get_propose_chain_fn(
                greedy=greedy,
                ring_cap=ring.layer_capacities,
                width=width,
                ring_dtype=ring.dtype,
                compiled=True,
                block_size_override=p_block,
                output_drafts=out_d,
            )
            try:
                outputs = fn(*inputs)
            except Exception as exc:
                if ticket is not None:
                    ticket.abandon(f"exception:{type(exc).__name__}", repr(exc)[:200])
                raise
            if ticket is not None:
                ticket.finish(outputs)
            self.propose_compiled += 1
        else:
            fn = self._get_propose_chain_fn(
                greedy=greedy,
                ring_cap=ring.layer_capacities,
                width=width,
                ring_dtype=ring.dtype,
                compiled=False,
                block_size_override=p_block,
                output_drafts=out_d,
            )
            outputs = fn(*inputs)
            self.propose_eager += 1

        support = () if greedy else tuple(outputs[1:4])
        block_ids, (cand_ids, q_probs, sure) = outputs[0], support or (None, None, None)

        if ticket is None or ticket.kind == "fallback":
            mx.eval(block_ids, *support)
        if sub_cb is not None and not submitted_ran:
            sub_cb()

        self.propose_ms_total += 1000.0 * (time.perf_counter() - started)
        block_tokens = [int(t) for t in np.asarray(block_ids).reshape(-1).tolist()]
        return block_ids, block_tokens, cand_ids, q_probs, sure

    def propose_with_observe_chain(
        self,
        ring: StaticContextRing,
        prev_taps_3d: mx.array,
        prev_pos: int,
        anchor: int,
        *,
        greedy: bool,
        uniforms: mx.array | None = None,
        sampler_params: mx.array | None = None,
        candidates: int | None = None,
        quiet: bool = False,
        block_size_override: int | None = None,
        output_drafts: int | None = None,
        on_submitted: Callable[[], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> tuple[mx.array, list[int], mx.array | None, mx.array | None, mx.array | None]:
        """Fuse ``observe + propose + on-GPU chain walk`` in one CB.

        Eliminates host ``np.array(table)`` copy, Python ``draft_chain`` softmax/RNG,
        and ``q_ids``/``q_probs`` re-upload between propose and verify on split SSD runs.
        Returns ``(block_ids_mx [1, out_drafts + 1], block_tokens, cand_ids_mx, q_probs_mx, sure_mx [out_drafts, 2])``,
        the last as ``kernels.sampled_chain_walk`` says; ``greedy=True`` has only the first two.
        """

        started = time.perf_counter()
        width = self._resolve_width(candidates)
        p_block = int(
            self.spec.block_size if block_size_override is None else block_size_override
        )
        out_d = p_block - 1 if output_drafts is None else int(output_drafts)
        n_obs = int(prev_taps_3d.shape[0] if prev_taps_3d.ndim == 2 else prev_taps_3d.shape[1])
        n_layers = int(ring.num_layers)
        if not greedy and (uniforms is None or sampler_params is None):
            raise ValueError("propose_with_observe_chain(greedy=False) requires uniforms and sampler_params")
        if not ring.fits_fused_observe(prev_pos, n_obs):
            # Straddling an unbounded full-attention layer capacity boundary
            # would wrap rejected rows over committed prefix slots; fall back
            # to committed-only observe + device propose_chain.
            keep = max(0, min(n_obs, int(ring.end) - int(prev_pos)))
            if keep > 0:
                if ring.initialized and int(ring.end) > int(prev_pos):
                    ring.end = int(prev_pos)
                committed_taps = (
                    prev_taps_3d[:keep]
                    if prev_taps_3d.ndim == 2
                    else prev_taps_3d[:, :keep, :]
                )
                self.observe(ring, committed_taps, position=int(prev_pos), sync=False)
            return self.propose_chain(
                ring,
                anchor,
                greedy=greedy,
                uniforms=uniforms,
                sampler_params=sampler_params,
                candidates=candidates,
                quiet=quiet,
                block_size_override=block_size_override,
                output_drafts=out_d,
                on_submitted=on_submitted,
                should_stop=should_stop,
            )

        dirty: list[mx.array] = []
        prev_pos_arr, d0 = _write_i32_slot(self._scalar_i32_slots, "prev_pos", (1,), (int(prev_pos),))
        anchor_id_arr, d1 = _write_i32_slot(self._scalar_i32_slots, "anchor", (1, 1), (int(anchor),))
        pos_arr, d2 = _write_i32_slot(self._scalar_i32_slots, "pos", (1,), (int(ring.end),))
        ring_start_arr, d3 = _write_i32_slot(self._scalar_i32_slots, "ring_start", (1,), (int(ring.start),))
        ring_end_arr, d4 = _write_i32_slot(self._scalar_i32_slots, "ring_end", (1,), (int(ring.end),))
        for arr, is_dirty in (
            (prev_pos_arr, d0),
            (anchor_id_arr, d1),
            (pos_arr, d2),
            (ring_start_arr, d3),
            (ring_end_arr, d4),
        ):
            if is_dirty:
                dirty.append(arr)
        flat_kv = [arr for pair in zip(ring.keys, ring.values) for arr in pair]
        ring.keys = []
        ring.values = []
        if greedy:
            inputs = [
                prev_taps_3d,
                prev_pos_arr,
                anchor_id_arr,
                pos_arr,
                ring_start_arr,
                ring_end_arr,
                *flat_kv,
            ]
            kv_start = 6
        else:
            assert uniforms is not None and sampler_params is not None
            dirty.append(uniforms)
            inputs = [
                prev_taps_3d,
                prev_pos_arr,
                anchor_id_arr,
                pos_arr,
                ring_start_arr,
                ring_end_arr,
                uniforms,
                sampler_params,
                *flat_kv,
            ]
            kv_start = 8
        del flat_kv

        can_native = (
            self._native_enabled
            and self._compiled_enabled
            and self._site is not None
            and mx.default_device() == mx.gpu
            and not self._site.declined()
        )
        cap_key = self._ring_cap_key(ring.layer_capacities)
        mode_tag = "obs_prop_g" if greedy else "obs_prop_s"
        geometry = (
            mode_tag,
            cap_key,
            int(width),
            str(ring.dtype),
            bool(self._compact_head is not None),
            p_block,
            n_obs,
            int(prev_taps_3d.ndim),
            str(prev_taps_3d.dtype),
            *(
                (out_d,)
                if out_d != (p_block - 1)
                else ()
            ),
        )
        family = geometry[:5]
        submitted_ran = False

        def _on_sub_once() -> None:
            nonlocal submitted_ran
            if not submitted_ran and on_submitted is not None:
                submitted_ran = True
                on_submitted()

        sub_cb = _on_sub_once if on_submitted is not None else None
        ring_id = id(ring)
        layout_trusted = ring_id == self._last_native_ring_id
        ticket = None
        try:
            if can_native and self._site is not None:
                if self._site.plan(geometry, quiet=bool(quiet), family=family):
                    ticket = begin_site_with_overlap(
                        self._site,
                        geometry,
                        inputs,
                        extra_refs=2,
                        quiet=bool(quiet),
                        planned=True,
                        windows=None,
                        kin=geometry,
                        should_stop=should_stop,
                        on_submitted=sub_cb,
                        fast_cache=self._fast_layout_cache,
                        layout_trusted=layout_trusted,
                        layout_gen=self._layout_gen,
                        prefix_check_count=kv_start,
                        dirty_inputs=dirty if layout_trusted else None,
                    )

            if ticket is not None and ticket.native:
                outputs = ticket.outputs
                self.propose_native += 1
                self._last_native_ring_id = ring_id
            else:
                self._last_native_ring_id = 0
                self._layout_gen += 1
                fn = self._get_obs_propose_chain_fn(
                    greedy=greedy,
                    observe_rows=n_obs,
                    ring_cap=ring.layer_capacities,
                    width=width,
                    ring_dtype=ring.dtype,
                    block_size_override=p_block,
                    output_drafts=out_d,
                )
                try:
                    outputs = fn(*inputs)
                except Exception as exc:
                    if ticket is not None:
                        ticket.abandon(f"exception:{type(exc).__name__}", repr(exc)[:200])
                    raise
                self.propose_compiled += 1
        except BaseException:
            self._last_native_ring_id = 0
            self._layout_gen += 1
            if not ring.keys:
                tail_kv = inputs[kv_start : kv_start + 2 * n_layers]
                ring.keys = [tail_kv[2 * i] for i in range(n_layers)]
                ring.values = [tail_kv[2 * i + 1] for i in range(n_layers)]
            raise

        support = () if greedy else tuple(outputs[1:4])
        block_ids, (cand_ids, q_probs, sure) = outputs[0], support or (None, None, None)
        kv_out = outputs[1 + len(support) : 1 + len(support) + 2 * n_layers]
        ring.keys = [kv_out[2 * i] for i in range(n_layers)]
        ring.values = [kv_out[2 * i + 1] for i in range(n_layers)]
        del inputs

        if ticket is not None:
            ticket.finish(outputs)
        if ticket is None or ticket.kind == "fallback":
            mx.async_eval(*outputs)
            mx.eval(block_ids, *support)
        if sub_cb is not None and not submitted_ran:
            sub_cb()

        self.observe_compiled += 1
        self.propose_ms_total += 1000.0 * (time.perf_counter() - started)
        block_tokens = [int(t) for t in np.asarray(block_ids).reshape(-1).tolist()]
        return block_ids, block_tokens, cand_ids, q_probs, sure

    def propose_with_observe(
        self,
        ring: StaticContextRing,
        prev_taps_3d: mx.array,
        prev_pos: int,
        anchor: int,
        *,
        candidates: int | None = None,
        quiet: bool = False,
        block_size_override: int | None = None,
        output_drafts: int | None = None,
        on_submitted: Callable[[], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> BlockProposal:
        """Fuse ``observe(prev_taps_3d at prev_pos) + propose(anchor at ring.end)`` in one CB."""

        started = time.perf_counter()
        width = self._resolve_width(candidates)
        p_block = int(
            self.spec.block_size if block_size_override is None else block_size_override
        )
        out_d = p_block - 1 if output_drafts is None else int(output_drafts)
        n_obs = int(prev_taps_3d.shape[0] if prev_taps_3d.ndim == 2 else prev_taps_3d.shape[1])
        n_layers = int(ring.num_layers)
        if not ring.fits_fused_observe(prev_pos, n_obs):
            keep = max(0, min(n_obs, int(ring.end) - int(prev_pos)))
            if keep > 0:
                if ring.initialized and int(ring.end) > int(prev_pos):
                    ring.end = int(prev_pos)
                committed_taps = (
                    prev_taps_3d[:keep]
                    if prev_taps_3d.ndim == 2
                    else prev_taps_3d[:, :keep, :]
                )
                self.observe(ring, committed_taps, position=int(prev_pos), sync=False)
            return self.propose(
                ring,
                anchor,
                candidates=candidates,
                quiet=quiet,
                block_size_override=block_size_override,
                output_drafts=out_d,
                on_submitted=on_submitted,
                should_stop=should_stop,
            )

        dirty: list[mx.array] = []
        prev_pos_arr, d0 = _write_i32_slot(self._scalar_i32_slots, "prev_pos", (1,), (int(prev_pos),))
        anchor_id_arr, d1 = _write_i32_slot(self._scalar_i32_slots, "anchor", (1, 1), (int(anchor),))
        pos_arr, d2 = _write_i32_slot(self._scalar_i32_slots, "pos", (1,), (int(ring.end),))
        ring_start_arr, d3 = _write_i32_slot(self._scalar_i32_slots, "ring_start", (1,), (int(ring.start),))
        ring_end_arr, d4 = _write_i32_slot(self._scalar_i32_slots, "ring_end", (1,), (int(ring.end),))
        for arr, is_dirty in (
            (prev_pos_arr, d0),
            (anchor_id_arr, d1),
            (pos_arr, d2),
            (ring_start_arr, d3),
            (ring_end_arr, d4),
        ):
            if is_dirty:
                dirty.append(arr)
        flat_kv = [arr for pair in zip(ring.keys, ring.values) for arr in pair]
        # Drop ring references before invocation so MLX/ReplaySite donate ring KV in place.
        ring.keys = []
        ring.values = []
        inputs = [
            prev_taps_3d,
            prev_pos_arr,
            anchor_id_arr,
            pos_arr,
            ring_start_arr,
            ring_end_arr,
            *flat_kv,
        ]
        del flat_kv

        can_native = (
            self._native_enabled
            and self._compiled_enabled
            and self._site is not None
            and mx.default_device() == mx.gpu
            and not self._site.declined()
        )
        cap_key = self._ring_cap_key(ring.layer_capacities)
        geometry = (
            "obs_prop",
            cap_key,
            int(width),
            str(ring.dtype),
            bool(self._compact_head is not None),
            p_block,
            n_obs,
            *(
                (out_d,)
                if out_d != (p_block - 1)
                else ()
            ),
        )
        family = geometry[:5]
        submitted_ran = False

        def _on_sub_once() -> None:
            nonlocal submitted_ran
            if not submitted_ran and on_submitted is not None:
                submitted_ran = True
                on_submitted()

        sub_cb = _on_sub_once if on_submitted is not None else None
        ring_id = id(ring)
        layout_trusted = ring_id == self._last_native_ring_id
        ticket = None
        try:
            if can_native and self._site is not None:
                if self._site.plan(geometry, quiet=bool(quiet), family=family):
                    ticket = begin_site_with_overlap(
                        self._site,
                        geometry,
                        inputs,
                        extra_refs=2,
                        quiet=bool(quiet),
                        planned=True,
                        windows=None,
                        kin=geometry,
                        should_stop=should_stop,
                        on_submitted=sub_cb,
                        fast_cache=self._fast_layout_cache,
                        layout_trusted=layout_trusted,
                        layout_gen=self._layout_gen,
                        prefix_check_count=6,
                        dirty_inputs=dirty if layout_trusted else None,
                    )

            if ticket is not None and ticket.native:
                outputs = ticket.outputs
                self.propose_native += 1
                self._last_native_ring_id = ring_id
            elif self._compiled_enabled:
                self._last_native_ring_id = 0
                self._layout_gen += 1
                fn = self._get_obs_propose_fn(
                    observe_rows=n_obs,
                    ring_cap=ring.layer_capacities,
                    width=width,
                    ring_dtype=ring.dtype,
                    compiled=True,
                    block_size_override=p_block,
                    output_drafts=out_d,
                )
                try:
                    outputs = fn(*inputs)
                except Exception as exc:
                    if ticket is not None:
                        ticket.abandon(f"exception:{type(exc).__name__}", repr(exc)[:200])
                    raise
                self.propose_compiled += 1
            else:
                self._last_native_ring_id = 0
                self._layout_gen += 1
                fn = self._get_obs_propose_fn(
                    observe_rows=n_obs,
                    ring_cap=ring.layer_capacities,
                    width=width,
                    ring_dtype=ring.dtype,
                    compiled=False,
                    block_size_override=p_block,
                    output_drafts=out_d,
                )
                outputs = fn(*inputs)
                self.propose_eager += 1
        except BaseException:
            self._last_native_ring_id = 0
            self._layout_gen += 1
            if not ring.keys:
                tail_kv = inputs[6 : 6 + 2 * n_layers]
                ring.keys = [tail_kv[2 * i] for i in range(n_layers)]
                ring.values = [tail_kv[2 * i + 1] for i in range(n_layers)]
            raise

        candidate_ids = outputs[0]
        table = outputs[1]
        kv_out = outputs[2 : 2 + 2 * n_layers]
        ring.keys = [kv_out[2 * i] for i in range(n_layers)]
        ring.values = [kv_out[2 * i + 1] for i in range(n_layers)]
        del inputs

        if ticket is not None:
            ticket.finish(outputs)
        if ticket is None or ticket.kind == "fallback":
            mx.async_eval(*outputs)
            mx.eval(candidate_ids, table)
        if sub_cb is not None and not submitted_ran:
            sub_cb()

        self.observe_compiled += 1
        self.propose_ms_total += 1000.0 * (time.perf_counter() - started)
        return BlockProposal(
            candidates=np.asarray(candidate_ids, dtype=np.int64),
            transitions=np.asarray(table, dtype=np.float32),
            nucleus=self.spec.head is not ProposalHead.PAIRWISE,
            vocab_size=self.spec.vocab_size,
        )

    def _get_propose_fn(
        self,
        ring_cap: int | Sequence[int],
        width: int,
        ring_dtype: mx.Dtype,
        *,
        compiled: bool,
        block_size_override: int | None = None,
        output_drafts: int | None = None,
    ):
        p_block = int(self.spec.block_size if block_size_override is None else block_size_override)
        out_d = p_block - 1 if output_drafts is None else int(output_drafts)
        layer_caps = self._normalize_ring_caps(ring_cap)
        cap_key = self._ring_cap_key(layer_caps)
        key = (cap_key, int(width), str(ring_dtype), bool(compiled), p_block, out_d)
        fn = self._propose_fns.get(key)
        if fn is None:
            raw = self._build_propose_callable(
                layer_caps,
                width,
                ring_dtype,
                block_size_override=p_block,
                output_drafts=out_d,
            )
            fn = mx.compile(raw) if compiled else raw
            self._propose_fns[key] = fn
        return fn

    def propose(
        self,
        ring: StaticContextRing,
        anchor: int,
        *,
        candidates: int | None = None,
        quiet: bool = False,
        block_size_override: int | None = None,
        output_drafts: int | None = None,
        on_submitted: Callable[[], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> BlockProposal:
        """Draft the block following ``anchor`` at ``ring.end``."""

        started = time.perf_counter()
        width = self._resolve_width(candidates)
        p_block = int(
            self.spec.block_size if block_size_override is None else block_size_override
        )
        out_d = p_block - 1 if output_drafts is None else int(output_drafts)

        dirty: list[mx.array] = []
        anchor_id_arr, d1 = _write_i32_slot(self._scalar_i32_slots, "anchor", (1, 1), (int(anchor),))
        pos_arr, d2 = _write_i32_slot(self._scalar_i32_slots, "pos", (1,), (int(ring.end),))
        ring_start_arr, d3 = _write_i32_slot(self._scalar_i32_slots, "ring_start", (1,), (int(ring.start),))
        ring_end_arr, d4 = _write_i32_slot(self._scalar_i32_slots, "ring_end", (1,), (int(ring.end),))
        for arr, is_dirty in (
            (anchor_id_arr, d1),
            (pos_arr, d2),
            (ring_start_arr, d3),
            (ring_end_arr, d4),
        ):
            if is_dirty:
                dirty.append(arr)
        flat_kv = [arr for pair in zip(ring.keys, ring.values) for arr in pair]
        inputs = [anchor_id_arr, pos_arr, ring_start_arr, ring_end_arr, *flat_kv]

        can_native = (
            self._native_enabled
            and self._compiled_enabled
            and self._site is not None
            and mx.default_device() == mx.gpu
            and not self._site.declined()
        )
        cap_key = self._ring_cap_key(ring.layer_capacities)
        geometry = (
            cap_key,
            int(width),
            str(ring.dtype),
            bool(self._compact_head is not None),
            p_block,
            *(
                (out_d,)
                if out_d != (p_block - 1)
                else ()
            ),
        )
        family = geometry[:4]
        submitted_ran = False

        def _on_sub_once() -> None:
            nonlocal submitted_ran
            if not submitted_ran and on_submitted is not None:
                submitted_ran = True
                on_submitted()

        sub_cb = _on_sub_once if on_submitted is not None else None
        ticket = None
        if can_native and self._site is not None:
            if self._site.plan(geometry, quiet=bool(quiet), family=family):
                ticket = begin_site_with_overlap(
                    self._site,
                    geometry,
                    inputs,
                    extra_refs=2,  # inputs list + ring.keys/values list
                    quiet=bool(quiet),
                    planned=True,
                    windows=None,
                    kin=geometry,
                    should_stop=should_stop,
                    on_submitted=sub_cb,
                    fast_cache=self._fast_layout_cache,
                    layout_trusted=False,
                    layout_gen=self._layout_gen,
                    prefix_check_count=4,
                    dirty_inputs=dirty or None,
                )

        if ticket is not None and ticket.native:
            outputs = ticket.outputs
            ticket.finish(outputs)
            candidate_ids, table = outputs[0], outputs[1]
            self.propose_native += 1
        elif self._compiled_enabled:
            fn = self._get_propose_fn(
                ring.layer_capacities,
                width,
                ring.dtype,
                compiled=True,
                block_size_override=p_block,
                output_drafts=out_d,
            )
            try:
                outputs = fn(*inputs)
            except Exception as exc:
                if ticket is not None:
                    ticket.abandon(f"exception:{type(exc).__name__}", repr(exc)[:200])
                raise
            if ticket is not None:
                ticket.finish(outputs)
            if ticket is None or ticket.kind == "fallback":
                mx.eval(outputs[0], outputs[1])
            candidate_ids, table = outputs[0], outputs[1]
            self.propose_compiled += 1
        else:
            fn = self._get_propose_fn(
                ring.layer_capacities,
                width,
                ring.dtype,
                compiled=False,
                block_size_override=p_block,
                output_drafts=out_d,
            )
            candidate_ids, table = fn(*inputs)
            mx.eval(candidate_ids, table)
            self.propose_eager += 1

        if sub_cb is not None and not submitted_ran:
            sub_cb()
        self.propose_ms_total += 1000.0 * (time.perf_counter() - started)
        return BlockProposal(
            candidates=np.asarray(candidate_ids, dtype=np.int64),
            transitions=np.asarray(table, dtype=np.float32),
            nucleus=self.spec.head is not ProposalHead.PAIRWISE,
            vocab_size=self.spec.vocab_size,
        )


__all__ = [
    "COMPILED_SWITCH",
    "FastBlockDrafterRuntime",
    "FastLayoutCache",
    "NATIVE_SWITCH",
    "PROPOSE_SITE",
    "StaticContextRing",
    "begin_site_with_overlap",
    "unbounded_ring_capacity",
]
