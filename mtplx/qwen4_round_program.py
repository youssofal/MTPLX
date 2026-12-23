# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-CB fused Qwen4 round program (``qwen4.draft`` + fixed-M4 ``qwen4.verify``).

On Qwen4 / Flash-Next trunks (``model_type`` in ``qwen4_exp``, ``qwen4``,
``qwen4_moe``), the 2-CB decode loop dispatches two separate native Metal
command buffers per speculative round with a host sync in between:

1. ``qwen4.draft`` (optional MTP cache-only advance + ``D`` chained MTP draft
   steps -> ``pred_ids`` + draft hiddens + optional sampled top-k support).
2. ``qwen4.verify`` (fixed-M4 compiled trunk verify on ``[primary, *pred_ids]``
   -> target logits, target hidden, GDN/PLE captures, updated trunk cache, and
   optional in-step target argmax/support read).

This module fuses BOTH stages into ONE ``ReplaySite("qwen4.round")`` native
Metal program (default ``split=128`` streamed command buffers via
``MTPLX_QWEN4_ROUND_SPLIT``, matching ``block_draft.round``; set ``=0`` for a
single unsplit command buffer, ``command_buffers_per_run == 1.0``):

* **Stage 1 (MTP draft):** runs optional compiled ``adv_fn`` + ``D`` compiled
  ``step_fn`` iterations (reusing :class:`mtplx.qwen4_draft_program.Qwen4DraftProgram`'s
  shared compiled step/advance callables so zero redundant traces or constant
  Metal buffers are created), and concatenates ``verify_ids = [primary, *pred_ids]``
  purely on device with zero host sync.
* **Stage 2 (fixed-M4 target verify):** optionally computes in-graph PLE aux
  when an in-memory GPU n-gram table is present (GPU-resident PLE tables run
  natively inside ``verify_fn`` via ``_no_ngram_aux``; host SSD sidecar PLE
  declines cleanly with ``host_aux_required``), then executes the installed
  fixed-M4 ``verify_fn`` inside the exact target verify scopes
  (``_decode_trunk_scope``, ``model_forward_kind("target_verify")``,
  ``exact_verify``, ``row_stable_verify``, ``verify_capture_scope``,
  ``compiled_dispatch``).
* **Vision (``rope_delta``):** accepts the image request's ``rope_delta``
  ``[1] int32`` tensor as an explicit graph input feeding both MTP and trunk
  verify natively (identical to text turns).
* **In-place bank aliasing:** passes 5-tuple ``windows`` covering BOTH MTP QSA
  banks and target QSA banks so first-use checks and native replays write all
  QSA banks in place with zero whole-bank copies.
* **Sampled float64 draft confirmation:** after the single-CB round finishes,
  confirms every draft step in float64 using
  :func:`mtplx.qwen4_draft_device_chain.host_distribution` and
  :func:`mtplx.qwen4_draft_device_chain.host_pick`. On any rare float32/float64
  CDF boundary disagreement at step ``d``, rolls back the target verify state
  via :meth:`CompiledVerifyBank.rollback_fixed_m4_round_verify`, trims the MTP
  cache back to ``base_offset + adv_rows + d + 1``, and returns
  ``verified=False, cut_at=d`` so ``generation.py`` finishes the serial draft
  tail and runs normal verify (exact Class-A/B parity).
"""

from __future__ import annotations

import contextlib
import os
import time
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import mlx.core as mx
import numpy as np

from .attention_context import (
    compiled_dispatch,
    exact_verify,
    model_forward_kind,
    row_stable_verify,
)
from .compile_state import compiled_step_body
from .engine import runtime as _engine_runtime
from .engine import sites_qwen4
from .engine.runtime import ReplayLost
from .engine.site import ReplaySite, load_early
from .graphbank import VERIFY_SPEC_KIND_QSA
from . import qwen4_draft_device_chain as _device_chain
from . import qwen4_draft_program as _draft_prog
from .qwen4_mtp_advance import MAX_WINDOW as MAX_ADVANCE_ROWS
from .sampling import SamplerConfig, SparseDistribution

SWITCH = "MTPLX_QWEN4_ROUND_PROGRAM"
NATIVE_SWITCH = "MTPLX_QWEN4_ROUND_PROGRAM_NATIVE"
ROUND_SPLIT_ENV = "MTPLX_QWEN4_ROUND_SPLIT"
DEFAULT_ROUND_SPLIT = 128
ROUND_SITE = "qwen4.round"

_SITE_ATTRIBUTE = "_mtplx_qwen4_native_round_site"
_PROGRAMS_ATTRIBUTE = "_mtplx_qwen4_round_programs"
_PLE_AUX_COMPILED_ATTRIBUTE = "_mtplx_qwen4_round_ple_aux_compiled"
_PROGRAMS_MAX = 16
_PLE_AUX_COMPILED_MAX = 64


def clear_runtime_caches(rt: Any | None) -> int:
    """Clear cached round programs and compiled PLE-aux entries on ``rt`` (#546)."""
    if rt is None:
        return 0
    cleared = 0
    for attr in (_PROGRAMS_ATTRIBUTE, _PLE_AUX_COMPILED_ATTRIBUTE):
        cache = getattr(rt, attr, None)
        if isinstance(cache, dict):
            cleared += len(cache)
            cache.clear()
    return cleared

_TRUTHY = frozenset({"1", "on", "true", "yes"})
_FALSY = frozenset({"0", "off", "false", "no"})

_REPORT: dict[str, Any] = {
    "rounds": 0,
    "native_rounds": 0,
    "compiled_rounds": 0,
    "vision_rounds": 0,
    "cuts": 0,
    "fused_advances": 0,
    "advance_rows": 0,
    "declined": {},
    "modes": {"greedy": 0, "sampled": 0},
    "depths": {},
    "widths": {},
}


def enabled() -> bool:
    """True when single-CB ``qwen4.round`` is explicitly opted in.

    Defaults off because 4x ``adv_rows`` program keys add recording/sealing tax
    across capacity buckets on short/medium prompts while tying 2-CB at steady
    state; set ``MTPLX_QWEN4_ROUND_PROGRAM=1`` to enable.
    """

    raw = os.environ.get(SWITCH, "").strip().lower()
    if not raw:
        return False
    return raw in _TRUTHY


def native_enabled() -> bool:
    """True when native ``ReplaySite("qwen4.round")`` replay is allowed (default True)."""

    raw = os.environ.get(NATIVE_SWITCH, "").strip().lower()
    if not raw:
        return True
    return raw not in _FALSY


def report() -> dict[str, Any]:
    """Process-wide counters for ``Qwen4RoundProgram``."""

    return {
        "rounds": int(_REPORT["rounds"]),
        "native_rounds": int(_REPORT["native_rounds"]),
        "compiled_rounds": int(_REPORT["compiled_rounds"]),
        "vision_rounds": int(_REPORT["vision_rounds"]),
        "cuts": int(_REPORT["cuts"]),
        "fused_advances": int(_REPORT["fused_advances"]),
        "advance_rows": int(_REPORT["advance_rows"]),
        "declined": dict(_REPORT["declined"]),
        "modes": dict(_REPORT["modes"]),
        "depths": dict(_REPORT["depths"]),
        "widths": dict(_REPORT["widths"]),
    }


def reset_report() -> None:
    """Reset process counters (tests and benchmarks)."""

    _REPORT["rounds"] = 0
    _REPORT["native_rounds"] = 0
    _REPORT["compiled_rounds"] = 0
    _REPORT["vision_rounds"] = 0
    _REPORT["cuts"] = 0
    _REPORT["fused_advances"] = 0
    _REPORT["advance_rows"] = 0
    _REPORT["declined"].clear()
    _REPORT["modes"] = {"greedy": 0, "sampled": 0}
    _REPORT["depths"].clear()
    _REPORT["widths"].clear()


def _decline(reason: str) -> None:
    bucket = _REPORT["declined"]
    bucket[reason] = bucket.get(reason, 0) + 1
    return None


# ---------------------------------------------------------------------------
# Weight & operand pinning for ReplaySite("qwen4.round")
# ---------------------------------------------------------------------------


def _collect_ple_arrays(text: Any, seen: set[int], out: list[mx.array]) -> None:
    inner = getattr(text, "model", None) if text is not None else None
    layers = getattr(inner, "layers", None) if inner is not None else None
    if not layers:
        return
    for layer in layers:
        ple = getattr(layer, "ple", None)
        if ple is None:
            continue
        ple_emb = getattr(ple, "ple_embedding", None)
        if ple_emb is None:
            continue
        for attr in (
            "layer_multipliers",
            "ngram_heads_vocab_sizes",
            "ngram_heads_offsets",
            "_v3_pack",
        ):
            _draft_prog._collect_arrays(getattr(ple_emb, attr, None), seen, out)
        gpu_table = getattr(ple_emb, "_gpu_ple_table", None)
        if gpu_table is not None and hasattr(gpu_table, "pin_arrays"):
            try:
                _draft_prog._collect_arrays(gpu_table.pin_arrays(), seen, out)
            except Exception:  # noqa: BLE001
                pass


def _pins(rt: Any) -> list[mx.array]:
    """Every read-only array bound by MTP draft + target fixed-M4 verify."""

    if rt is None:
        return []
    arrays: list[mx.array] = []
    seen: set[int] = set()
    for arr in sites_qwen4.model_arrays(rt):
        if isinstance(arr, mx.array) and id(arr) not in seen:
            seen.add(id(arr))
            arrays.append(arr)
    for arr in _draft_prog._pins(rt):
        if isinstance(arr, mx.array) and id(arr) not in seen:
            seen.add(id(arr))
            arrays.append(arr)
    text = _draft_prog._extract_text_model(rt)
    _collect_ple_arrays(text, seen, arrays)
    no_aux = getattr(rt, "_mtplx_no_ngram_aux", None)
    if isinstance(no_aux, mx.array) and id(no_aux) not in seen:
        seen.add(id(no_aux))
        arrays.append(no_aux)
    return arrays


def _live_pins(rt: Any) -> list[mx.array]:
    """Persistent operands and lazily populated packs pinned before each recording."""

    arrays: list[mx.array] = []
    seen: set[int] = set()
    for arr in sites_qwen4.persistent_operands():
        if isinstance(arr, mx.array) and id(arr) not in seen:
            seen.add(id(arr))
            arrays.append(arr)
    for arr in _draft_prog._live_pins(rt):
        if isinstance(arr, mx.array) and id(arr) not in seen:
            seen.add(id(arr))
            arrays.append(arr)
    if rt is not None:
        text = _draft_prog._extract_text_model(rt)
        if text is not None and hasattr(text, "named_modules"):
            for _mname, sub in text.named_modules():
                for attr in (
                    "_v3_pack",
                    "_q8_verify_pack",
                    "_q4_verify_pack",
                    "_mtplx_hc_mixer_row",
                    "_inv_freq",
                    "_mrope_axes",
                ):
                    _draft_prog._collect_arrays(getattr(sub, attr, None), seen, arrays)
        _collect_ple_arrays(text, seen, arrays)
        no_aux = getattr(rt, "_mtplx_no_ngram_aux", None)
        if isinstance(no_aux, mx.array) and id(no_aux) not in seen:
            seen.add(id(no_aux))
            arrays.append(no_aux)
    return arrays


def _output_name(index: int) -> str:
    return f"qwen4_round_out[{index}]"


def _resolve_round_split() -> int:
    """Resolve streamed CB split interval (launches per CB) for ``qwen4.round``.

    Reads ``MTPLX_QWEN4_ROUND_SPLIT`` (``0`` disables splitting into one
    command buffer). Unset, invalid, or negative values default to
    ``DEFAULT_ROUND_SPLIT`` (128), matching ``block_draft.round``.
    """

    raw = (os.environ.get(ROUND_SPLIT_ENV) or "").strip()
    if not raw:
        return DEFAULT_ROUND_SPLIT
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_ROUND_SPLIT
    if value < 0 or value > 0x7FFFFFFF:
        return DEFAULT_ROUND_SPLIT
    return value


def round_site(rt: Any) -> ReplaySite:
    """Process-lifetime ``ReplaySite("qwen4.round")`` attached to ``rt``."""

    site = getattr(rt, _SITE_ATTRIBUTE, None)
    if site is None:
        if native_enabled():
            load_early()
        try:
            ref = weakref.ref(rt)
            get_rt = ref
        except TypeError:
            def get_rt(_owner=rt):
                return _owner

        site = ReplaySite(
            ROUND_SITE,
            output_names=_output_name,
            split=_resolve_round_split(),
            settle_copies=True,
        )
        site.pin_from(lambda: _pins(get_rt()))
        site.pin_before_each_recording(lambda: _live_pins(get_rt()))
        eng = getattr(site, "_engine", None)
        if eng is not None:
            sites_qwen4.ensure_spin_lead(eng)
        elif _engine_runtime._ENGINE is not None:
            sites_qwen4.ensure_spin_lead(_engine_runtime._ENGINE)
        object.__setattr__(rt, _SITE_ATTRIBUTE, site)
        sites_qwen4._SITES.add(site)
    return site


def _try_fast_step(
    site: ReplaySite,
    geometry: tuple[Any, ...],
    inputs: list[mx.array],
    *,
    extra_refs: int,
    should_stop: Callable[[], bool] | None,
    started: float,
) -> list[mx.array] | None:
    """Execute a live ``qwen4.round`` program in one C++ ``Engine.step_round`` crossing.

    Avoids the double nanobind crossing (``submit`` + ``collect``) on steady-state
    live entries while falling back cleanly to ``site.begin(...)`` during warm-up,
    recording, first-use checks, shadow checks, cancellation, or any benign decline.
    """

    if not _engine_runtime.fast_step_enabled():
        return None
    if _engine_runtime.mode() in ("0", "shadow"):
        return None
    if callable(should_stop) and should_stop():
        return None
    if getattr(site, "_open", None) is not None or getattr(site, "_declined", False):
        return None
    mixed_fn = getattr(site, "_mixed_declines", None)
    if callable(mixed_fn) and mixed_fn():
        return None
    engine = getattr(site, "_engine", None)
    if engine is None:
        return None
    step_fn = getattr(engine, "step_round", None)
    if step_fn is None:
        return None
    entries = getattr(site, "_entries", None)
    if not isinstance(entries, dict):
        return None
    layout_fn = getattr(site, "_layout_key", None)
    layout = (
        layout_fn(engine, inputs)
        if callable(layout_fn)
        else (len(inputs), engine.layout_key(inputs))
    )
    key = (geometry, layout)
    entry = entries.get(key)
    if entry is None or getattr(entry, "state", None) != "live" or entry.program is None:
        return None
    shadow_every = int(getattr(site, "_shadow_every", 0) or 0)
    if shadow_every > 0 and (entry.native_runs + 1) % shadow_every == 0:
        return None
    sites_qwen4.ensure_spin_lead(engine)
    try:
        outputs, reason, _pkt, _com = step_fn(
            entry.program,
            inputs,
            packet_output=-1,
            rows=1,
            commit_output=-1,
            extra_refs=extra_refs,
            should_stop=should_stop,
        )
    except ReplayLost as exc:
        refuse_fn = getattr(site, "_refuse", None)
        if callable(refuse_fn):
            refuse_fn(entry, f"replay_lost_{exc.code}", repr(exc))
        count_fn = getattr(site, "_count", None)
        if exc.wrote_inputs:
            if callable(count_fn):
                count_fn("replay_lost")
            raise
        if callable(count_fn):
            count_fn(f"refused:{getattr(entry, 'refused', exc.code)}")
        return None
    if reason or outputs is None:
        return None
    if hasattr(entries, "move_to_end"):
        entries.move_to_end(key)
    counters = site.counters
    if "calls" in counters:
        counters["calls"] += 1
    counters["native"] += 1
    if "native_calls" in counters:
        counters["native_calls"] += 1
    if hasattr(entry, "calls"):
        entry.calls += 1
    entry.native_runs += 1
    dispatched = counters.get("cut_dispatches")
    if isinstance(dispatched, dict):
        for cut, n_cut in entry.cut_dispatches.items():
            dispatched[cut] = dispatched.get(cut, 0) + n_cut
    try:
        last = engine.last_run()
    except Exception:  # noqa: BLE001 - timing accounting never breaks a round
        last = None
    now = time.perf_counter()
    if last:
        for name in ("launches", "command_buffers", "encode_ns", "gpu_ns", "cpu_ns"):
            counters[name] += int(last.get(name, 0) or 0)
        counters["inputs_grown"] += int(last.get("grown", 0) or 0)
        counters["inputs_grown_bytes"] += int(last.get("grown_bytes", 0) or 0)
    counters["native_wall_s"] += now - started
    return list(outputs)


# ---------------------------------------------------------------------------
# Result container & Qwen4RoundProgram
# ---------------------------------------------------------------------------


@dataclass
class Qwen4RoundResult:
    """Result of one fused ``Qwen4RoundProgram.run_round`` execution."""

    draft_tokens: list[int]
    draft_distributions: list[SparseDistribution | None]
    draft_hiddens: list[mx.array]
    predicted_ids: list[int]
    verify_logits: mx.array | None
    verify_hidden: mx.array | None
    native_used: bool
    advanced_rows: int = 0
    cut_at: int | None = None
    verified: bool = True


class Qwen4RoundProgram:
    """Single-CB fused MTP draft + fixed-M4 target verify program for Qwen4."""

    def __init__(
        self,
        rt: Any,
        *,
        depth: int,
        sampler: SamplerConfig | None = None,
        chain_plan: Any | None = None,
    ) -> None:
        self.rt = rt
        self.depth = int(depth)
        self._draft = _draft_prog.Qwen4DraftProgram(
            rt,
            depth=self.depth,
            sampler=sampler,
            chain_plan=chain_plan,
        )
        self._ineligible_reason = self._draft._ineligible_reason
        self._broken = ""
        ple_cache = getattr(rt, _PLE_AUX_COMPILED_ATTRIBUTE, None)
        if ple_cache is None:
            ple_cache = OrderedDict()
            object.__setattr__(rt, _PLE_AUX_COMPILED_ATTRIBUTE, ple_cache)
        self._compiled_ple_aux: dict[tuple[Any, ...], Callable[..., mx.array]] = ple_cache
        if not self._ineligible_reason and native_enabled():
            load_early()

    @property
    def mode(self) -> str:
        return self._draft.mode

    @property
    def _verify_plan(self) -> Any:
        return self._draft._verify_plan

    def _get_compiled_ple_aux(
        self, ple_layer: Any, width: int
    ) -> Callable[[mx.array, mx.array], mx.array]:
        key = (id(ple_layer), int(width))
        fn = self._compiled_ple_aux.get(key)
        if fn is None:
            ngram_idx = int(ple_layer.NGRAM_IDX)
            ple_emb = ple_layer.ple_embedding

            def _ple_aux_body(ids: mx.array, prev_ngram: mx.array) -> mx.array:
                with compiled_step_body():
                    return ple_emb._graph_path(ids, None, ngram_idx, prev=prev_ngram)

            fn = mx.compile(_ple_aux_body)
            self._compiled_ple_aux[key] = fn
            if isinstance(self._compiled_ple_aux, OrderedDict):
                self._compiled_ple_aux.move_to_end(key)
                while len(self._compiled_ple_aux) > _PLE_AUX_COMPILED_MAX:
                    self._compiled_ple_aux.popitem(last=False)
            elif len(self._compiled_ple_aux) > _PLE_AUX_COMPILED_MAX:
                self._compiled_ple_aux.pop(next(iter(self._compiled_ple_aux)), None)
        elif isinstance(self._compiled_ple_aux, OrderedDict):
            self._compiled_ple_aux.move_to_end(key)
        return fn

    def run_round(
        self,
        widened: mx.array,
        token_id: int | mx.array,
        mtp_cache: Sequence[Any],
        target_cache: Any,
        *,
        compiled_verify_bank: Any,
        committed_count: int,
        exact: bool,
        family_capture_commit_active: bool,
        decode_trunk_scope_factory: Callable[[], Any] | None = None,
        uniforms: Sequence[float] | np.ndarray | mx.array | None = None,
        committed: int | None = None,
        rope_delta: int | None = None,
        advance_hidden: mx.array | None = None,
        advance_tokens: Sequence[int] | np.ndarray | mx.array | None = None,
        hidden_window: mx.array | None = None,
    ) -> Qwen4RoundResult | None:
        """Run optional MTP advance + ``D`` draft steps + fixed-M4 verify in ONE CB.

        Returns ``None`` (after counting the decline reason) if the round cannot
        be fused so the caller falls back cleanly to the 2-CB path with both
        caches untouched.
        """

        if self._broken:
            return _decline(self._broken)
        if self._ineligible_reason:
            return _decline(self._ineligible_reason)
        if self._draft._broken:
            return _decline(self._draft._broken)
        if compiled_verify_bank is None:
            return _decline("no_verify_bank")
        if not mtp_cache or len(mtp_cache) != len(self._draft._layers):
            return _decline("draft_layers")

        depth = self.depth
        width = depth + 1
        mode = self._draft._mode

        uniforms_host: list[float] | None = None
        uniforms_mx: mx.array | None = None
        if mode == "sampled":
            if uniforms is None:
                raise ValueError("uniforms are required for sampled Qwen4RoundProgram")
            if isinstance(uniforms, mx.array):
                uniforms_host = [
                    float(x)
                    for x in np.asarray(uniforms, dtype=np.float64).reshape(-1).tolist()
                ]
            else:
                uniforms_host = [float(x) for x in uniforms]
            if len(uniforms_host) != depth:
                raise ValueError(
                    f"expected {depth} uniforms for depth={depth}, got {len(uniforms_host)}"
                )
            uniforms_mx = mx.array(uniforms_host, dtype=mx.float32)

        # 1. Prepare target fixed-M4 verify plan (checks host sidecar aux,
        # flushes mismatched deferred GDN, reserves target QSA capacity, resolves
        # compiled verify_fn) BEFORE mutating MTP buffers or dropping refs.
        verify_plan, verify_decline = compiled_verify_bank.prepare_fixed_m4_round_verify(
            target_cache,
            width=width,
            committed_count=int(committed_count),
            exact=bool(exact),
        )
        if verify_plan is None:
            return _decline(str(verify_decline or "verify_declined"))

        # 2. Prepare MTP advance/draft inputs and QSA buffers.
        all_hidden, all_tokens, adv_rows = self._draft._normalize_advance_inputs(
            widened,
            token_id,
            advance_hidden,
            advance_tokens,
            hidden_window,
        )
        if adv_rows > MAX_ADVANCE_ROWS:
            return _decline("advance_rows_too_large")

        total_mtp_rows = adv_rows + depth
        mtp_offsets: list[int] = []
        mtp_caps: list[int] = []
        mtp_ratios: list[int] = []
        mtp_kv_steps: list[int] = []
        mtp_budgets: list[int] = []
        for entry, layer in zip(mtp_cache, self._draft._layers):
            if not hasattr(entry, "kv") or not hasattr(entry, "raw_keys"):
                return _decline("not_qsa_cache")
            off, cap, ratio, _modified = _draft_prog._prepare_qsa_layer_buffers(
                entry, layer, depth=total_mtp_rows, dtype=all_hidden.dtype
            )
            mtp_offsets.append(off)
            mtp_caps.append(cap)
            mtp_ratios.append(ratio)
            mtp_kv_steps.append(max(1, int(getattr(entry.kv, "step", 256) or 256)))
            idx = layer.self_attn.indexer
            mtp_budgets.append(int(idx.block_topk * idx.ratio))

        base_mtp_offset = mtp_offsets[0]
        if any(off != base_mtp_offset for off in mtp_offsets):
            return _decline("mismatched_layer_offsets")

        # 3. Resolve vision M-RoPE delta shared across Stage 1 (MTP) and Stage 2 (target).
        target_rope_args = verify_plan["rope_args"]
        target_rope_delta = verify_plan["rope_delta"]
        has_target_rope = bool(target_rope_args)
        if has_target_rope:
            if (
                rope_delta is not None
                and target_rope_delta is not None
                and int(rope_delta) != int(target_rope_delta)
            ):
                return _decline("mismatched_rope_delta")
            resolved_delta, delta_decline = self._draft._resolve_rope_delta(
                base_mtp_offset,
                mtp_ratios[0],
                int(target_rope_delta) if target_rope_delta is not None else rope_delta,
            )
            if delta_decline is not None:
                return _decline(delta_decline)
            has_mtp_rope = resolved_delta is not None
            rope_delta_arr: mx.array | None = target_rope_args[0]
            vision_active = True
        else:
            resolved_delta, delta_decline = self._draft._resolve_rope_delta(
                base_mtp_offset, mtp_ratios[0], rope_delta
            )
            if delta_decline is not None:
                return _decline(delta_decline)
            has_mtp_rope = resolved_delta is not None
            rope_delta_arr = (
                mx.array([int(resolved_delta)], dtype=mx.int32)
                if has_mtp_rope
                else None
            )
            vision_active = has_mtp_rope

        has_any_rope = has_mtp_rope or has_target_rope

        # 4. Resolve compiled Stage 1 + Stage 2 functions.
        adv_fn = (
            self._draft._get_compiled_advance(
                adv_rows=adv_rows,
                caps=tuple(mtp_caps),
                ratios=tuple(mtp_ratios),
                kv_steps=tuple(mtp_kv_steps),
                budgets=tuple(mtp_budgets),
                has_rope_delta=has_mtp_rope,
                dtype=all_hidden.dtype,
            )
            if adv_rows > 0
            else None
        )
        step_fn = self._draft._get_compiled_step(
            mode=mode,
            caps=tuple(mtp_caps),
            ratios=tuple(mtp_ratios),
            kv_steps=tuple(mtp_kv_steps),
            budgets=tuple(mtp_budgets),
            has_rope_delta=has_mtp_rope,
            dtype=all_hidden.dtype,
        )

        aux_mode = str(verify_plan["aux_mode"])
        ple_aux_fn = (
            self._get_compiled_ple_aux(verify_plan["ple_layer"], width)
            if aux_mode == "in_graph_ple"
            else None
        )
        verify_fn = verify_plan["verify_fn"]
        verify_host = verify_plan["verify_host"]
        dispatch = verify_plan["dispatch"]
        donate = bool(verify_plan["donate"])
        deferred_gdn_active = bool(verify_plan["deferred_gdn_active"])

        # Save lightweight rollback refs in sampled mode (QSA scalar offsets +
        # GDN/PLE leaves only — never hold QSA bank buffers!).
        saved_qsa_offsets: list[Any] = []
        saved_gdn_leaves: list[list[Any]] = []
        if mode == "sampled":
            for kind, entry, n_leaves in dispatch["state_plan"]:
                if kind == VERIFY_SPEC_KIND_QSA:
                    saved_qsa_offsets.append(entry.kv.cache[2])
                else:
                    saved_gdn_leaves.append(list(entry.cache[:n_leaves]))

        if donate:
            compiled_verify_bank._clear_shadow_leaf_refs()
            compiled_verify_bank._held_state_refs.clear()

        # 5. Assemble flat input vector in fixed layout and drop live container
        # refs on BOTH MTP QSA banks and target QSA banks for 100% in-place donation.
        mtp_offset_arr = mx.array(base_mtp_offset, dtype=mx.int32)
        num_mtp_layers = len(self._draft._layers)

        inputs: list[mx.array] = [all_hidden, all_tokens, mtp_offset_arr]
        for entry in mtp_cache:
            inputs.extend((entry.kv.keys, entry.kv.values, entry.raw_keys, entry.pooled))
            entry.kv.keys = None
            entry.kv.values = None
            entry.raw_keys = None
            entry.pooled = None

        u_idx: int | None = None
        if mode == "sampled":
            assert uniforms_mx is not None
            u_idx = len(inputs)
            inputs.append(uniforms_mx)

        rd_idx: int | None = None
        if has_any_rope:
            assert rope_delta_arr is not None
            rd_idx = len(inputs)
            inputs.append(rope_delta_arr)

        aux_idx: int | None = None
        if aux_mode == "dummy":
            aux_idx = len(inputs)
            inputs.append(verify_plan["static_aux"])

        dk_idx: int | None = None
        if deferred_gdn_active:
            dk_idx = len(inputs)
            inputs.append(verify_plan["deferred_prev_keep_arr"])

        t_state_start = len(inputs)
        for kind, entry, n_leaves in dispatch["state_plan"]:
            if kind == VERIFY_SPEC_KIND_QSA:
                inputs.extend(entry.state_leaves)
                if donate:
                    if getattr(entry, "kv_i8", None) is not None:
                        entry.kv_i8.k_i8 = None
                        entry.kv_i8.k_sc = None
                        entry.kv_i8.v_i8 = None
                        entry.kv_i8.v_sc = None
                    else:
                        entry.kv.cache[0] = None
                        entry.kv.cache[1] = None
                    entry.raw_keys = None
                    entry.pooled = None
            else:
                inputs.extend(entry.cache[:n_leaves])
        t_state_end = len(inputs)

        t_def_start = len(inputs)
        if deferred_gdn_active:
            inputs.extend(verify_plan["deferred_prev_flat"])
        t_def_end = len(inputs)

        # 6. Compute exact output indices & 5-tuple in-place check windows for
        # BOTH MTP QSA banks and target QSA banks.
        first_mtp_cache_out = (1 + depth) if mode == "greedy" else (4 + depth)
        first_verify_out = first_mtp_cache_out + 4 * num_mtp_layers
        first_target_state_out = first_verify_out + 2 + int(verify_plan["active_capture_leaves"])

        windows: list[tuple[int, int, int, int, int]] = []
        for li in range(num_mtp_layers):
            in_base = 3 + 4 * li
            out_base = first_mtp_cache_out + 4 * li
            windows.extend(
                (
                    (in_base, 2, 2, total_mtp_rows, out_base),
                    (in_base + 1, 2, 2, total_mtp_rows, out_base + 1),
                    (in_base + 2, 1, 2, total_mtp_rows, out_base + 2),
                )
            )
        state_pos = 0
        for kind, _entry, n_leaves in dispatch["state_plan"]:
            if kind == VERIFY_SPEC_KIND_QSA and int(n_leaves) in (5, 7):
                in_base = t_state_start + state_pos
                out_base = first_target_state_out + state_pos
                if int(n_leaves) == 7:
                    offset_idx = in_base + 4
                    windows.extend(
                        (
                            (in_base, 1, offset_idx, width, out_base),
                            (in_base + 1, 1, offset_idx, width, out_base + 1),
                            (in_base + 2, 1, offset_idx, width, out_base + 2),
                            (in_base + 3, 1, offset_idx, width, out_base + 3),
                            (in_base + 5, 1, offset_idx, width, out_base + 5),
                        )
                    )
                else:
                    offset_idx = in_base + 2
                    windows.extend(
                        (
                            (in_base, 2, offset_idx, width, out_base),
                            (in_base + 1, 2, offset_idx, width, out_base + 1),
                            (in_base + 3, 1, offset_idx, width, out_base + 3),
                        )
                    )
            state_pos += int(n_leaves)

        from .models.qwen4_exp import _qsa_dense_verify_fused_enabled

        qsa_fused = bool(_qsa_dense_verify_fused_enabled())
        family = (
            "qwen4_round",
            mode,
            int(depth),
            int(adv_rows),
            num_mtp_layers,
            str(all_hidden.dtype),
            self._draft._head.identity_key,
            has_mtp_rope,
            has_target_rope,
            self._draft._top_k if mode == "sampled" else 0,
            round(self._draft._temperature, 8) if mode == "sampled" else 0.0,
            round(self._draft._top_p, 8) if mode == "sampled" else 1.0,
            qsa_fused,
            verify_plan["verify_family"],
        )
        # Share warm-up & quiet-start across adv_rows (0..D) once one goes live.
        plan_family = (
            "qwen4_round",
            mode,
            int(depth),
            num_mtp_layers,
            str(all_hidden.dtype),
            self._draft._head.identity_key,
            has_mtp_rope,
            has_target_rope,
            self._draft._top_k if mode == "sampled" else 0,
            round(self._draft._temperature, 8) if mode == "sampled" else 0.0,
            round(self._draft._top_p, 8) if mode == "sampled" else 1.0,
            qsa_fused,
            verify_plan["verify_family"],
        )
        geometry = (*family, tuple(mtp_caps), int(verify_plan["target_capacity"]))

        def _restore_banks_on_error(
            mtp_restore: Sequence[mx.array],
            target_restore: Sequence[mx.array],
        ) -> None:
            if len(mtp_restore) == 4 * num_mtp_layers:
                for li, entry in enumerate(mtp_cache):
                    base = 4 * li
                    entry.kv.keys = mtp_restore[base]
                    entry.kv.values = mtp_restore[base + 1]
                    entry.raw_keys = mtp_restore[base + 2]
                    entry.pooled = mtp_restore[base + 3]
            if donate and len(target_restore) == int(verify_plan["state_leaves"]):
                pos = 0
                for kind, entry, n_leaves in dispatch["state_plan"]:
                    if kind == VERIFY_SPEC_KIND_QSA:
                        entry.set_state_leaves(target_restore[pos : pos + int(n_leaves)])
                    pos += int(n_leaves)

        # 7. Consult ReplaySite("qwen4.round") — prefer 1-crossing C++ step_round
        # when the program for (geometry, layout) is already live.
        ticket = None
        fast_outputs: list[mx.array] | None = None
        if native_enabled():
            _round_started = time.perf_counter()
            site = round_site(self.rt)
            abort_check = getattr(compiled_verify_bank, "abort_check", None)
            fast_outputs = _try_fast_step(
                site,
                geometry,
                inputs,
                extra_refs=1 if donate else 2,
                should_stop=abort_check,
                started=_round_started,
            )
            if fast_outputs is None:
                quiet = (
                    False
                    if committed is None
                    else site.quiet_start(int(committed), plan_family)
                )
                if site.plan(geometry, quiet=quiet, family=plan_family):
                    admit = (
                        compiled_verify_bank.capacity_plan.admit_growth
                        if getattr(compiled_verify_bank, "capacity_plan", None) is not None
                        else None
                    )
                    try:
                        ticket = site.begin(
                            geometry,
                            inputs,
                            admit=admit,
                            extra_refs=1 if donate else 2,
                            quiet=quiet,
                            planned=True,
                            windows=windows,
                            kin=family,
                            should_stop=abort_check,
                            started=_round_started,
                        )
                    except ReplayLost:
                        raise

        native_used = bool(fast_outputs is not None or (ticket is not None and ticket.native))
        if fast_outputs is not None:
            outputs = fast_outputs
            inputs.clear()
        elif native_used:
            assert ticket is not None
            outputs = list(ticket.outputs)
            inputs.clear()
        else:
            in_hidden = inputs[0]
            in_tokens = inputs[1]
            cur_offset = inputs[2]
            cur_mtp_caches = list(inputs[3 : 3 + 4 * num_mtp_layers])
            u_all = inputs[u_idx] if u_idx is not None else None
            rd_arr = inputs[rd_idx] if rd_idx is not None else None
            static_aux_arr = inputs[aux_idx] if aux_idx is not None else None
            deferred_keep_in = inputs[dk_idx] if dk_idx is not None else None
            target_state_in = list(inputs[t_state_start:t_state_end])
            deferred_prev_in = (
                list(inputs[t_def_start:t_def_end]) if deferred_gdn_active else []
            )
            inputs.clear()

            step_hiddens: list[mx.array] = []
            step_preds: list[mx.array] = []
            step_locals: list[mx.array] = []
            step_vals: list[mx.array] = []
            step_probs: list[mx.array] = []
            adv_args: list[mx.array] = []
            step_args: list[mx.array] = []
            verify_args: list[mx.array] = []

            try:
                # ---------------- Stage 1: MTP advance + D draft steps ----------------
                primary_tok_1x1 = (
                    in_tokens[:, adv_rows : adv_rows + 1]
                    if adv_rows > 0
                    else in_tokens
                )
                if adv_rows > 0:
                    assert adv_fn is not None
                    adv_hid = in_hidden[:, :adv_rows, :]
                    adv_tok = in_tokens[:, :adv_rows]
                    cur_widened = in_hidden[:, adv_rows : adv_rows + 1, :]
                    cur_token = primary_tok_1x1
                    in_hidden = None
                    in_tokens = None

                    adv_args = [adv_hid, adv_tok, cur_offset, *cur_mtp_caches]
                    cur_mtp_caches = []
                    if has_mtp_rope and rd_arr is not None:
                        adv_args.append(rd_arr)
                    adv_out = adv_fn(*adv_args)
                    adv_args.clear()
                    adv_hid = None
                    adv_tok = None
                    cur_offset = adv_out[0]
                    cur_mtp_caches = list(adv_out[1:])
                    adv_out = None
                    mx.eval(cur_offset, *cur_mtp_caches)
                else:
                    cur_widened = in_hidden
                    cur_token = primary_tok_1x1
                    in_hidden = None
                    in_tokens = None

                for d in range(depth):
                    step_args = [cur_widened, cur_token, cur_offset, *cur_mtp_caches]
                    cur_mtp_caches = []
                    if mode == "sampled":
                        assert u_all is not None
                        step_args.append(u_all[d : d + 1])
                    if has_mtp_rope and rd_arr is not None:
                        step_args.append(rd_arr)

                    step_out = step_fn(*step_args)
                    step_args.clear()

                    if mode == "greedy":
                        next_tok = step_out[0]
                        next_widened = step_out[1]
                        cur_offset = step_out[2]
                        cur_mtp_caches = list(step_out[3:])
                        step_out = None
                        step_preds.append(next_tok)
                        step_hiddens.append(next_widened)
                        if d + 1 < depth:
                            cur_widened = next_widened
                            cur_token = next_tok.reshape(1, 1)
                            mx.eval(cur_widened, cur_token, cur_offset, *cur_mtp_caches)
                    else:
                        next_tok = step_out[0]
                        cand_local = step_out[1]
                        cand_vals = step_out[2]
                        cand_probs = step_out[3]
                        next_widened = step_out[4]
                        cur_offset = step_out[5]
                        cur_mtp_caches = list(step_out[6:])
                        step_out = None
                        step_preds.append(next_tok)
                        step_locals.append(cand_local)
                        step_vals.append(cand_vals)
                        step_probs.append(cand_probs)
                        step_hiddens.append(next_widened)
                        if d + 1 < depth:
                            cur_widened = next_widened
                            cur_token = next_tok.reshape(1, 1)
                            mx.eval(
                                cur_widened,
                                cur_token,
                                cur_offset,
                                cand_local,
                                cand_vals,
                                cand_probs,
                                *cur_mtp_caches,
                            )

                pred_ids = (
                    step_preds[0]
                    if depth == 1
                    else mx.concatenate(step_preds, axis=0)
                )
                verify_ids = mx.concatenate(
                    [primary_tok_1x1.astype(mx.int32), pred_ids.reshape(1, depth).astype(mx.int32)],
                    axis=1,
                )
                if mode == "greedy":
                    stage1_outputs = [pred_ids, *step_hiddens, *cur_mtp_caches]
                else:
                    cand_locals_out = (
                        step_locals[0].reshape(1, self._draft._top_k)
                        if depth == 1
                        else mx.stack(step_locals, axis=0)
                    )
                    cand_vals_out = (
                        step_vals[0].reshape(1, self._draft._top_k)
                        if depth == 1
                        else mx.stack(step_vals, axis=0)
                    )
                    cand_probs_out = (
                        step_probs[0].reshape(1, self._draft._top_k)
                        if depth == 1
                        else mx.stack(step_probs, axis=0)
                    )
                    stage1_outputs = [
                        pred_ids,
                        cand_locals_out,
                        cand_vals_out,
                        cand_probs_out,
                        *step_hiddens,
                        *cur_mtp_caches,
                    ]
                # Finalize Stage 1 before Stage 2 starts so MLX releases Stage 1
                # command-encoder temporaries and donates both cache banks cleanly.
                # During ReplaySite recording all launches merge into ONE Metal CB.
                mx.eval(verify_ids, *stage1_outputs)
                cur_mtp_caches.clear()
                cur_widened = None
                cur_token = None
                cur_offset = None

                # ---------------- Stage 2: Fixed-M4 target verify ----------------
                compiled_aux: mx.array | None = None
                if aux_mode == "dummy":
                    compiled_aux = static_aux_arr
                elif aux_mode == "in_graph_ple":
                    assert ple_aux_fn is not None
                    ngram_leaf_idx = int(verify_plan["ple_ngram_leaf_idx"])
                    compiled_aux = ple_aux_fn(verify_ids, target_state_in[ngram_leaf_idx])
                    mx.eval(compiled_aux)

                verify_args = [verify_ids]
                if compiled_aux is not None:
                    verify_args.append(compiled_aux)
                if has_target_rope and rd_arr is not None:
                    verify_args.append(rd_arr)
                if deferred_gdn_active:
                    assert deferred_keep_in is not None
                    verify_args.append(deferred_keep_in)
                verify_args.extend(target_state_in)
                target_state_in.clear()
                if deferred_gdn_active:
                    verify_args.extend(deferred_prev_in)
                    deferred_prev_in.clear()

                compiled_verify_bank._bind_program(verify_host)
                decode_scope = (
                    decode_trunk_scope_factory()
                    if decode_trunk_scope_factory is not None
                    else contextlib.nullcontext()
                )
                capture_scope = (
                    self.rt.model.verify_capture_scope()
                    if family_capture_commit_active
                    else contextlib.nullcontext()
                )
                with (
                    decode_scope,
                    model_forward_kind("target_verify"),
                    exact_verify(bool(exact)),
                    row_stable_verify(bool(exact)),
                    capture_scope,
                    compiled_dispatch((id(verify_fn), (1, width))),
                ):
                    verify_outputs = verify_fn(*verify_args)
                verify_args.clear()

                outputs = [*stage1_outputs, *verify_outputs]
            except Exception as exc:  # noqa: BLE001 - restore caches and fall back cleanly
                if len(cur_mtp_caches) == 4 * num_mtp_layers:
                    mtp_restore = cur_mtp_caches
                elif len(step_args) >= 3 + 4 * num_mtp_layers:
                    mtp_restore = step_args[3 : 3 + 4 * num_mtp_layers]
                elif len(adv_args) >= 3 + 4 * num_mtp_layers:
                    mtp_restore = adv_args[3 : 3 + 4 * num_mtp_layers]
                else:
                    mtp_restore = ()

                t_state_len = int(verify_plan["state_leaves"])
                if len(target_state_in) == t_state_len:
                    target_restore = target_state_in
                else:
                    v_state_offset = (
                        1
                        + (1 if aux_mode != "none" else 0)
                        + (1 if has_target_rope else 0)
                        + (1 if deferred_gdn_active else 0)
                    )
                    if len(verify_args) >= v_state_offset + t_state_len:
                        target_restore = verify_args[
                            v_state_offset : v_state_offset + t_state_len
                        ]
                    else:
                        target_restore = ()

                _restore_banks_on_error(mtp_restore, target_restore)
                if ticket is not None:
                    ticket.abandon("trace_failed", repr(exc)[:200])
                self._broken = f"trace_failed:{type(exc).__name__}"
                print(
                    f"[mtplx] qwen4 round program off for this process: {exc!r}"[:300],
                    flush=True,
                )
                return _decline(self._broken)

        if ticket is not None:
            ticket.finish(outputs)
        if not native_used and (ticket is None or ticket.kind == "fallback"):
            mx.eval(*outputs)

        # 8. Install updated MTP cache leaves & target verify state.
        new_mtp_offset = base_mtp_offset + total_mtp_rows
        for li, entry in enumerate(mtp_cache):
            out_base = first_mtp_cache_out + 4 * li
            entry.kv.keys = outputs[out_base]
            entry.kv.values = outputs[out_base + 1]
            entry.raw_keys = outputs[out_base + 2]
            entry.pooled = outputs[out_base + 3]
            entry.kv.offset = new_mtp_offset
            entry.pooled_len = new_mtp_offset // mtp_ratios[li]
            entry.pooled_f32_t = None

        verify_outputs_slice = outputs[first_verify_out:]
        verify_logits, verify_hidden = compiled_verify_bank.commit_fixed_m4_round_verify(
            verify_plan,
            target_cache,
            verify_outputs_slice,
            native_used=native_used,
        )

        # Update process counters.
        _REPORT["rounds"] += 1
        _REPORT["modes"][mode] = _REPORT["modes"].get(mode, 0) + 1
        _REPORT["depths"][depth] = _REPORT["depths"].get(depth, 0) + 1
        _REPORT["widths"][width] = _REPORT["widths"].get(width, 0) + 1
        if vision_active:
            _REPORT["vision_rounds"] += 1
        if adv_rows > 0:
            _REPORT["fused_advances"] += 1
            _REPORT["advance_rows"] += adv_rows
        if native_used:
            _REPORT["native_rounds"] += 1
        else:
            _REPORT["compiled_rounds"] += 1

        if mode == "greedy":
            predicted_ids = [
                int(x)
                for x in np.asarray(outputs[0], dtype=np.int64).reshape(-1).tolist()
            ]
            hiddens = list(outputs[1 : 1 + depth])
            return Qwen4RoundResult(
                draft_tokens=list(predicted_ids),
                draft_distributions=[None] * depth,
                draft_hiddens=hiddens,
                predicted_ids=predicted_ids,
                verify_logits=verify_logits,
                verify_hidden=verify_hidden,
                native_used=native_used,
                advanced_rows=adv_rows,
                cut_at=None,
                verified=True,
            )

        # 9. Sampled mode: host float64 draft confirmation & rollback on CDF cut.
        assert self._draft._verify_plan is not None and uniforms_host is not None
        predicted_ids = [
            int(x) for x in np.asarray(outputs[0], dtype=np.int64).reshape(-1).tolist()
        ]
        cand_locals_np = np.asarray(outputs[1], dtype=np.int64)
        cand_vals_np = np.asarray(outputs[2], dtype=np.float32)
        cand_probs_np = np.asarray(outputs[3], dtype=np.float64)
        step_hiddens = list(outputs[4 : 4 + depth])

        tokens: list[int] = []
        distributions: list[SparseDistribution | None] = []
        hiddens: list[mx.array] = []
        cut_at: int | None = None

        for d in range(depth):
            dist = _device_chain.host_distribution(
                self._draft._verify_plan,
                cand_locals_np[d],
                cand_vals_np[d],
                cand_probs_np[d],
            )
            if dist is None:
                for entry in mtp_cache:
                    entry.trim(depth)
                    mx.eval(entry.raw_keys, entry.pooled)
                compiled_verify_bank.rollback_fixed_m4_round_verify(
                    verify_plan,
                    target_cache,
                    saved_qsa_offsets=saved_qsa_offsets,
                    saved_gdn_leaves=saved_gdn_leaves,
                )
                raise ValueError("non-finite draft logits in Qwen4RoundProgram")
            host_tok = _device_chain.host_pick(dist, uniforms_host[d])
            tokens.append(int(host_tok))
            distributions.append(dist)
            hiddens.append(step_hiddens[d])
            if int(host_tok) != predicted_ids[d]:
                cut_at = d
                trim_rows = depth - (d + 1)
                if trim_rows > 0:
                    for entry in mtp_cache:
                        entry.trim(trim_rows)
                        mx.eval(entry.raw_keys, entry.pooled)
                compiled_verify_bank.rollback_fixed_m4_round_verify(
                    verify_plan,
                    target_cache,
                    saved_qsa_offsets=saved_qsa_offsets,
                    saved_gdn_leaves=saved_gdn_leaves,
                )
                _REPORT["cuts"] += 1
                break

        if cut_at is not None:
            return Qwen4RoundResult(
                draft_tokens=tokens,
                draft_distributions=distributions,
                draft_hiddens=hiddens,
                predicted_ids=predicted_ids,
                verify_logits=None,
                verify_hidden=None,
                native_used=native_used,
                advanced_rows=adv_rows,
                cut_at=cut_at,
                verified=False,
            )

        return Qwen4RoundResult(
            draft_tokens=tokens,
            draft_distributions=distributions,
            draft_hiddens=hiddens,
            predicted_ids=predicted_ids,
            verify_logits=verify_logits,
            verify_hidden=verify_hidden,
            native_used=native_used,
            advanced_rows=adv_rows,
            cut_at=None,
            verified=True,
        )


def for_request(
    rt: Any,
    *,
    depth: int,
    draft_sampler: SamplerConfig | None,
    chain_plan: Any | None = None,
    why_not: dict[str, Any] | None = None,
) -> Qwen4RoundProgram | None:
    """Return a cached ``Qwen4RoundProgram`` for a request, or ``None`` if declined."""

    def refuse(reason: str) -> None:
        if why_not is not None:
            why_not["reason"] = reason
        _decline(reason)
        return None

    if not enabled():
        return refuse("switched_off")
    if int(depth) < 1 or int(depth) > 15:
        return refuse("invalid_depth")
    cached = getattr(rt, _PROGRAMS_ATTRIBUTE, None)
    if cached is None:
        cached = OrderedDict()
        object.__setattr__(rt, _PROGRAMS_ATTRIBUTE, cached)
    temp = 0.0 if draft_sampler is None else float(draft_sampler.temperature)
    top_k = 0 if draft_sampler is None else int(draft_sampler.top_k)
    top_p = 1.0 if draft_sampler is None else float(draft_sampler.top_p)
    key = (
        int(depth),
        round(temp, 8),
        top_k,
        round(top_p, 8),
        _draft_prog._chain_plan_cache_key(chain_plan),
    )
    program = cached.get(key)
    if program is None:
        program = Qwen4RoundProgram(
            rt,
            depth=int(depth),
            sampler=draft_sampler,
            chain_plan=chain_plan,
        )
        if program._ineligible_reason:
            return refuse(program._ineligible_reason)
        cached[key] = program
        if isinstance(cached, OrderedDict):
            cached.move_to_end(key)
            while len(cached) > _PROGRAMS_MAX:
                cached.popitem(last=False)
        elif len(cached) > _PROGRAMS_MAX:
            cached.pop(next(iter(cached)), None)
    elif isinstance(cached, OrderedDict):
        cached.move_to_end(key)
    if why_not is not None:
        why_not["reason"] = "admitted"
    return program


__all__ = [
    "MAX_ADVANCE_ROWS",
    "NATIVE_SWITCH",
    "Qwen4RoundProgram",
    "Qwen4RoundResult",
    "ROUND_SITE",
    "SWITCH",
    "enabled",
    "for_request",
    "native_enabled",
    "report",
    "reset_report",
    "round_site",
]
