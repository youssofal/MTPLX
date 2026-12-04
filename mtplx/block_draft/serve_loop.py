"""Production block-drafter serving loop for MTPLX.

Provides:
- ``resolve_block_drafter_path``: auto-discovery via ``MTPLX_BLOCK_DRAFTER`` or
  ``<model_path>/block_drafter/``.
- ``load_or_cached_block_drafter``: target-validated, Q4-default cached loader
  returning a :class:`FastBlockDrafterRuntime`.
- ``BlockDraftTargetAdapter``: unified prefill + compiled/native multi-width
  target verify with tap extraction for both widened hyper-connection hybrids
  (``hc_count > 1``) and dense/MoE hybrid trunks (``hc_count == 1``), with full
  vision splice / M-RoPE ``rope_delta`` support and zero-leak S-Mode wiring.
- ``generate_block_draft``: production generation entry point returning tokens
  and full per-round latency / acceptance / native-replay telemetry.
"""

from __future__ import annotations

import contextlib
import inspect
import os
import time
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ..attention_context import (
    attention_phase,
    compiled_dispatch,
    exact_verify,
    exact_verify_required,
    model_forward_kind,
    row_stable_verify,
    row_stable_verify_required,
)
from ..cache_state import snapshot_untrimmable_cache_lazy
from ..compile_state import compiled_step_body
from ..engine import sites as _engine_sites
from ..engine.site import ReplaySite, StateWindow, load_early, private_copy
from ..fast_sampling import (
    GREEDY_STEP_READ_PLAN,
    sparse_distributions_from_step_read,
    step_read,
    step_read_plan,
)
from ..gdn_capture import commit_captured_prefix, forward_with_gdn_capture
from ..graphbank import (
    TensorOffsetKVCache,
    TensorOffsetQSACache,
    promote_kv_cache_offsets,
)
from ..rope_origin import as_rope_delta, stamp_rope_delta
from ..sampling import (
    NonFiniteLogitsError,
    SamplerConfig,
    SparseDistribution,
    distribution_from_logits,
    non_finite_logits_error,
)
from .chain import ChainOutcome, Sampler, accept_chain, draft_chain, target_rows
from .model import TargetHead, load_block_drafter
from .probe import reduce_widened_tap
from .quantize import resolve_quant_bits
from .runtime import FastBlockDrafterRuntime

BLOCK_DRAFTER_ENV = "MTPLX_BLOCK_DRAFTER"
DEFAULT_BLOCK_DRAFTER_SUBDIR = "block_drafter"
VERIFY_SITE = "block_draft.verify"
ROUND_SITE = "block_draft.round"
VERIFY_NATIVE_SWITCH = "MTPLX_BLOCK_DRAFTER_VERIFY_NATIVE"
VERIFY_COMPILED_SWITCH = "MTPLX_BLOCK_DRAFTER_VERIFY_COMPILED"
PREFILL_CHUNK = 2048

_DISABLED_VALUES = frozenset({"0", "off", "false", "no", "none", "disabled"})
_AUTO_VALUES = frozenset({"", "1", "on", "true", "yes", "auto"})
_CACHE_ATTR = "_mtplx_block_drafter_cache"
_VERIFY_SITE_ATTR = "_mtplx_block_draft_verify_site"
_ROUND_SITE_ATTR = "_mtplx_block_draft_round_sites"
_COMPILED_CACHE_ATTR = "_mtplx_block_draft_compiled_programs"
_ROUND_PROGRAMS_ATTR = "_mtplx_block_draft_round_programs"
_DRAFT_LM_HEAD_Q4_ATTR = "_mtplx_block_draft_lm_head_q4"
_COMPACT_HEAD_ENV = "MTPLX_BLOCK_DRAFTER_COMPACT_HEAD"
_DRAFT_HEAD_BITS_ENV = "MTPLX_BLOCK_DRAFTER_DRAFT_HEAD_BITS"
_FUSED_ROUND_ENV = "MTPLX_BLOCK_DRAFTER_FUSED_ROUND"
_AUTO_COMPACT_MIN_VOCAB = 65536
_QSA_CAPACITY_BUCKET = 2048
_GDN_ROW_NAMES = ("qkv", "q", "k", "v", "a", "b")
_PLE_ROW_NAMES = ("ple_hidden", "ple_ids")


class _QuantizedDraftTargetHead(TargetHead):
    """TargetHead borrowing a full-vocab 4-bit draft-only LM head copy.

    Target verify keeps the untouched original LM head; only drafter proposal
    scoring uses the faster full-vocab 4-bit projection (preserving 100%
    target vocabulary coverage and Class A/B lossless target exactness).
    """

    def __init__(self, text_model: Any, draft_lm_head: Any) -> None:
        super().__init__(text_model)
        self._draft_lm_head = draft_lm_head

    def logits(self, rows: mx.array) -> mx.array:
        head = self._draft_lm_head
        if (
            getattr(head, "bits", 0) == 4
            and hasattr(head, "weight")
            and hasattr(head, "scales")
            and hasattr(head, "biases")
        ):
            from ..kernels.nax_verify_qmm import nax_q4_matmul, nax_q4_supported

            gs = int(getattr(head, "group_size", 64) or 64)
            if nax_q4_supported(
                rows,
                head.weight,
                head.scales,
                head.biases,
                group_size=gs,
                bits=4,
                mode=str(getattr(head, "mode", "affine") or "affine"),
            ):
                return nax_q4_matmul(
                    rows, head.weight, head.scales, head.biases, group_size=gs
                )
        return head(rows)

    def pinned_arrays(self) -> list[mx.array]:
        arrays = super().pinned_arrays()
        seen = {id(a) for a in arrays}
        for attr in ("weight", "scales", "biases", "bias"):
            val = getattr(self._draft_lm_head, attr, None)
            if isinstance(val, mx.array) and id(val) not in seen:
                seen.add(id(val))
                arrays.append(val)
        return arrays


def _get_or_build_q4_draft_lm_head(rt: Any, text_model: Any) -> Any | None:
    """Build & cache a 4-bit g64 full-vocab copy of ``lm_head`` for drafter scoring."""

    cached = getattr(rt, _DRAFT_LM_HEAD_Q4_ATTR, None)
    if cached is not None:
        return cached
    tied = bool(getattr(getattr(text_model, "args", None), "tie_word_embeddings", False))
    if tied:
        return None
    lm = getattr(text_model, "lm_head", None)
    if lm is None or not hasattr(lm, "weight") or not hasattr(lm, "scales"):
        return None
    bits = int(getattr(lm, "bits", 0) or 0)
    gs = int(getattr(lm, "group_size", 0) or 0)
    mode = str(getattr(lm, "mode", "affine") or "affine").lower()
    if bits < 8 or gs not in (32, 64) or mode != "affine":
        return None
    w = lm.weight
    if not isinstance(w, mx.array) or w.ndim != 2 or int(w.shape[0]) < 65536:
        return None
    import mlx.nn as nn

    dense = mx.dequantize(
        w,
        lm.scales,
        getattr(lm, "biases", None),
        group_size=gs,
        bits=bits,
        mode=mode,
    )
    q_w, q_s, q_b = mx.quantize(dense, group_size=64, bits=4, mode="affine")
    mx.eval(q_w, q_s, q_b)
    del dense
    in_dims = int(q_w.shape[1]) * 8
    out_dims = int(q_w.shape[0])
    head_q4 = nn.QuantizedLinear(in_dims, out_dims, bias=False, group_size=64, bits=4, mode="affine")
    head_q4.weight = q_w
    head_q4.scales = q_s
    head_q4.biases = q_b
    head_q4.freeze()
    try:
        object.__setattr__(rt, _DRAFT_LM_HEAD_Q4_ATTR, head_q4)
    except Exception:
        setattr(rt, _DRAFT_LM_HEAD_Q4_ATTR, head_q4)
    return head_q4


def _site_has_live_program(site: ReplaySite | None, geometry: Any) -> bool:
    """True when ``site`` already holds a sealed live native program for ``geometry``."""

    if site is None:
        return False
    entries = getattr(site, "_entries", None)
    if not isinstance(entries, dict):
        return False
    entry = entries.get(geometry)
    return bool(
        entry is not None
        and getattr(entry, "state", None) == "live"
        and getattr(entry, "program", None) is not None
    )


def _env_flag(name: str, *, default: bool = True) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw not in _DISABLED_VALUES


def _text_model_of(rt: Any) -> Any:
    model = getattr(rt, "model", rt)
    return getattr(model, "language_model", model)


def _to_sampler(sampler: Sampler | SamplerConfig) -> Sampler:
    if isinstance(sampler, Sampler):
        return sampler
    return Sampler(
        temperature=float(sampler.temperature),
        top_p=float(sampler.top_p),
        top_k=int(sampler.top_k),
    )


def _to_sampler_config(sampler: Sampler | SamplerConfig) -> SamplerConfig:
    if isinstance(sampler, SamplerConfig):
        return sampler
    return SamplerConfig(
        temperature=float(sampler.temperature),
        top_p=float(sampler.top_p),
        top_k=int(sampler.top_k),
    )


def resolve_block_drafter_path(
    model_path: str | Path,
    *,
    env_override: str | None = None,
) -> Path | None:
    """Resolve a block drafter checkpoint directory for ``model_path``, or ``None``.

    Checks ``env_override`` (or ``MTPLX_BLOCK_DRAFTER`` env var) first:
    - ``"0"`` / ``"off"`` / ``"false"`` / ``"no"`` / ``"none"`` disables cleanly.
    - An explicit directory (or ``config.json`` path) is validated for existence.
    - Empty or ``"1"`` / ``"auto"`` checks ``<model_path>/block_drafter/``.
    Returns ``None`` cleanly whenever disabled or absent.
    """

    raw = env_override if env_override is not None else os.environ.get(BLOCK_DRAFTER_ENV)
    if raw is not None:
        val = str(raw).strip()
        low = val.lower()
        if low in _DISABLED_VALUES:
            return None
        if low not in _AUTO_VALUES:
            candidate = Path(val).expanduser()
            if not candidate.exists() and not candidate.is_absolute():
                rel = Path(model_path).expanduser() / val
                if rel.exists():
                    candidate = rel
            if candidate.is_file() and candidate.name == "config.json":
                return candidate.parent.resolve()
            if candidate.is_dir() and (candidate / "config.json").is_file():
                return candidate.resolve()
            return None

    default_dir = Path(model_path).expanduser() / DEFAULT_BLOCK_DRAFTER_SUBDIR
    if default_dir.is_dir() and (default_dir / "config.json").is_file():
        return default_dir.resolve()
    return None


def load_or_cached_block_drafter(
    rt: Any,
    path: str | Path,
    *,
    quant_bits: int | None = None,
    quant_group_size: int = 64,
    quantize_selector: bool = False,
    use_compact_head: bool | None = None,
) -> FastBlockDrafterRuntime:
    """Load (or return cached) :class:`FastBlockDrafterRuntime` validated against ``rt``.

    Defaults to 8-bit on widened hyper-connection trunks and 4-bit elsewhere
    unless ``quant_bits`` or ``MTPLX_BLOCK_DRAFTER_BITS`` overrides (``0``/``16``
    keeps high precision). Keeps full-vocabulary drafter scoring by default so
    partial-vocab MTP heads never truncate acceptance, and automatically uses a
    full-vocabulary 4-bit draft-only LM head copy when the target LM head is
    8-bit+ with >= 131K rows (100% lossless target verify).
    """

    resolved = Path(path).expanduser().resolve()
    effective_bits = resolve_quant_bits(
        quant_bits,
        default_bits=4,
        respect_env=True,
    )
    text_model = _text_model_of(rt)
    auto_compact_ok = False
    cand_head_probe = getattr(text_model, "_mtplx_frspec_draft_head", None)
    cand_ids_probe = getattr(text_model, "_mtplx_frspec_ids", None)
    if cand_head_probe is not None and isinstance(cand_ids_probe, mx.array):
        inner_probe = getattr(cand_head_probe, "head", cand_head_probe)
        probe_n = int(cand_ids_probe.shape[0])
        probe_w = getattr(inner_probe, "weight", None)
        probe_rows = (
            int(probe_w.shape[0])
            if isinstance(probe_w, mx.array) and probe_w.ndim >= 1
            else None
        )
        probe_bits = int(getattr(inner_probe, "bits", 0) or 0)
        if (
            probe_n >= _AUTO_COMPACT_MIN_VOCAB
            and probe_rows == probe_n
            and probe_bits == 4
        ):
            auto_compact_ok = True
    if use_compact_head is None:
        compact_flag = _env_flag(_COMPACT_HEAD_ENV, default=auto_compact_ok)
    else:
        compact_flag = bool(use_compact_head)
    draft_head_bits_raw = (os.environ.get(_DRAFT_HEAD_BITS_ENV) or "").strip().lower()
    use_q4_draft_head = (not compact_flag) and (draft_head_bits_raw not in _DISABLED_VALUES)
    cache_key = (
        str(resolved),
        effective_bits,
        int(quant_group_size),
        bool(quantize_selector),
        bool(compact_flag),
        bool(use_q4_draft_head),
    )
    cache: dict[tuple[Any, ...], FastBlockDrafterRuntime] | None = getattr(rt, _CACHE_ATTR, None)
    if isinstance(cache, dict) and cache_key in cache:
        return cache[cache_key]

    drafter = load_block_drafter(
        resolved,
        quant_bits=0 if effective_bits is None else effective_bits,
        quant_group_size=quant_group_size,
        quantize_selector=quantize_selector,
    )
    draft_q4_lm = _get_or_build_q4_draft_lm_head(rt, text_model) if use_q4_draft_head else None
    head: TargetHead = (
        _QuantizedDraftTargetHead(text_model, draft_q4_lm)
        if draft_q4_lm is not None
        else TargetHead(text_model)
    )
    inner = text_model.model
    args = getattr(text_model, "args", None)
    hidden_size = int(
        getattr(args, "hidden_size", 0)
        or head.embed(mx.array([[0]], dtype=mx.int32)).shape[-1]
    )
    num_layers = len(inner.layers)
    vocab_size = int(
        getattr(args, "vocab_size", 0) or inner.embed_tokens.weight.shape[0]
    )
    drafter.spec.check_target(
        hidden_size=hidden_size,
        num_layers=num_layers,
        vocab_size=vocab_size,
    )

    compact_head = None
    compact_ids = None
    if compact_flag:
        cand_head = getattr(text_model, "_mtplx_frspec_draft_head", None)
        cand_ids = getattr(text_model, "_mtplx_frspec_ids", None)
        if cand_head is not None and isinstance(cand_ids, mx.array):
            # ``_mtplx_frspec_draft_head`` is a full-vocab wrapper whose ``.head``
            # attribute holds the actual N-row compact projection matching
            # ``_mtplx_frspec_ids`` (length N). Unwrap and verify output width
            # so ``compact_ids[local_ids]`` can never read out of bounds.
            inner_head = getattr(cand_head, "head", cand_head)
            n_ids = int(cand_ids.shape[0])
            head_weight = getattr(inner_head, "weight", None)
            head_out_rows = (
                int(head_weight.shape[0])
                if isinstance(head_weight, mx.array) and head_weight.ndim >= 1
                else None
            )
            if (
                n_ids >= max(1, int(drafter.spec.candidates))
                and head_out_rows == n_ids
            ):
                compact_head = inner_head
                compact_ids = cand_ids

    drafter_rt = FastBlockDrafterRuntime(
        drafter,
        head,
        compact_head=compact_head,
        compact_ids=compact_ids,
    )
    if not isinstance(cache, dict):
        cache = {}
        try:
            object.__setattr__(rt, _CACHE_ATTR, cache)
        except Exception:
            setattr(rt, _CACHE_ATTR, cache)
    cache[cache_key] = drafter_rt
    return drafter_rt


# ---------------------------------------------------------------------------
# Vision & S-Mode context helpers (Law 1 & Law 2 zero-leak)
# ---------------------------------------------------------------------------


def _vision_rope_scope_and_delta(
    vision_splice: Any | None,
) -> tuple[Callable[[], Any], int | None]:
    """Return ``(scope_factory, rope_delta)`` for a vision or text request."""

    if vision_splice is None:
        return contextlib.nullcontext, None
    if getattr(vision_splice, "dense_mrope", None) is not None:
        from ..dense_mrope import dense_mrope_scope, state_of

        state = state_of(vision_splice)
        if state is not None:
            return (lambda s=state: dense_mrope_scope(s)), int(state.delta)
    from ..vision.splice import mrope_rope_state

    mrope = mrope_rope_state(vision_splice)
    if mrope is not None:
        from ..attention_context import vision_rope

        table, delta = mrope
        if table is not None and not isinstance(table, mx.array):
            table = mx.array(table, dtype=mx.int32)
        return (lambda t=table, d=int(delta): vision_rope(t, d)), int(delta)
    return contextlib.nullcontext, None


def _smode_scope(smode_session: Any | None, method_name: str):
    if smode_session is None:
        return contextlib.nullcontext()
    fn = getattr(smode_session, method_name, None)
    if callable(fn):
        return fn()
    return contextlib.nullcontext()


def _smode_tag(smode_session: Any | None) -> str:
    if smode_session is None:
        return "lossless"
    profile = getattr(smode_session, "profile", None)
    digest = getattr(profile, "profile_digest", None)
    if digest:
        return f"smode:{digest}"
    mode = getattr(smode_session, "compute_mode", None)
    return f"smode:{getattr(mode, 'wire_name', mode)}"


def _exactness_class(sampler: Sampler, smode_session: Any | None) -> str:
    if smode_session is not None:
        mode = getattr(smode_session, "compute_mode", None)
        wire = str(getattr(mode, "wire_name", mode or "smode_std")).strip().lower()
        return wire if wire else "smode_std"
    return "class_a_greedy" if sampler.greedy else "class_b_exact"


# ---------------------------------------------------------------------------
# Verify ReplaySite & model-family helpers
# ---------------------------------------------------------------------------


def _verify_pins(rt: Any, is_widened: bool) -> list[mx.array]:
    arrays: list[mx.array] = []
    seen: set[int] = set()
    for arr in _engine_sites.model_arrays(rt):
        if isinstance(arr, mx.array) and id(arr) not in seen:
            seen.add(id(arr))
            arrays.append(arr)
    if is_widened:
        try:
            from ..kernels import hc_verify_read

            sig_table = hc_verify_read._STATE.get("sigmoid")
            if isinstance(sig_table, mx.array) and id(sig_table) not in seen:
                seen.add(id(sig_table))
                arrays.append(sig_table)
        except Exception:
            pass
    else:
        try:
            from ..engine.sites_qwen35 import dense_lookup_tables

            model = getattr(rt, "model", rt)
            for arr in dense_lookup_tables(model):
                if isinstance(arr, mx.array) and id(arr) not in seen:
                    seen.add(id(arr))
                    arrays.append(arr)
        except Exception:
            pass
    return arrays


def _verify_live_pins_for(owner: Any) -> list[mx.array]:
    out = list(_engine_sites.persistent_operands())
    if owner is not None:
        model = getattr(owner, "model", None)
        if model is not None and hasattr(model, "named_modules"):
            seen = {id(a) for a in out}
            for _mname, sub in model.named_modules():
                for attr in (
                    "_q4_verify_pack",
                    "_mtplx_smode_q4_pack",
                    "_mtplx_smode_q4_gu_pack",
                    "_mtplx_smode_q4_down_pack",
                ):
                    pack = getattr(sub, attr, None)
                    if isinstance(pack, (tuple, list)):
                        for val in pack:
                            if isinstance(val, mx.array) and id(val) not in seen:
                                seen.add(id(val))
                                out.append(val)
    return out


def _verify_site(rt: Any, *, is_widened: bool) -> ReplaySite:
    site = getattr(rt, _VERIFY_SITE_ATTR, None)
    if site is not None:
        return site
    load_early()
    try:
        ref = weakref.ref(rt)
        get_rt = ref
    except TypeError:
        def get_rt(_owner=rt):
            return _owner

    def output_name(index: int) -> str:
        if index == 0:
            return "logits"
        if index == 1:
            return "taps"
        return f"block_draft_verify_out[{index}]"

    site = ReplaySite(
        VERIFY_SITE,
        output_names=output_name,
        settle_copies=True,
    )
    site.pin_from(lambda: _verify_pins(get_rt(), is_widened) if get_rt() is not None else [])
    site.pin_before_each_recording(lambda: _verify_live_pins_for(get_rt()))
    try:
        object.__setattr__(rt, _VERIFY_SITE_ATTR, site)
    except Exception:
        setattr(rt, _VERIFY_SITE_ATTR, site)
    _engine_sites.SITES.add(site)
    return site


def _round_site(
    rt: Any,
    drafter_rt: FastBlockDrafterRuntime,
    *,
    is_widened: bool,
) -> ReplaySite:
    sites = getattr(rt, _ROUND_SITE_ATTR, None)
    if not isinstance(sites, dict):
        sites = {}
        try:
            object.__setattr__(rt, _ROUND_SITE_ATTR, sites)
        except Exception:
            setattr(rt, _ROUND_SITE_ATTR, sites)
    key = id(drafter_rt)
    existing = sites.get(key)
    if existing is not None:
        return existing
    load_early()
    try:
        get_rt = weakref.ref(rt)
    except TypeError:
        def get_rt(_owner=rt):
            return _owner
    try:
        get_dr = weakref.ref(drafter_rt)
    except TypeError:
        def get_dr(_owner=drafter_rt):
            return _owner

    def output_name(index: int) -> str:
        if index == 0:
            return "block_ids"
        if index == 1:
            return "greedy_ids"
        if index == 2:
            return "greedy_bad"
        if index == 3:
            return "taps"
        return f"block_draft_round_out[{index}]"

    def pins() -> list[mx.array]:
        owner = get_rt()
        dr = get_dr()
        out: list[mx.array] = []
        seen: set[int] = set()
        if owner is not None:
            for arr in _verify_pins(owner, is_widened):
                if isinstance(arr, mx.array) and id(arr) not in seen:
                    seen.add(id(arr))
                    out.append(arr)
        if dr is not None:
            for arr in dr.pinned_arrays():
                if isinstance(arr, mx.array) and id(arr) not in seen:
                    seen.add(id(arr))
                    out.append(arr)
        return out

    def live_pins() -> list[mx.array]:
        owner = get_rt()
        dr = get_dr()
        out: list[mx.array] = []
        seen: set[int] = set()
        for arr in _verify_live_pins_for(owner):
            if isinstance(arr, mx.array) and id(arr) not in seen:
                seen.add(id(arr))
                out.append(arr)
        if dr is not None:
            for arr in dr.live_pinned_arrays():
                if isinstance(arr, mx.array) and id(arr) not in seen:
                    seen.add(id(arr))
                    out.append(arr)
        return out

    site = ReplaySite(
        ROUND_SITE,
        output_names=output_name,
        split=0,
        settle_copies=True,
    )
    site.pin_from(pins)
    site.pin_before_each_recording(live_pins)
    sites[key] = site
    _engine_sites.SITES.add(site)
    return site


def _make_prefill_cache(rt: Any, text_model: Any, prompt_tokens: int) -> list[Any]:
    make_cache = getattr(rt, "make_cache", None)
    if callable(make_cache):
        prev = os.environ.get("MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS")
        os.environ["MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS"] = str(int(prompt_tokens))
        try:
            try:
                from .. import generation

                return generation._make_target_prefill_cache(rt)
            except Exception:
                return make_cache()
        finally:
            if prev is None:
                os.environ.pop("MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS", None)
            else:
                os.environ["MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS"] = prev
    return text_model.make_cache()


def _forward_prefill_chunk(
    text_model: Any,
    chunk_ids: mx.array,
    cache: list[Any],
    *,
    input_embeddings: mx.array | None,
    emit_logits: bool,
    logits_keep: int,
    taps: dict[int, Any] | None,
) -> mx.array | None:
    """Run one prefill chunk capturing ``taps`` on both patched and unpatched trunks."""

    try:
        params = inspect.signature(text_model.__call__).parameters
    except Exception:
        params = {}

    if "taps" in params:
        kwargs: dict[str, Any] = {"cache": cache, "taps": taps}
        if input_embeddings is not None and "input_embeddings" in params:
            kwargs["input_embeddings"] = input_embeddings
        if "emit_logits" in params:
            kwargs["emit_logits"] = bool(emit_logits)
        if "logits_keep" in params:
            kwargs["logits_keep"] = int(logits_keep)
        return text_model(chunk_ids, **kwargs)

    # Unpatched mlx-lm hybrid trunk: run the layer loop directly so taps are captured.
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask

    inner = text_model.model
    h = input_embeddings if input_embeddings is not None else inner.embed_tokens(chunk_ids)
    fa_mask = create_attention_mask(h, cache[inner.fa_idx])
    ssm_mask = create_ssm_mask(h, cache[inner.ssm_idx])
    for layer_idx, (layer, layer_cache) in enumerate(zip(inner.layers, cache)):
        mask = ssm_mask if layer.is_linear else fa_mask
        h = layer(h, mask=mask, cache=layer_cache)
        if taps is not None and layer_idx in taps:
            taps[layer_idx] = h
    if not emit_logits:
        return None
    post = inner.norm(h)
    if logits_keep > 0:
        post = post[:, -int(logits_keep) :, :]
    tied = bool(getattr(getattr(text_model, "args", None), "tie_word_embeddings", False))
    return inner.embed_tokens.as_linear(post) if tied else text_model.lm_head(post)


def _needs_qwen4_sidecar_aux(text_model: Any) -> bool:
    inner = text_model.model
    stage_idx = getattr(inner, "_ple_stage_idx", None)
    if stage_idx is None:
        return False
    ple = getattr(inner.layers[int(stage_idx)], "ple", None)
    if ple is None:
        return False
    emb = getattr(ple, "ple_embedding", None)
    if emb is None:
        return False
    if getattr(emb, "_gpu_ple_table", None) is not None:
        return False
    ngram_emb = getattr(emb, "ngram_embedding", None)
    return getattr(ngram_emb, "_sidecar", None) is not None


def _prepare_qwen4_ple_aux(text_model: Any, input_ids: mx.array, cache: list[Any]) -> mx.array:
    inner = text_model.model
    layer_index = int(inner._ple_stage_idx)
    ple = inner.layers[layer_index].ple
    entry = cache[layer_index]
    previous = entry[ple.NGRAM_IDX]
    embedding = ple.ple_embedding._graph_path(
        input_ids,
        None,
        ple.NGRAM_IDX,
        prev=previous,
    )
    mx.eval(embedding)
    return embedding


def _split_full_attention_installed(text_model: Any) -> bool:
    inner = getattr(text_model, "model", None)
    layers = getattr(inner, "layers", None) or ()
    full_layers = [layer for layer in layers if not getattr(layer, "is_linear", False)]
    if not full_layers:
        return False
    return all(
        getattr(type(getattr(layer, "self_attn", None)), "_mtplx_split_full_attention_installed", False)
        for layer in full_layers
    )


def _qwen4_vision_compiled_admitted(
    text_model: Any,
    vision_splice: Any | None,
    prompt_ids: Sequence[int],
) -> bool:
    """True when a widened Qwen4 vision request can run on fixed ``TensorOffsetQSACache``."""

    if vision_splice is None:
        return True
    try:
        from ..models.qwen4_exp import vision_qsa_enabled

        if not vision_qsa_enabled():
            return False
    except Exception:
        return False
    inner = getattr(text_model, "model", None)
    layers = getattr(inner, "layers", None) or ()
    qsa_layers = [layer for layer in layers if not getattr(layer, "is_linear", False)]
    if not qsa_layers or any(
        getattr(getattr(layer, "self_attn", None), "_mrope_axes", None) is None
        for layer in qsa_layers
    ):
        return False
    ratio = int(getattr(getattr(text_model, "args", None), "indexer_compress_ratio", 0) or 0)
    if ratio <= 0:
        return False
    pad_id = int(vision_splice.image_pad_token_id)
    last_pad = next(
        (idx for idx in range(len(prompt_ids) - 1, -1, -1) if int(prompt_ids[idx]) == pad_id),
        -1,
    )
    return last_pad < (len(prompt_ids) // ratio) * ratio


def _layer_cache_leaves(entry: Any) -> tuple[str, list[mx.array]] | None:
    if isinstance(entry, TensorOffsetQSACache):
        leaves = [
            entry.kv.cache[0],
            entry.kv.cache[1],
            entry.kv.cache[2],
            entry.raw_keys,
            entry.pooled,
        ]
        if any(leaf is None for leaf in leaves):
            return None
        return "qsa", leaves
    if isinstance(entry, TensorOffsetKVCache):
        leaves = [entry.cache[0], entry.cache[1], entry.cache[2]]
        if any(leaf is None for leaf in leaves):
            return None
        return "full_attn", leaves
    # Paged tensor-offset caches or recurrent ArraysCache
    raw_cache = getattr(entry, "cache", None)
    if isinstance(raw_cache, list) and raw_cache:
        if any(leaf is None for leaf in raw_cache):
            return None
        kind = "paged_attn" if hasattr(entry, "block_size") else "recurrent"
        return kind, list(raw_cache)
    return None


def _make_shadow_cache(cache: list[Any], plan: list[tuple[int, str, int]]) -> list[Any]:
    from ..cache_state import (
        TensorOffsetQuantizedPagedKVCache,
        TensorOffsetVllmMetalPagedKVCache,
    )

    shadow: list[Any] = [None] * len(cache)
    for idx, kind, _n in plan:
        entry = cache[idx]
        if kind == "qsa":
            kv = TensorOffsetKVCache(
                entry.kv.cache[0],
                entry.kv.cache[1],
                entry.kv.cache[2],
                step=entry.kv.step,
            )
            twin = TensorOffsetQSACache(
                kv,
                entry.raw_keys,
                entry.pooled,
                compress_ratio=entry.ratio,
                rows_gather=entry.fixed_rows_gather,
                rows_gather_kv_m4=entry.rows_gather_kv_m4,
                rows_gather_enabled=entry.rows_gather_enabled,
                rows_gather_min_context=entry.rows_gather_min_context,
                fused_rows_gather_kv_m4=entry.fused_rows_gather_kv_m4,
                rope_delta=entry.rope_delta,
                capacity_bucket=entry.capacity_bucket,
                dense_bucket=entry.dense_bucket,
                dense_capacity=entry.dense_capacity,
                indexer_budget=entry.indexer_budget,
            )
        elif kind == "full_attn":
            twin = TensorOffsetKVCache(
                entry.cache[0],
                entry.cache[1],
                entry.cache[2],
                step=entry.step,
                rope_delta=entry.rope_delta,
            )
        elif kind == "paged_attn":
            if isinstance(entry, TensorOffsetQuantizedPagedKVCache):
                twin = TensorOffsetQuantizedPagedKVCache(
                    key_cache=entry.cache[0],
                    value_cache=entry.cache[1],
                    offset=entry.cache[2],
                    key_scale_cache=entry.cache[3],
                    value_scale_cache=entry.cache[4],
                    block_size=entry.block_size,
                    num_blocks=entry.num_blocks,
                    kv_quant_config=entry.kv_quant_config,
                    source_dtypes=entry.source_dtypes,
                    head_dims=entry.head_dims,
                    rope_delta=entry.rope_delta,
                )
            elif isinstance(entry, TensorOffsetVllmMetalPagedKVCache):
                twin = TensorOffsetVllmMetalPagedKVCache(
                    key_cache=entry.cache[0],
                    value_cache=entry.cache[1],
                    offset=entry.cache[2],
                    block_size=entry.block_size,
                    num_blocks=entry.num_blocks,
                    rope_delta=entry.rope_delta,
                )
            else:
                raise TypeError(f"unsupported paged cache type {type(entry).__name__}")
        else:
            twin = type(entry)(len(entry.cache))
            for slot, leaf in enumerate(entry.cache):
                twin[slot] = leaf
        shadow[idx] = twin

    try:
        from ..attention_split import link_cache_mask_group

        link_cache_mask_group(shadow)
    except Exception:
        pass
    return shadow


def _clear_shadow_refs(shadow: list[Any] | None, plan: list[tuple[int, str, int]]) -> None:
    if not shadow:
        return
    for idx, kind, n_leaves in plan:
        entry = shadow[idx]
        if entry is None:
            continue
        if kind == "qsa":
            entry.kv.cache[0] = None
            entry.kv.cache[1] = None
            entry.kv.cache[2] = None
            entry.raw_keys = None
            entry.pooled = None
        else:
            for slot in range(n_leaves):
                entry.cache[slot] = None


def _rebind_live_cache(
    cache: list[Any],
    plan: list[tuple[int, str, int]],
    state_out: Sequence[mx.array],
) -> None:
    pos = 0
    for idx, kind, n_leaves in plan:
        entry = cache[idx]
        if kind == "qsa":
            entry.kv.cache[0] = state_out[pos]
            entry.kv.cache[1] = state_out[pos + 1]
            entry.kv.cache[2] = state_out[pos + 2]
            entry.raw_keys = state_out[pos + 3]
            entry.pooled = state_out[pos + 4]
            for slot in range(len(entry.kv.rollback_state)):
                entry.kv.rollback_state[slot] = None
        elif kind in ("full_attn", "paged_attn"):
            for slot in range(n_leaves):
                entry.cache[slot] = state_out[pos + slot]
            if hasattr(entry, "rollback_state"):
                for slot in range(len(entry.rollback_state)):
                    entry.rollback_state[slot] = None
        else:
            for slot in range(n_leaves):
                entry.cache[slot] = state_out[pos + slot]
        pos += n_leaves


def _state_windows(
    plan: list[tuple[int, str, int]],
    first_input: int,
    first_output: int,
    width: int,
) -> list[StateWindow]:
    """In-place bank windows for ``ReplaySite`` first-use bit checks."""

    windows: list[StateWindow] = []
    in_pos = int(first_input)
    out_pos = int(first_output)
    for _idx, kind, n_leaves in plan:
        if kind == "qsa" and n_leaves == 5:
            offset = in_pos + 2
            windows.extend(
                (
                    (in_pos, 2, offset, int(width), out_pos),
                    (in_pos + 1, 2, offset, int(width), out_pos + 1),
                    (in_pos + 3, 1, offset, int(width), out_pos + 3),
                )
            )
        elif kind == "full_attn" and n_leaves == 3:
            offset = in_pos + 2
            windows.extend(
                (
                    (in_pos, 2, offset, int(width), out_pos),
                    (in_pos + 1, 2, offset, int(width), out_pos + 1),
                )
            )
        in_pos += int(n_leaves)
        out_pos += int(n_leaves)
    return windows


@dataclass(frozen=True)
class VerifyStepResult:
    logits: mx.array  # [M, vocab]
    taps: mx.array  # [M, len(tap_layers) * hidden]
    route: str  # "native" | "compiled" | "eager"
    greedy_ids: mx.array | None = None
    greedy_bad: mx.array | None = None
    read_out: tuple[mx.array, ...] = ()
    read_plan: tuple[int, float, bool] | None = None


def _hybrid_conv_tape_supported(inner: Any) -> bool:
    if os.environ.get("MTPLX_CAPTURE_CUSTOM_KERNEL") is not None:
        return False
    if mx.default_device() != mx.gpu:
        return False
    layers = getattr(inner, "layers", ())
    saw_linear = False
    for layer in layers:
        gdn = getattr(layer, "linear_attn", None)
        if gdn is None:
            continue
        saw_linear = True
        if int(getattr(gdn, "head_k_dim", 0) or 0) != 128 or int(getattr(gdn, "head_v_dim", 0) or 0) != 128:
            return False
    return saw_linear


_DEFERRED_GDN_ENV = "MTPLX_BLOCK_DRAFTER_DEFERRED_GDN"
_DYNAMIC_WIDTH_ENV = "MTPLX_BLOCK_DRAFTER_DYNAMIC_WIDTH"
_WIDTH_EMA_ATTR = "_mtplx_block_draft_width_ema"
_DEFERRED_ZERO_CACHE_ATTR = "_mtplx_block_draft_deferred_zeros"
_DEFERRED_KEEP_CACHE_ATTR = "_mtplx_block_draft_deferred_keeps"


def _chain_step_confidences(
    proposal: Any,
    drafts: Sequence[int],
    *,
    temperature: float = 1.0,
) -> list[float]:
    """Return drafter conditional probabilities ``p_0..p_{D-1}`` along ``drafts``."""

    candidates = np.asarray(proposal.candidates)
    table = np.asarray(proposal.transitions)
    n_rows = min(len(drafts), int(candidates.shape[0]))
    temp = float(temperature) if float(temperature) > 0.0 else 1.0
    probs_out: list[float] = []
    sender = 0
    for row in range(n_rows):
        tok = int(drafts[row])
        cand_row = candidates[row]
        hits = np.flatnonzero(cand_row == tok)
        if hits.size == 0:
            probs_out.append(0.0)
            break
        pick = int(hits[0])
        logits = table[row, sender].astype(np.float64)
        if temp != 1.0:
            logits = logits / temp
        m = float(np.max(logits))
        ex = np.exp(logits - m)
        total = float(np.sum(ex))
        p_i = float(ex[pick] / total) if total > 0.0 else 0.0
        probs_out.append(max(0.0, min(1.0, p_i)))
        sender = pick
    return probs_out


def _expected_tokens_for_width(step_probs: Sequence[float], width: int) -> float:
    """Expected committed tokens (1 bonus + accepted prefix) for verify width ``M``."""

    n_drafts = max(0, min(len(step_probs), int(width) - 1))
    ev = 1.0
    surv = 1.0
    for i in range(n_drafts):
        surv *= float(step_probs[i])
        ev += surv
    return ev


def _choose_dynamic_verify_width(
    proposal: Any,
    drafts: Sequence[int],
    *,
    block_size: int,
    remaining_tokens: int,
    cost_short_ms: float,
    cost_full_ms: float,
    temperature: float,
    short_width: int = 4,
) -> int:
    """Select ``short_width`` or ``block_size`` maximizing expected tokens/sec."""

    if int(block_size) <= int(short_width) or int(short_width) < 2:
        return int(block_size)
    if int(remaining_tokens) <= int(short_width):
        return int(short_width)
    step_probs = _chain_step_confidences(proposal, drafts, temperature=temperature)
    ev_short = _expected_tokens_for_width(step_probs, short_width)
    ev_full = _expected_tokens_for_width(step_probs, block_size)
    tps_short = ev_short / max(1e-3, float(cost_short_ms))
    tps_full = ev_full / max(1e-3, float(cost_full_ms))
    return int(short_width) if tps_short > tps_full else int(block_size)


def _resolve_deferred_gdn_specs(
    inner: Any,
    plan: list[tuple[int, str, int]],
    cache: list[Any],
) -> list[tuple[int, Any]] | None:
    """Return ``[(layer_idx, gdn_module), ...]`` if every linear layer supports packed deferred GDN."""

    layers = getattr(inner, "layers", None)
    if not layers:
        return None
    try:
        from ..kernels import gdn_deferred_verify
    except Exception:
        return None

    specs: list[tuple[int, Any]] = []
    for layer_idx, _kind, _n_leaves in plan:
        if layer_idx >= len(layers):
            return None
        layer = layers[layer_idx]
        if not getattr(layer, "is_linear", False):
            continue
        gdn = getattr(layer, "linear_attn", None)
        fused = getattr(gdn, "in_proj_fused", None) if gdn is not None else None
        if gdn is None or fused is None:
            return None
        hv = int(getattr(gdn, "num_v_heads", 0) or 0)
        hk = int(getattr(gdn, "num_k_heads", 0) or 0)
        hd = int(getattr(gdn, "head_v_dim", 0) or 0)
        if not gdn_deferred_verify.geometry_supported(hv, hk, hd):
            return None
        v_dim = hv * hd
        c = 2 * hk * hd + v_dim
        if (
            not hasattr(fused, "weight")
            or not hasattr(fused, "scales")
            or not hasattr(fused, "biases")
            or list(getattr(fused, "_splits", ())) != [c, c + v_dim, c + v_dim + hv]
            or int(fused.weight.shape[0]) != c + v_dim + 2 * hv
        ):
            return None
        entry = cache[layer_idx]
        if not hasattr(entry, "cache") or len(entry.cache) < 2:
            return None
        if entry.cache[0] is None or entry.cache[1] is None:
            return None
        specs.append((layer_idx, gdn))
    return specs if specs else None


def _get_or_build_deferred_zero_captures(
    rt: Any,
    specs: list[tuple[int, Any]],
    *,
    prev_max: int,
) -> list[tuple[mx.array, mx.array, mx.array]]:
    """Return cached static zero packed captures ``(proj, k, v)`` of width ``prev_max``."""

    cache_map = getattr(rt, _DEFERRED_ZERO_CACHE_ATTR, None)
    if not isinstance(cache_map, dict):
        cache_map = {}
        try:
            setattr(rt, _DEFERRED_ZERO_CACHE_ATTR, cache_map)
        except Exception:
            pass
    key = (int(prev_max), tuple(idx for idx, _ in specs))
    cached = cache_map.get(key)
    if cached is not None:
        return cached

    from ..kernels import gdn_deferred_verify
    from ..kernels.launch_cuts import COMPILED

    caps: list[tuple[mx.array, mx.array, mx.array]] = []
    leaves: list[mx.array] = []
    dtypes: set[mx.Dtype] = set()
    gate_types: set[str] = set()
    for _idx, gdn in specs:
        dtype = gdn.conv1d.weight.dtype
        dtypes.add(dtype)
        gate_types.add(str(getattr(gdn, "output_gate_type", "sigmoid")))
        cap = gdn_deferred_verify.empty_packed_capture(
            int(prev_max),
            hv=int(gdn.num_v_heads),
            hk=int(gdn.num_k_heads),
            hd=int(gdn.head_v_dim),
            dtype=dtype,
            batched=True,
        )
        t3 = (cap.proj, cap.k, cap.v)
        caps.append(t3)
        leaves.extend(t3)
    if dtypes:
        gdn_deferred_verify.warm_tables(tuple(dtypes), (COMPILED,), tuple(gate_types))
        gdn_deferred_verify.serving_threads()
    if leaves:
        mx.eval(*leaves)
    cache_map[key] = caps
    return caps


def _get_or_build_deferred_keep_arrays(rt: Any, max_keep: int) -> dict[int, mx.array]:
    """Return cached ``[1]`` int32 scalar arrays for ``prev_keep in 0..max_keep``."""

    cached = getattr(rt, _DEFERRED_KEEP_CACHE_ATTR, None)
    if not isinstance(cached, dict):
        cached = {}
        try:
            setattr(rt, _DEFERRED_KEEP_CACHE_ATTR, cached)
        except Exception:
            pass
    missing = [k for k in range(int(max_keep) + 1) if k not in cached]
    if missing:
        new_arrs = {k: mx.array([k], dtype=mx.int32) for k in missing}
        mx.eval(*new_arrs.values())
        cached.update(new_arrs)
    return cached


class BlockDraftTargetAdapter:
    """Unified prefill + compiled/native multi-width verify adapter for block drafting.

    Supports both widened hyper-connection hybrids (``hc_count > 1``, e.g.
    Qwen4-35B-A3B) and dense/MoE hybrid trunks (``hc_count == 1``, e.g.
    Qwen3.8-27B), with full vision splice / ``rope_delta`` and S-Mode support.
    """

    def __init__(
        self,
        rt: Any,
        *,
        tap_layers: Sequence[int],
        block_size: int,
        vision_splice: Any | None = None,
        smode_session: Any | None = None,
        compiled_verify: bool | None = None,
        native_verify: bool | None = None,
        verify_quiet: bool | None = None,
    ) -> None:
        self.rt = rt
        self.text_model = _text_model_of(rt)
        self.inner = self.text_model.model
        self.tap_layers = tuple(int(x) for x in tap_layers)
        self.block_size = int(block_size)
        self.vision_splice = vision_splice
        self.smode_session = smode_session

        args = getattr(self.text_model, "args", None)
        self.hc_count = int(getattr(args, "hc_count", 1) or 1)
        self.is_widened = self.hc_count > 1
        self.hidden_size = int(
            getattr(args, "hidden_size", 0)
            or self.inner.embed_tokens(mx.array([[0]], dtype=mx.int32)).shape[-1]
        )
        self.vocab_size = int(
            getattr(args, "vocab_size", 0)
            or self.inner.embed_tokens.weight.shape[0]
        )

        self._compiled_enabled = (
            _env_flag(VERIFY_COMPILED_SWITCH, default=True)
            if compiled_verify is None
            else bool(compiled_verify)
        )
        self._native_enabled = (
            _env_flag(VERIFY_NATIVE_SWITCH, default=True)
            if native_verify is None
            else bool(native_verify)
        )
        self._verify_quiet_override = verify_quiet

        self._vision_scope_factory, self.rope_delta = _vision_rope_scope_and_delta(
            vision_splice
        )
        # Unify text (delta=0) and vision (delta=k) onto one rope_delta graph input
        # on widened Qwen4 trunks so image turns share the pre-warmed native program.
        self._rope_delta_arr: mx.array | None = (
            as_rope_delta(0 if self.rope_delta is None else self.rope_delta)
            if self.is_widened
            else (as_rope_delta(self.rope_delta) if self.rope_delta is not None else None)
        )
        if self._rope_delta_arr is not None:
            mx.eval(self._rope_delta_arr)

        self.cache: list[Any] = []
        self.length: int = 0
        self._pending: tuple[str, Any, int] | None = None

        self._can_compile_verify = False
        self._state_plan: list[tuple[int, str, int]] = []
        self._shadow: list[Any] | None = None
        compiled_cache = getattr(rt, _COMPILED_CACHE_ATTR, None)
        if not isinstance(compiled_cache, dict):
            compiled_cache = {}
            try:
                setattr(rt, _COMPILED_CACHE_ATTR, compiled_cache)
            except Exception:
                pass
        self._compiled_programs: dict[tuple[Any, ...], tuple[Any, dict[str, Any]]] = (
            compiled_cache
        )
        round_cache = getattr(rt, _ROUND_PROGRAMS_ATTR, None)
        if not isinstance(round_cache, dict):
            round_cache = {}
            try:
                setattr(rt, _ROUND_PROGRAMS_ATTR, round_cache)
            except Exception:
                pass
        self._round_programs: dict[tuple[Any, ...], tuple[Any, dict[str, Any]]] = (
            round_cache
        )
        if self.smode_session is not None and self.is_widened:
            try:
                from ..kernels.nax_verify_qmm import install_smode_q4_verify_packs

                install_smode_q4_verify_packs(self.rt, group_size=64)
            except Exception:
                pass

        self._verify_site: ReplaySite | None = None

        # Deferred GDN commit state (widened Qwen4 trunks with fused GDN in_proj).
        self._deferred_gdn_enabled: bool = False
        self._deferred_gdn_specs: list[tuple[int, Any]] = []
        self._deferred_zero_captures: list[tuple[mx.array, mx.array, mx.array]] = []
        self._deferred_prev_captures: list[tuple[mx.array, mx.array, mx.array]] = []
        self._deferred_pending_keep: int = 0
        self._deferred_keep_arrays: dict[int, mx.array] = {}
        self._pending_deferred_caps: list[tuple[mx.array, mx.array, mx.array]] | None = None

        # Telemetry counters
        self.native_verify_rounds: int = 0
        self.compiled_verify_rounds: int = 0
        self.eager_verify_rounds: int = 0
        self.deferred_gdn_rounds: int = 0
        self.fused_round_rounds: int = 0
        self.fused_round_native_rounds: int = 0

    def _tap_rows(self, tap: mx.array, layer_idx: int) -> mx.array:
        if self.is_widened:
            return reduce_widened_tap(
                self.inner,
                layer_idx,
                tap,
                hidden_size=self.hidden_size,
            )
        return tap

    def prefill(
        self,
        prompt_ids: Sequence[int],
        *,
        tail: int,
        reserve_tokens: int,
    ) -> tuple[mx.array, mx.array]:
        """Prefill ``prompt_ids`` capturing ``tail`` tap rows and promoting verify caches."""

        total = len(prompt_ids)
        if total <= 0:
            raise ValueError("prompt_ids must not be empty")
        self.cache = _make_prefill_cache(self.rt, self.text_model, total)
        tap_from = max(0, total - max(0, int(tail)))
        tails: dict[int, list[mx.array]] = {layer: [] for layer in self.tap_layers}
        logits: mx.array | None = None

        spliced_fn = None
        if self.vision_splice is not None:
            from ..vision.splice import spliced_chunk_embeddings

            spliced_fn = spliced_chunk_embeddings

        with (
            attention_phase("prefill"),
            self._vision_scope_factory(),
            _smode_scope(self.smode_session, "prefill_w4a8_scope"),
        ):
            for start in range(0, total, PREFILL_CHUNK):
                end = min(total, start + PREFILL_CHUNK)
                last = end == total
                chunk_ids = mx.array([list(prompt_ids[start:end])], dtype=mx.int32)
                input_embeddings = (
                    spliced_fn(self.inner.embed_tokens, chunk_ids, self.vision_splice)
                    if spliced_fn is not None
                    else None
                )
                taps: dict[Any, Any] | None = (
                    {**dict.fromkeys(self.tap_layers), "_reduced": True}
                    if (self.tap_layers and end > tap_from)
                    else None
                )
                logits = _forward_prefill_chunk(
                    self.text_model,
                    chunk_ids,
                    self.cache,
                    input_embeddings=input_embeddings,
                    emit_logits=last,
                    logits_keep=1,
                    taps=taps,
                )
                fresh: list[mx.array] = []
                if taps:
                    slice_from = max(0, tap_from - start)
                    for layer_idx in self.tap_layers:
                        row = self._tap_rows(
                            taps[layer_idx][:, slice_from:, :], layer_idx
                        )[0]
                        tails[layer_idx].append(row)
                        fresh.append(row)
                cache_states = [
                    entry.state for entry in self.cache if hasattr(entry, "state")
                ]
                mx.eval(cache_states, fresh, logits if last else [])
                mx.clear_cache()

        if self.vision_splice is not None and self.vision_splice.remaining() > 0:
            raise ValueError(
                "vision splice overflow: block-draft prefill left "
                f"{self.vision_splice.remaining()} unconsumed vision rows"
            )

        if self.smode_session is not None:
            convert_kv = getattr(self.smode_session, "maybe_convert_cache_to_tiered_rot_kv", None)
            if callable(convert_kv):
                convert_kv(self.cache)
            compress_gdn = getattr(self.smode_session, "compress_gdn_states_dv", None)
            if callable(compress_gdn):
                compress_gdn(self.cache, stage="post_prefill")
        elif callable(getattr(self.rt, "repage_target_prefill_cache", None)):
            try:
                from .. import generation

                generation._maybe_repage_target_prefill_cache(self.rt, self.cache)
            except Exception:
                pass

        self.length = total
        self._setup_compiled_verify(
            reserve_tokens=max(self.block_size * 4, int(reserve_tokens)),
            prompt_ids=prompt_ids,
        )

        if self.tap_layers and tail > 0:
            joined_layers = [
                mx.concatenate(tails[layer_idx], axis=0) for layer_idx in self.tap_layers
            ]
            prompt_taps = mx.concatenate(joined_layers, axis=-1)
            mx.eval(prompt_taps)
        else:
            prompt_taps = mx.zeros(
                (0, len(self.tap_layers) * self.hidden_size),
                dtype=self.inner.embed_tokens.weight.dtype
                if not hasattr(self.inner.embed_tokens, "scales")
                else self.inner.embed_tokens.scales.dtype,
            )

        assert logits is not None
        return logits[0, -1], prompt_taps

    def _setup_compiled_verify(
        self,
        *,
        reserve_tokens: int,
        prompt_ids: Sequence[int] = (),
    ) -> None:
        self._can_compile_verify = False
        self._state_plan = []
        self._shadow = None

        if not self._compiled_enabled:
            return
        # S-Mode TieredRotKVCache runs custom Metal rotated KV attention eagerly.
        if self.smode_session is not None and getattr(
            self.smode_session, "tiered_kv_adapters", None
        ):
            return
        # Bare unpatched qwen3_5 models read cache.offset instead of cache.rope_offset;
        # keep vision requests on eager where DenseMRopeAdapter applies state.plan().
        if (
            not self.is_widened
            and self.rope_delta is not None
            and not _split_full_attention_installed(self.text_model)
        ):
            return
        # Widened Qwen4 vision requests require M-RoPE axes and a text-only tail block
        # for fixed-bank rope_delta parity (otherwise stay eager, bit-exact with AR).
        if (
            self.is_widened
            and self.rope_delta is not None
            and not _qwen4_vision_compiled_admitted(
                self.text_model, self.vision_splice, prompt_ids
            )
        ):
            return
        # Respect Qwen4 verify width ceiling so compiled trace matches eager verify routes.
        if self.is_widened:
            try:
                from ..models.qwen4_exp import verify_route_max_rows

                if self.block_size > verify_route_max_rows():
                    return
            except Exception:
                pass

        promoted_reserve = max(self.block_size * 4, min(int(reserve_tokens), _QSA_CAPACITY_BUCKET))
        qsa_plan = None
        if self.is_widened:
            try:
                from ..graphbank import FixedM4CapacityPlan

                qsa_plan = FixedM4CapacityPlan.for_request(
                    promoted_reserve,
                    width=self.block_size,
                    runtime=self.rt,
                )
                if qsa_plan is not None:
                    min_dense = min(_QSA_CAPACITY_BUCKET, int(qsa_plan.indexer_budget))
                    if int(qsa_plan.dense_bucket) < min_dense:
                        qsa_plan.dense_bucket = min_dense
            except Exception:
                qsa_plan = None
        _promoted, failures = promote_kv_cache_offsets(
            self.cache,
            reserve_tokens=promoted_reserve,
            preserve_paged=True,
            qsa_capacity_bucket=_QSA_CAPACITY_BUCKET,
            qsa_capacity_plan=qsa_plan,
            dense_capacity_step=_QSA_CAPACITY_BUCKET,
        )
        if failures:
            return

        if self._rope_delta_arr is not None:
            stamp_rope_delta(self.cache, self._rope_delta_arr)

        if self.is_widened and mx.default_device() == mx.gpu:
            try:
                from ..engine import runtime as _eng_rt

                eng = _eng_rt.engine()
                qsa_entries = [
                    e for e in self.cache if isinstance(e, TensorOffsetQSACache)
                ]
                if eng is not None and qsa_entries:
                    kv_leaves = [
                        leaf
                        for e in qsa_entries
                        for leaf in (e.kv.cache[0], e.kv.cache[1])
                        if isinstance(leaf, mx.array)
                    ]
                    if kv_leaves:
                        mx.eval(*kv_leaves)
                        descs = eng.describe(kv_leaves)
                        to_eval: list[mx.array] = []
                        di = 0
                        for e in qsa_entries:
                            for slot in (0, 1):
                                leaf = e.kv.cache[slot]
                                if not isinstance(leaf, mx.array):
                                    continue
                                d = descs[di]
                                di += 1
                                if d.offset != 0 or not (d.flags & 2):
                                    fresh = private_copy(leaf)
                                    e.kv.cache[slot] = fresh
                                    to_eval.append(fresh)
                        if to_eval:
                            mx.eval(*to_eval)
            except Exception:
                pass

        plan: list[tuple[int, str, int]] = []
        for idx, entry in enumerate(self.cache):
            info = _layer_cache_leaves(entry)
            if info is None:
                return
            kind, leaves = info
            plan.append((idx, kind, len(leaves)))

        self._state_plan = plan
        self._shadow = _make_shadow_cache(self.cache, plan)
        self._can_compile_verify = True
        if self._native_enabled and mx.default_device() == mx.gpu:
            self._verify_site = _verify_site(self.rt, is_widened=self.is_widened)

        # Enable deferred GDN commit for widened trunks with fused GDN projections:
        # fuses the previous round's GDN commit into the next verify round's single
        # Metal launch, cutting the commit command buffer and extra DRAM round-trip.
        self._deferred_gdn_enabled = False
        self._deferred_gdn_specs = []
        self._deferred_zero_captures = []
        self._deferred_prev_captures = []
        self._deferred_pending_keep = 0
        self._pending_deferred_caps = None
        if (
            self.is_widened
            and mx.default_device() == mx.gpu
            and 2 <= self.block_size <= 16
            and _env_flag(_DEFERRED_GDN_ENV, default=True)
        ):
            specs = _resolve_deferred_gdn_specs(self.inner, plan, self.cache)
            if specs:
                self._deferred_gdn_specs = specs
                zero_caps = _get_or_build_deferred_zero_captures(
                    self.rt, specs, prev_max=self.block_size
                )
                self._deferred_zero_captures = zero_caps
                self._deferred_prev_captures = list(zero_caps)
                self._deferred_keep_arrays = _get_or_build_deferred_keep_arrays(
                    self.rt, self.block_size
                )
                self._deferred_gdn_enabled = True

    def _ensure_verify_capacity(self, width: int) -> bool:
        grew = False
        step = _QSA_CAPACITY_BUCKET
        for idx, kind, _n in self._state_plan:
            entry = self.cache[idx]
            if kind == "qsa":
                needed = entry.size() + int(width)
                if needed > entry.capacity:
                    target = ((needed + max(256, int(width) * 16) + step - 1) // step) * step
                    entry.ensure_capacity(target)
                    grew = True
                if (
                    getattr(entry, "rows_gather_enabled", False)
                    and not getattr(entry, "fixed_rows_gather", False)
                    and callable(getattr(entry, "activate_rows_gather", None))
                    and needed >= int(getattr(entry, "rows_gather_min_context", 0) or 0)
                ):
                    if entry.activate_rows_gather(needed):
                        grew = True
            elif kind == "full_attn":
                needed = entry.size() + int(width)
                if entry.keys is not None and needed > int(entry.keys.shape[2]):
                    target = ((needed + max(256, int(width) * 16) + step - 1) // step) * step
                    entry.ensure_capacity(target)
                    grew = True
        if grew:
            self._shadow = _make_shadow_cache(self.cache, self._state_plan)
        return grew

    def _read_state_leaves(self) -> list[mx.array]:
        leaves: list[mx.array] = []
        for idx, kind, n_leaves in self._state_plan:
            entry = self.cache[idx]
            if kind == "qsa":
                leaves.extend(
                    (
                        entry.kv.cache[0],
                        entry.kv.cache[1],
                        entry.kv.cache[2],
                        entry.raw_keys,
                        entry.pooled,
                    )
                )
            else:
                leaves.extend(entry.cache[:n_leaves])
        return leaves

    def _cache_capacity_signature(self) -> tuple[Any, ...]:
        sig: list[Any] = []
        for idx, kind, _n in self._state_plan:
            entry = self.cache[idx]
            if kind == "qsa":
                sig.append(("qsa", int(entry.capacity), bool(entry.fixed_rows_gather)))
            elif kind == "full_attn":
                cap = int(entry.keys.shape[2]) if entry.keys is not None else 0
                sig.append(("fa", cap))
            elif kind == "paged_attn":
                sig.append(("paged", int(getattr(entry, "num_blocks", 0))))
        return tuple(sig)

    def _get_compiled_verify_program(
        self,
        *,
        width: int,
        use_aux: bool,
        use_rope_delta: bool,
        use_deferred_gdn: bool,
        read_plan: tuple[int, float, bool] | None,
        exact_flag: bool,
        row_stable_flag: bool,
        smode_tag: str,
    ) -> tuple[Any, dict[str, Any]]:
        qsa_gather_sig = tuple(
            bool(getattr(self.cache[idx], "fixed_rows_gather", False))
            for idx, kind, _ in self._state_plan
            if kind == "qsa"
        )
        key = (
            int(width),
            self.tap_layers,
            bool(use_aux),
            bool(use_rope_delta),
            bool(use_deferred_gdn),
            int(self.block_size) if use_deferred_gdn else 0,
            read_plan,
            bool(exact_flag),
            bool(row_stable_flag),
            smode_tag,
            tuple(self._state_plan),
            qsa_gather_sig,
        )
        cached = self._compiled_programs.get(key)
        if cached is not None:
            return cached

        if not self.is_widened and width > 4:
            try:
                from ..kernels import wide_attention

                wide_attention.prepare(self.rt, self.cache, int(width))
            except Exception:
                pass

        text_model = self.text_model
        inner = self.inner
        tap_layers = self.tap_layers
        hidden_size = self.hidden_size
        is_widened = self.is_widened
        plan = list(self._state_plan)
        deferred_indices = (
            tuple(idx for idx, _ in self._deferred_gdn_specs)
            if use_deferred_gdn
            else ()
        )
        prev_max = int(self.block_size)
        host: dict[str, Any] = {
            "active_shadow": None,
            "capture_schema": None,
            "capture_leaf_count": 0,
            "read_leaf_count": 0,
            "deferred_gdn": bool(use_deferred_gdn),
            "deferred_indices": deferred_indices,
        }

        def verify_step(input_ids: mx.array, *args: mx.array):
            shadow = host["active_shadow"]
            if shadow is None:
                raise RuntimeError("block_draft verify traced without live shadow cache")
            rem = list(args)
            compiled_aux = rem.pop(0) if use_aux else None
            rope_delta = rem.pop(0) if use_rope_delta else None
            deferred_prev_keep = rem.pop(0) if use_deferred_gdn else None
            state_in = rem

            pos = 0
            for idx, kind, n_leaves in plan:
                entry = shadow[idx]
                if kind == "qsa":
                    entry.kv.cache[0] = state_in[pos]
                    entry.kv.cache[1] = state_in[pos + 1]
                    entry.kv.cache[2] = state_in[pos + 2]
                    entry.raw_keys = state_in[pos + 3]
                    entry.pooled = state_in[pos + 4]
                    for slot in range(len(entry.kv.rollback_state)):
                        entry.kv.rollback_state[slot] = None
                    entry.rope_delta = rope_delta
                elif kind in ("full_attn", "paged_attn"):
                    for slot in range(n_leaves):
                        entry.cache[slot] = state_in[pos + slot]
                    if hasattr(entry, "rollback_state"):
                        for slot in range(len(entry.rollback_state)):
                            entry.rollback_state[slot] = None
                    entry.rope_delta = rope_delta
                else:
                    for slot in range(n_leaves):
                        entry.cache[slot] = state_in[pos + slot]
                pos += n_leaves

            if use_deferred_gdn:
                for idx in deferred_indices:
                    shadow[idx]._mtplx_deferred_prev = tuple(state_in[pos : pos + 3])
                    pos += 3

            taps_dict: dict[Any, Any] = {layer_idx: None for layer_idx in tap_layers}
            if is_widened:
                taps_dict["_reduced"] = True
                from ..kernels.nax_verify_qmm import smode_nax_verify_scope
                from ..models.qwen4_exp import (
                    compiled_verify_ple_scope,
                    deferred_gdn_verify_scope,
                    verify_capture_scope,
                )

                deferred_ctx = (
                    deferred_gdn_verify_scope(deferred_prev_keep)
                    if use_deferred_gdn
                    else contextlib.nullcontext()
                )
                smode_nax_ctx = (
                    smode_nax_verify_scope(True)
                    if smode_tag != "lossless"
                    else contextlib.nullcontext()
                )
                try:
                    with (
                        attention_phase("decode_verify"),
                        model_forward_kind("target_verify"),
                        exact_verify(exact_flag),
                        row_stable_verify(row_stable_flag),
                        compiled_step_body(),
                        verify_capture_scope(),
                        compiled_verify_ple_scope(compiled_aux),
                        deferred_ctx,
                        smode_nax_ctx,
                    ):
                        logits = text_model(input_ids, cache=shadow, taps=taps_dict)
                finally:
                    if use_deferred_gdn:
                        for idx in deferred_indices:
                            shadow[idx]._mtplx_deferred_prev = None

                tap_rows = [
                    reduce_widened_tap(
                        inner,
                        layer_idx,
                        taps_dict[layer_idx],
                        hidden_size=hidden_size,
                    )[0]
                    for layer_idx in tap_layers
                ]
                concatenated_taps = mx.concatenate(tap_rows, axis=-1)

                schema: list[tuple[int, bool]] = []
                captures_flat: list[mx.array] = []
                need_pad = use_deferred_gdn and int(width) < prev_max
                pad_n = prev_max - int(width) if need_pad else 0
                for idx, layer in enumerate(inner.layers):
                    if not getattr(layer, "is_linear", False):
                        continue
                    entry = shadow[idx]
                    rows = getattr(entry, "_mtplx_verify_rows", None)
                    if rows is None or len(rows) != len(_GDN_ROW_NAMES):
                        raise RuntimeError(
                            f"block_draft widened verify missing GDN rows at layer {idx}"
                        )
                    if use_deferred_gdn:
                        # Deferred packed capture stores (proj, k, k, v, proj, proj):
                        # keep only the 3 unique tensors (proj, k, v) and pad once to
                        # static prev_max so variable verify widths stay zero-copy.
                        cap3 = (rows[0], rows[1], rows[3])
                        if need_pad:
                            cap3 = tuple(
                                mx.pad(arr, [(0, 0), (0, pad_n)] + [(0, 0)] * (arr.ndim - 2))
                                for arr in cap3
                            )
                        captures_flat.extend(cap3)
                    else:
                        captures_flat.extend(rows)
                    has_ple = getattr(layer, "ple", None) is not None
                    if has_ple:
                        ple_rows = getattr(entry, "_mtplx_verify_ple", None)
                        if ple_rows is None or len(ple_rows) != len(_PLE_ROW_NAMES):
                            raise RuntimeError(
                                f"block_draft widened verify missing PLE rows at layer {idx}"
                            )
                        captures_flat.extend(ple_rows)
                    schema.append((idx, has_ple))
                host["capture_schema"] = schema
                host["capture_leaf_count"] = len(captures_flat)
            else:
                _cap_backend = (
                    "linear_gdn_from_conv_tape"
                    if _hybrid_conv_tape_supported(inner)
                    else None
                )
                with (
                    attention_phase("decode_verify"),
                    model_forward_kind("target_verify"),
                    exact_verify(exact_flag),
                    row_stable_verify(row_stable_flag),
                    compiled_step_body(),
                ):
                    logits, captures = forward_with_gdn_capture(
                        text_model,
                        input_ids,
                        cache=shadow,
                        return_hidden=False,
                        capture_backend=_cap_backend,
                        taps=taps_dict,
                    )

                concatenated_taps = mx.concatenate(
                    [taps_dict[layer_idx][0] for layer_idx in tap_layers],
                    axis=-1,
                )

                hybrid_schema: list[tuple[int, tuple[str, ...], dict[str, Any]]] = []
                captures_flat = []
                for layer_idx in sorted(k for k in captures if isinstance(k, int)):
                    cap = captures[layer_idx]
                    arr_keys = tuple(
                        k for k, v in cap.items() if isinstance(v, mx.array)
                    )
                    meta = {
                        k: v for k, v in cap.items() if not isinstance(v, mx.array)
                    }
                    for k in arr_keys:
                        captures_flat.append(cap[k])
                    hybrid_schema.append((layer_idx, arr_keys, meta))
                host["capture_schema"] = hybrid_schema
                host["capture_leaf_count"] = len(captures_flat)

            state_out: list[mx.array] = []
            for idx, kind, n_leaves in plan:
                entry = shadow[idx]
                if kind == "qsa":
                    state_out.extend(entry.state_leaves)
                else:
                    state_out.extend(entry.cache[:n_leaves])

            read_out: tuple[mx.array, ...] = ()
            if read_plan is not None:
                read_out = step_read(logits, read_plan)
            host["read_leaf_count"] = len(read_out)
            return (logits, concatenated_taps, *captures_flat, *state_out, *read_out)

        compiled_fn = mx.compile(verify_step)
        self._compiled_programs[key] = (compiled_fn, host)
        return compiled_fn, host

    def _get_compiled_fused_round_program(
        self,
        *,
        drafter_rt: FastBlockDrafterRuntime,
        ring_cap: int,
        cand_width: int,
        ring_dtype: mx.Dtype,
        exact_flag: bool,
        row_stable_flag: bool,
        smode_tag: str,
    ) -> tuple[Any, dict[str, Any]]:
        qsa_gather_sig = tuple(
            bool(getattr(self.cache[idx], "fixed_rows_gather", False))
            for idx, kind, _ in self._state_plan
            if kind == "qsa"
        )
        key = (
            id(drafter_rt),
            int(self.block_size),
            int(ring_cap),
            int(cand_width),
            str(ring_dtype),
            self.tap_layers,
            bool(exact_flag),
            bool(row_stable_flag),
            smode_tag,
            tuple(self._state_plan),
            qsa_gather_sig,
        )
        cached = self._round_programs.get(key)
        if cached is not None:
            return cached

        observe_propose = drafter_rt.build_fused_observe_propose_greedy_callable(
            ring_cap=ring_cap,
            width=cand_width,
            ring_dtype=ring_dtype,
        )
        text_model = self.text_model
        inner = self.inner
        tap_layers = self.tap_layers
        hidden_size = self.hidden_size
        plan = list(self._state_plan)
        n_state = sum(n for _idx, _kind, n in plan)
        deferred_indices = tuple(idx for idx, _ in self._deferred_gdn_specs)
        n_deferred = 3 * len(deferred_indices)
        host: dict[str, Any] = {
            "active_shadow": None,
            "capture_schema": None,
            "capture_leaf_count": 0,
        }

        def round_step(
            prev_taps_3d: mx.array,
            prev_pos_arr: mx.array,
            anchor_id_arr: mx.array,
            pos_arr: mx.array,
            ring_start_arr: mx.array,
            ring_end_arr: mx.array,
            rope_delta: mx.array,
            deferred_prev_keep: mx.array,
            *tail_args: mx.array,
        ):
            shadow = host["active_shadow"]
            if shadow is None:
                raise RuntimeError("block_draft fused round traced without live shadow cache")

            state_in = tail_args[:n_state]
            deferred_prev_flat = tail_args[n_state : n_state + n_deferred]
            flat_ring_kv = tail_args[n_state + n_deferred :]

            block_ids, *updated_ring_kv = observe_propose(
                prev_taps_3d,
                prev_pos_arr,
                anchor_id_arr,
                pos_arr,
                ring_start_arr,
                ring_end_arr,
                *flat_ring_kv,
            )

            pos = 0
            for idx, kind, n_leaves in plan:
                entry = shadow[idx]
                if kind == "qsa":
                    entry.kv.cache[0] = state_in[pos]
                    entry.kv.cache[1] = state_in[pos + 1]
                    entry.kv.cache[2] = state_in[pos + 2]
                    entry.raw_keys = state_in[pos + 3]
                    entry.pooled = state_in[pos + 4]
                    for slot in range(len(entry.kv.rollback_state)):
                        entry.kv.rollback_state[slot] = None
                    entry.rope_delta = rope_delta
                elif kind in ("full_attn", "paged_attn"):
                    for slot in range(n_leaves):
                        entry.cache[slot] = state_in[pos + slot]
                    if hasattr(entry, "rollback_state"):
                        for slot in range(len(entry.rollback_state)):
                            entry.rollback_state[slot] = None
                    entry.rope_delta = rope_delta
                else:
                    for slot in range(n_leaves):
                        entry.cache[slot] = state_in[pos + slot]
                pos += n_leaves

            dpos = 0
            for idx in deferred_indices:
                shadow[idx]._mtplx_deferred_prev = tuple(
                    deferred_prev_flat[dpos : dpos + 3]
                )
                dpos += 3

            taps_dict: dict[Any, Any] = {layer_idx: None for layer_idx in tap_layers}
            taps_dict["_reduced"] = True
            from ..kernels.nax_verify_qmm import smode_nax_verify_scope
            from ..models.qwen4_exp import (
                compiled_verify_ple_scope,
                deferred_gdn_verify_scope,
                verify_capture_scope,
            )

            smode_nax_ctx = (
                smode_nax_verify_scope(True)
                if smode_tag != "lossless"
                else contextlib.nullcontext()
            )
            try:
                with (
                    attention_phase("decode_verify"),
                    model_forward_kind("target_verify"),
                    exact_verify(exact_flag),
                    row_stable_verify(row_stable_flag),
                    compiled_step_body(),
                    verify_capture_scope(),
                    compiled_verify_ple_scope(None),
                    deferred_gdn_verify_scope(deferred_prev_keep),
                    smode_nax_ctx,
                ):
                    logits = text_model(block_ids, cache=shadow, taps=taps_dict)
            finally:
                for idx in deferred_indices:
                    shadow[idx]._mtplx_deferred_prev = None

            tap_rows = [
                reduce_widened_tap(
                    inner,
                    layer_idx,
                    taps_dict[layer_idx],
                    hidden_size=hidden_size,
                )[0]
                for layer_idx in tap_layers
            ]
            concatenated_taps = mx.concatenate(tap_rows, axis=-1)

            schema: list[tuple[int, bool]] = []
            captures_flat: list[mx.array] = []
            for idx, layer in enumerate(inner.layers):
                if not getattr(layer, "is_linear", False):
                    continue
                entry = shadow[idx]
                rows = getattr(entry, "_mtplx_verify_rows", None)
                if rows is None or len(rows) != len(_GDN_ROW_NAMES):
                    raise RuntimeError(
                        f"block_draft fused round missing GDN rows at layer {idx}"
                    )
                captures_flat.extend((rows[0], rows[1], rows[3]))
                has_ple = getattr(layer, "ple", None) is not None
                if has_ple:
                    ple_rows = getattr(entry, "_mtplx_verify_ple", None)
                    if ple_rows is None or len(ple_rows) != len(_PLE_ROW_NAMES):
                        raise RuntimeError(
                            f"block_draft fused round missing PLE rows at layer {idx}"
                        )
                    captures_flat.extend(ple_rows)
                schema.append((idx, has_ple))
            host["capture_schema"] = schema
            host["capture_leaf_count"] = len(captures_flat)

            state_out: list[mx.array] = []
            for idx, kind, n_leaves in plan:
                entry = shadow[idx]
                if kind == "qsa":
                    state_out.extend(entry.state_leaves)
                else:
                    state_out.extend(entry.cache[:n_leaves])

            greedy_ids, greedy_bad = step_read(logits, GREEDY_STEP_READ_PLAN)
            return (
                block_ids,
                greedy_ids,
                greedy_bad,
                concatenated_taps,
                *captures_flat,
                *state_out,
                *updated_ring_kv,
            )

        compiled_fn = mx.compile(round_step)
        self._round_programs[key] = (compiled_fn, host)
        return compiled_fn, host

    def fused_round_greedy(
        self,
        *,
        drafter_rt: FastBlockDrafterRuntime,
        ring: Any,
        prev_taps_3d: mx.array,
        prev_pos: int,
        anchor: int,
        pos: int,
        candidates: int | None,
        committed_tokens: int,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, str]:
        """Run ``observe + propose + greedy_chain + deferred-GDN verify`` in one CB."""

        width = int(self.block_size)
        self._ensure_verify_capacity(width)
        before_states = snapshot_untrimmable_cache_lazy(self.cache).states

        cand_width = drafter_rt._resolve_width(candidates)
        exact_flag = bool(self.smode_session is None)
        row_stable_flag = bool(self.smode_session is None)
        smode_tag = _smode_tag(self.smode_session)

        fn, host = self._get_compiled_fused_round_program(
            drafter_rt=drafter_rt,
            ring_cap=int(ring.capacity),
            cand_width=cand_width,
            ring_dtype=ring.dtype,
            exact_flag=exact_flag,
            row_stable_flag=row_stable_flag,
            smode_tag=smode_tag,
        )

        _clear_shadow_refs(self._shadow, self._state_plan)
        state_in = self._read_state_leaves()
        pending_keep = int(self._deferred_pending_keep)
        prev_keep_arr = self._deferred_keep_arrays[pending_keep]
        prev_caps = (
            self._deferred_prev_captures
            if pending_keep > 0
            else self._deferred_zero_captures
        )
        deferred_prev_flat: list[mx.array] = []
        for cap3 in prev_caps:
            deferred_prev_flat.extend(cap3)
        self._deferred_pending_keep = 0
        self._deferred_prev_captures = list(self._deferred_zero_captures)

        prev_pos_arr = mx.array([int(prev_pos)], dtype=mx.int32)
        anchor_id_arr = mx.array([[int(anchor)]], dtype=mx.int32)
        pos_arr = mx.array([int(pos)], dtype=mx.int32)
        ring_start_arr = mx.array([int(ring.start)], dtype=mx.int32)
        ring_end_arr = mx.array([int(ring.end)], dtype=mx.int32)
        assert self._rope_delta_arr is not None
        rope_delta_arr = self._rope_delta_arr

        n_ring_layers = int(ring.num_layers)
        flat_ring_kv = [arr for pair in zip(ring.keys, ring.values) for arr in pair]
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
            rope_delta_arr,
            prev_keep_arr,
            *state_in,
            *deferred_prev_flat,
            *flat_ring_kv,
        ]
        del flat_ring_kv

        n_state = len(state_in)
        cap_sig = self._cache_capacity_signature()
        family = (
            id(drafter_rt),
            width,
            int(ring.capacity),
            int(cand_width),
            str(ring.dtype),
            bool(drafter_rt._compact_head is not None),
            self.tap_layers,
            bool(exact_flag),
            bool(row_stable_flag),
            smode_tag,
        )
        geometry = (*family, cap_sig)

        site = (
            _round_site(self.rt, drafter_rt, is_widened=self.is_widened)
            if (
                self._native_enabled
                and drafter_rt._native_enabled
                and mx.default_device() == mx.gpu
            )
            else None
        )
        ticket = None
        if site is not None and not site.declined() and host["capture_schema"] is not None:
            quiet = self._verify_is_quiet(site, committed_tokens, family, geometry=geometry)
            if site.plan(geometry, quiet=quiet, family=family):
                first_state_out = 4 + int(host["capture_leaf_count"])
                windows = _state_windows(
                    self._state_plan,
                    first_input=8,
                    first_output=first_state_out,
                    width=width,
                )
                ticket = site.begin(
                    geometry,
                    inputs,
                    extra_refs=2,
                    quiet=quiet,
                    planned=True,
                    windows=windows or None,
                    kin=family,
                )

        identity = (id(fn), width)
        try:
            with compiled_dispatch(identity):
                if ticket is not None and ticket.native:
                    outputs = ticket.outputs
                    route = "native"
                else:
                    host["active_shadow"] = self._shadow
                    try:
                        outputs = fn(*inputs)
                    except Exception as exc:
                        if ticket is not None:
                            ticket.abandon(
                                f"exception:{type(exc).__name__}", repr(exc)[:200]
                            )
                        raise
                    finally:
                        host["active_shadow"] = None
                    route = "compiled"
        except Exception:
            if not ring.keys:
                tail_kv = inputs[-(2 * n_ring_layers) :]
                ring.keys = [tail_kv[2 * i] for i in range(n_ring_layers)]
                ring.values = [tail_kv[2 * i + 1] for i in range(n_ring_layers)]
            raise

        n_captures = int(host["capture_leaf_count"])
        capture_end = 4 + n_captures
        state_end = capture_end + n_state
        block_ids = outputs[0]
        greedy_ids = outputs[1]
        greedy_bad = outputs[2]
        concatenated_taps = outputs[3]
        captures_flat = outputs[4:capture_end]
        state_out = outputs[capture_end:state_end]
        ring_out = outputs[state_end : state_end + 2 * n_ring_layers]

        _rebind_live_cache(self.cache, self._state_plan, state_out)
        ring.keys = [ring_out[2 * i] for i in range(n_ring_layers)]
        ring.values = [ring_out[2 * i + 1] for i in range(n_ring_layers)]

        cpos = 0
        pending_caps: list[tuple[mx.array, mx.array, mx.array]] = []
        for idx, has_ple in host["capture_schema"]:
            cap3 = (
                captures_flat[cpos],
                captures_flat[cpos + 1],
                captures_flat[cpos + 2],
            )
            pending_caps.append(cap3)
            self.cache[idx]._mtplx_verify_rows = cap3
            cpos += 3
            if has_ple:
                self.cache[idx]._mtplx_verify_ple = tuple(
                    captures_flat[cpos : cpos + len(_PLE_ROW_NAMES)]
                )
                cpos += len(_PLE_ROW_NAMES)
        self._pending_deferred_caps = pending_caps
        self._pending = ("widened_deferred", before_states, width)

        del inputs, state_in, deferred_prev_flat

        if ticket is not None:
            ticket.finish(outputs)

        if route != "native" and (ticket is None or ticket.kind == "fallback"):
            mx.async_eval(*outputs)
            mx.eval(block_ids, greedy_ids, greedy_bad)

        self.deferred_gdn_rounds += 1
        self.fused_round_rounds += 1
        if route == "native":
            self.fused_round_native_rounds += 1
            self.native_verify_rounds += 1
            drafter_rt.propose_native += 1
        else:
            self.compiled_verify_rounds += 1
            drafter_rt.propose_compiled += 1

        return block_ids, greedy_ids, greedy_bad, concatenated_taps, route

    def _resolve_read_plan(self, sampler: Sampler) -> tuple[int, float, bool] | None:
        if sampler.greedy:
            return GREEDY_STEP_READ_PLAN
        return step_read_plan(_to_sampler_config(sampler))

    def _verify_is_quiet(
        self,
        site: ReplaySite,
        committed_tokens: int,
        family: Any,
        geometry: Any = None,
    ) -> bool:
        if self._verify_quiet_override is not None:
            return bool(self._verify_quiet_override)
        # Once a geometry already has a live sealed native program, never burn
        # compiled rounds on quiet_start.
        if geometry is not None and _site_has_live_program(site, geometry):
            return False
        return site.quiet_start(int(committed_tokens), family)

    def flush_deferred_gdn(self) -> bool:
        """Materialize any pending deferred GDN commit into ``self.cache`` (bit-identical)."""

        if not self._deferred_gdn_enabled or self._deferred_pending_keep <= 0:
            return False
        from ..kernels import gdn_deferred_verify

        keep = int(self._deferred_pending_keep)
        to_eval: list[mx.array] = []
        for (idx, gdn), cap3 in zip(
            self._deferred_gdn_specs, self._deferred_prev_captures
        ):
            entry = self.cache[idx]
            flushed = gdn_deferred_verify.flush_deferred_state(
                entry.cache[1],
                entry.cache[0],
                cap3,
                keep,
                A_log=gdn.A_log,
                dt_bias=gdn.dt_bias,
            )
            entry.cache[0] = flushed.conv_state
            entry.cache[1] = flushed.delta_state
            entry._mtplx_verify_rows = None
            to_eval.append(flushed.conv_state)
            to_eval.append(flushed.delta_state)
        if to_eval:
            mx.eval(*to_eval)
        self._deferred_pending_keep = 0
        self._deferred_prev_captures = list(self._deferred_zero_captures)
        self._pending_deferred_caps = None
        return True

    def verify(
        self,
        block: Sequence[int],
        *,
        sampler: Sampler,
        committed_tokens: int,
    ) -> VerifyStepResult:
        """Verify ``block`` (width ``M``) returning logits, taps, and optional in-step reads."""

        width = len(block)
        input_ids = mx.array([list(block)], dtype=mx.int32)
        greedy = sampler.greedy
        exact_flag = bool(greedy and self.smode_session is None)
        row_stable_flag = bool(greedy and self.smode_session is None)
        read_plan = self._resolve_read_plan(sampler)

        if self._can_compile_verify:
            try:
                return self._verify_compiled(
                    input_ids=input_ids,
                    width=width,
                    greedy=greedy,
                    read_plan=read_plan,
                    exact_flag=exact_flag,
                    row_stable_flag=row_stable_flag,
                    committed_tokens=committed_tokens,
                )
            except Exception as exc:
                from ..engine.runtime import ReplayLost

                if isinstance(exc, ReplayLost):
                    raise
                import logging

                logging.getLogger(__name__).warning(
                    "block_draft compiled verify declined (%s: %s); falling back to eager",
                    type(exc).__name__,
                    exc,
                )
                self._can_compile_verify = False

        self.flush_deferred_gdn()
        return self._verify_eager(
            input_ids=input_ids,
            width=width,
            greedy=greedy,
            read_plan=read_plan,
            exact_flag=exact_flag,
            row_stable_flag=row_stable_flag,
        )

    def _verify_compiled(
        self,
        *,
        input_ids: mx.array,
        width: int,
        greedy: bool,
        read_plan: tuple[int, float, bool] | None,
        exact_flag: bool,
        row_stable_flag: bool,
        committed_tokens: int,
    ) -> VerifyStepResult:
        self._ensure_verify_capacity(width)
        use_deferred_gdn = bool(
            self._deferred_gdn_enabled and 2 <= int(width) <= self.block_size
        )
        if not use_deferred_gdn:
            self.flush_deferred_gdn()

        before_states = (
            snapshot_untrimmable_cache_lazy(self.cache).states
            if self.is_widened
            else None
        )

        use_aux = self.is_widened and _needs_qwen4_sidecar_aux(self.text_model)
        compiled_aux = (
            _prepare_qwen4_ple_aux(self.text_model, input_ids, self.cache)
            if use_aux
            else None
        )
        use_rope_delta = self._rope_delta_arr is not None
        smode_tag = _smode_tag(self.smode_session)

        fn, host = self._get_compiled_verify_program(
            width=width,
            use_aux=use_aux,
            use_rope_delta=use_rope_delta,
            use_deferred_gdn=use_deferred_gdn,
            read_plan=read_plan,
            exact_flag=exact_flag,
            row_stable_flag=row_stable_flag,
            smode_tag=smode_tag,
        )

        _clear_shadow_refs(self._shadow, self._state_plan)
        state_in = self._read_state_leaves()
        prefix_args: list[mx.array] = [input_ids]
        if compiled_aux is not None:
            prefix_args.append(compiled_aux)
        if self._rope_delta_arr is not None:
            prefix_args.append(self._rope_delta_arr)

        deferred_prev_flat: list[mx.array] = []
        if use_deferred_gdn:
            pending_keep = int(self._deferred_pending_keep)
            prev_keep_arr = self._deferred_keep_arrays[pending_keep]
            prefix_args.append(prev_keep_arr)
            prev_caps = (
                self._deferred_prev_captures
                if pending_keep > 0
                else self._deferred_zero_captures
            )
            for cap3 in prev_caps:
                deferred_prev_flat.extend(cap3)
            self._deferred_pending_keep = 0
            self._deferred_prev_captures = list(self._deferred_zero_captures)

        inputs = [*prefix_args, *state_in, *deferred_prev_flat]

        n_state = len(state_in)
        cap_sig = self._cache_capacity_signature()
        family = (
            int(width),
            self.tap_layers,
            bool(use_aux),
            bool(use_rope_delta),
            bool(use_deferred_gdn),
            int(self.block_size) if use_deferred_gdn else 0,
            read_plan,
            bool(exact_flag),
            bool(row_stable_flag),
            smode_tag,
        )
        geometry = (*family, cap_sig)

        site = self._verify_site
        ticket = None
        if (
            site is not None
            and self._native_enabled
            and mx.default_device() == mx.gpu
            and not site.declined()
            and host["capture_schema"] is not None
        ):
            quiet = self._verify_is_quiet(site, committed_tokens, family, geometry=geometry)
            if site.plan(geometry, quiet=quiet, family=family):
                first_state_out = 2 + int(host["capture_leaf_count"])
                windows = _state_windows(
                    self._state_plan,
                    first_input=len(prefix_args),
                    first_output=first_state_out,
                    width=width,
                )
                ticket = site.begin(
                    geometry,
                    inputs,
                    extra_refs=2,
                    quiet=quiet,
                    planned=True,
                    windows=windows or None,
                    kin=family,
                )

        identity = (id(fn), tuple(input_ids.shape))
        use_sb_scope = (
            self.smode_session is not None
            and not self.is_widened
            and int(width) <= 4
            and not (ticket is not None and ticket.native)
        )
        sb_ctx = (
            _smode_scope(self.smode_session, "small_batch_dense_verify_scope")
            if use_sb_scope
            else contextlib.nullcontext()
        )
        with compiled_dispatch(identity), sb_ctx:
            if ticket is not None and ticket.native:
                outputs = ticket.outputs
                route = "native"
            else:
                host["active_shadow"] = self._shadow
                try:
                    outputs = fn(*inputs)
                except Exception as exc:
                    if ticket is not None:
                        ticket.abandon(
                            f"exception:{type(exc).__name__}", repr(exc)[:200]
                        )
                    raise
                finally:
                    host["active_shadow"] = None
                route = "compiled"

        del inputs, deferred_prev_flat

        n_captures = int(host["capture_leaf_count"])
        n_read = int(host["read_leaf_count"])
        capture_end = 2 + n_captures
        state_end = capture_end + n_state
        logits = outputs[0]
        concatenated_taps = outputs[1]
        captures_flat = outputs[2:capture_end]
        state_out = outputs[capture_end:state_end]
        read_out = tuple(outputs[state_end : state_end + n_read])

        # Rebind live cache & release input leaf references so MLX donates KV banks in place.
        _rebind_live_cache(self.cache, self._state_plan, state_out)
        if self.is_widened:
            cpos = 0
            pending_caps: list[tuple[mx.array, mx.array, mx.array]] | None = (
                [] if use_deferred_gdn else None
            )
            step_gdn_leaves = 3 if use_deferred_gdn else len(_GDN_ROW_NAMES)
            slice_for_commit = use_deferred_gdn and int(width) < self.block_size
            for idx, has_ple in host["capture_schema"]:
                if use_deferred_gdn:
                    cap3 = (
                        captures_flat[cpos],
                        captures_flat[cpos + 1],
                        captures_flat[cpos + 2],
                    )
                    assert pending_caps is not None
                    pending_caps.append(cap3)
                    self.cache[idx]._mtplx_verify_rows = (
                        (
                            cap3[0][:, :width],
                            cap3[1][:, :width],
                            cap3[2][:, :width],
                        )
                        if slice_for_commit
                        else cap3
                    )
                else:
                    self.cache[idx]._mtplx_verify_rows = tuple(
                        captures_flat[cpos : cpos + step_gdn_leaves]
                    )
                cpos += step_gdn_leaves
                if has_ple:
                    self.cache[idx]._mtplx_verify_ple = tuple(
                        captures_flat[cpos : cpos + len(_PLE_ROW_NAMES)]
                    )
                    cpos += len(_PLE_ROW_NAMES)
            self._pending_deferred_caps = pending_caps
            self._pending = (
                "widened_deferred" if use_deferred_gdn else "widened",
                before_states,
                width,
            )
            if use_deferred_gdn:
                self.deferred_gdn_rounds += 1
        else:
            rebuilt: dict[int, dict[str, Any]] = {}
            cpos = 0
            for layer_idx, arr_keys, meta in host["capture_schema"]:
                entry_cap: dict[str, Any] = dict(meta)
                for k in arr_keys:
                    entry_cap[k] = captures_flat[cpos]
                    cpos += 1
                rebuilt[layer_idx] = entry_cap
            self._pending = ("hybrid", rebuilt, width)

        del state_in

        if ticket is not None:
            ticket.finish(outputs)

        greedy_ids: mx.array | None = None
        greedy_bad: mx.array | None = None
        if read_plan == GREEDY_STEP_READ_PLAN and len(read_out) == 2:
            greedy_ids, greedy_bad = read_out[0], read_out[1]

        # Single evaluation boundary: submit the whole verify step asynchronously for
        # in-place KV donation, then sync only the tiny host-consumed outputs.
        if route != "native" and (ticket is None or ticket.kind == "fallback"):
            mx.async_eval(*outputs)
            if greedy_ids is not None and greedy_bad is not None:
                mx.eval(greedy_ids, greedy_bad, concatenated_taps)
            elif read_out:
                mx.eval(*read_out, concatenated_taps)
            else:
                mx.eval(logits, concatenated_taps)

        if route == "native":
            self.native_verify_rounds += 1
        else:
            self.compiled_verify_rounds += 1

        return VerifyStepResult(
            logits=logits[0],
            taps=concatenated_taps,
            route=route,
            greedy_ids=greedy_ids,
            greedy_bad=greedy_bad,
            read_out=read_out,
            read_plan=read_plan,
        )

    def _verify_eager(
        self,
        *,
        input_ids: mx.array,
        width: int,
        greedy: bool,
        read_plan: tuple[int, float, bool] | None,
        exact_flag: bool,
        row_stable_flag: bool,
    ) -> VerifyStepResult:
        from ..kernels.nax_verify_qmm import smode_nax_verify_scope

        taps_dict: dict[Any, Any] = dict.fromkeys(self.tap_layers)
        if self.is_widened:
            taps_dict["_reduced"] = True
        with (
            attention_phase("decode_verify"),
            model_forward_kind("target_verify"),
            exact_verify(exact_flag),
            row_stable_verify(row_stable_flag),
            self._vision_scope_factory(),
            _smode_scope(self.smode_session, "small_batch_dense_verify_scope"),
            _smode_scope(self.smode_session, "tiered_rot_kv_attention_scope"),
            smode_nax_verify_scope(self.smode_session is not None and self.is_widened),
        ):
            if self.is_widened:
                from ..models.qwen4_exp import verify_capture_scope

                before_states = snapshot_untrimmable_cache_lazy(self.cache).states
                with verify_capture_scope():
                    logits = self.text_model(input_ids, cache=self.cache, taps=taps_dict)
                concatenated_taps = mx.concatenate(
                    [self._tap_rows(taps_dict[l], l)[0] for l in self.tap_layers],
                    axis=-1,
                )
                self._pending = ("widened", before_states, width)
            else:
                _cap_backend = (
                    "linear_gdn_from_conv_tape"
                    if _hybrid_conv_tape_supported(self.inner)
                    else None
                )
                logits, captures = forward_with_gdn_capture(
                    self.text_model,
                    input_ids,
                    cache=self.cache,
                    return_hidden=False,
                    capture_backend=_cap_backend,
                    taps=taps_dict,
                )
                concatenated_taps = mx.concatenate(
                    [taps_dict[l][0] for l in self.tap_layers],
                    axis=-1,
                )
                self._pending = ("hybrid", captures, width)

        read_out = step_read(logits, read_plan) if read_plan is not None else ()
        greedy_ids = (
            read_out[0]
            if read_plan == GREEDY_STEP_READ_PLAN and len(read_out) == 2
            else None
        )
        greedy_bad = (
            read_out[1]
            if read_plan == GREEDY_STEP_READ_PLAN and len(read_out) == 2
            else None
        )
        if greedy_ids is not None and greedy_bad is not None:
            mx.eval(greedy_ids, greedy_bad, concatenated_taps)
        elif read_out:
            mx.eval(*read_out, concatenated_taps)
        else:
            mx.eval(logits, concatenated_taps)

        self.eager_verify_rounds += 1
        return VerifyStepResult(
            logits=logits[0],
            taps=concatenated_taps,
            route="eager",
            greedy_ids=greedy_ids,
            greedy_bad=greedy_bad,
            read_out=read_out,
            read_plan=read_plan,
        )

    def commit(self, keep: int, *, committed_tokens: int) -> None:
        """Commit the first ``keep`` verified rows without redundant blocking syncs."""

        if self._pending is None:
            raise RuntimeError("commit called without a pending verify step")
        kind, pending, verified = self._pending
        self._pending = None
        keep = int(keep)
        deferred_this_round = kind == "widened_deferred"
        if kind in ("widened", "widened_deferred"):
            ok = self.text_model.model.commit_verified_window(
                self.cache,
                pending,
                keep_tokens=keep,
                verified_tokens=verified,
                committed_tokens=committed_tokens,
                defer_gdn=deferred_this_round,
            )
            if not ok:
                self._pending_deferred_caps = None
                raise RuntimeError(
                    f"widened target cache could not commit {keep} of {verified} verified rows"
                )
            if deferred_this_round:
                if self._pending_deferred_caps is None:
                    raise RuntimeError("deferred GDN commit missing captured rows")
                self._deferred_prev_captures = self._pending_deferred_caps
                self._deferred_pending_keep = keep
                self._pending_deferred_caps = None
        else:
            if keep < verified:
                ok = commit_captured_prefix(self.cache, pending, keep, verified)
                if not ok:
                    raise RuntimeError(
                        f"hybrid target cache could not commit {keep} of {verified} verified rows"
                    )
                # Detach recurrent capture slices lazily into exact offset-0
                # buffers so ReplaySite never sees non-zero slice offsets into the
                # larger M-row capture buffer (prevents signature_unstable refusals
                # and releases the M-row capture buffer immediately). When conv-tape
                # replay produced slot 1 freshly, only detach conv slice (slot 0).
                for idx, entry in enumerate(self.cache):
                    if (
                        idx in pending
                        and hasattr(entry, "cache")
                        and isinstance(entry.cache, list)
                    ):
                        cap_entry = pending[idx]
                        replayed_gdn = isinstance(cap_entry, dict) and "tape" in cap_entry
                        for slot in range(len(entry.cache)):
                            if replayed_gdn and slot == 1:
                                continue
                            leaf = entry.cache[slot]
                            if isinstance(leaf, mx.array):
                                entry.cache[slot] = private_copy(leaf)
        self.length += keep
        # Schedule only tiny mutated recurrent states and scalar offsets asynchronously
        # so the GPU overlaps commit with host chain drafting / drafter propose.
        if keep < verified:
            async_leaves: list[mx.array] = []
            for entry in self.cache:
                if isinstance(entry, TensorOffsetQSACache):
                    if isinstance(entry.kv.cache[2], mx.array):
                        async_leaves.append(entry.kv.cache[2])
                elif isinstance(entry, TensorOffsetKVCache):
                    if isinstance(entry.cache[2], mx.array):
                        async_leaves.append(entry.cache[2])
                elif (
                    hasattr(entry, "cache")
                    and isinstance(entry.cache, list)
                    and not hasattr(entry, "block_size")
                ):
                    if deferred_this_round:
                        # GDN slots 0/1 stay deferred for next verify; only submit
                        # PLE extra slots (2+) if present.
                        if len(entry.cache) > 2:
                            async_leaves.extend(
                                leaf
                                for leaf in entry.cache[2:]
                                if isinstance(leaf, mx.array)
                            )
                    else:
                        async_leaves.extend(
                            leaf for leaf in entry.cache if isinstance(leaf, mx.array)
                        )
            if async_leaves:
                mx.async_eval(*async_leaves)


# ---------------------------------------------------------------------------
# Sampling helpers for single-row prefill and verify acceptance
# ---------------------------------------------------------------------------


def _sample_single_row(
    logits_1d: mx.array,
    sampler: Sampler,
    rng: np.random.Generator,
) -> int:
    vocab = int(logits_1d.shape[-1])
    if sampler.greedy:
        row_2d = logits_1d.reshape(1, vocab)
        chosen, bad = step_read(row_2d, GREEDY_STEP_READ_PLAN)
        mx.eval(chosen, bad)
        if bool(bad[0].item()):
            raise non_finite_logits_error(
                np.asarray(logits_1d.astype(mx.float32)),
                "block_draft.prefill",
            )
        return int(chosen[0].item())
    if sampler.top_k > 0:
        row = target_rows(logits_1d[None], sampler)[0]
        return int(rng.choice(row.token_ids, p=row.probs))
    probs = distribution_from_logits(
        np.asarray(logits_1d.astype(mx.float32)),
        _to_sampler_config(sampler),
    )
    return int(rng.choice(vocab, p=probs))


def _accept_verify_step(
    drafts: list[int],
    q_rows: list[SparseDistribution],
    step: VerifyStepResult,
    sampler: Sampler,
    rng: np.random.Generator,
) -> ChainOutcome:
    if sampler.greedy:
        if step.greedy_ids is not None and step.greedy_bad is not None:
            bad_np = np.asarray(step.greedy_bad, dtype=bool).reshape(-1)
            if bool(bad_np.any()):
                mx.eval(step.logits)
                raise non_finite_logits_error(
                    np.asarray(step.logits.astype(mx.float32)),
                    "block_draft.verify",
                )
            best = np.asarray(step.greedy_ids, dtype=np.int64).reshape(-1)
        else:
            best = np.asarray(mx.argmax(step.logits, axis=-1), dtype=np.int64).reshape(-1)
        accept_probs = tuple(
            1.0 if int(d) == int(best[i]) else 0.0 for i, d in enumerate(drafts)
        )
        for i, d in enumerate(drafts):
            if int(d) != int(best[i]):
                return ChainOutcome(i, int(best[i]), accept_probs)
        return ChainOutcome(len(drafts), int(best[len(drafts)]), accept_probs)

    p_rows: list[SparseDistribution] | None = None
    if step.read_out and step.read_plan is not None and step.read_plan != GREEDY_STEP_READ_PLAN:
        p_rows = sparse_distributions_from_step_read(
            step.read_out,
            step.read_plan,
            step.logits[None],
            _to_sampler_config(sampler),
        )
    if p_rows is None:
        if sampler.top_k > 0:
            p_rows = target_rows(step.logits, sampler)
        else:
            logits_np = np.asarray(step.logits.astype(mx.float32))
            cfg = _to_sampler_config(sampler)
            vocab = int(logits_np.shape[-1])
            p_rows = []
            for row_idx in range(logits_np.shape[0]):
                dense = distribution_from_logits(logits_np[row_idx], cfg)
                nz = np.flatnonzero(dense > 0).astype(np.int64, copy=False)
                p_rows.append(SparseDistribution(nz, dense[nz], vocab))
    return accept_chain(drafts, q_rows, p_rows, rng)


# ---------------------------------------------------------------------------
# Result dataclass & production entry point
# ---------------------------------------------------------------------------


@dataclass
class BlockDraftGenerationResult(Mapping[str, Any]):
    """Output and full telemetry of one :func:`generate_block_draft` request.

    Implements ``Mapping`` so callers may inspect fields either as dataclass
    attributes (``result.tokens``, ``result.tokens_per_round``) or via
    dictionary access (``result["tokens"]``, ``result.to_dict()``).
    """

    tokens: list[int]
    text: str
    finish_reason: str
    prompt_tokens: int
    generated_tokens: int
    ttft_s: float
    prefill_s: float
    decode_s: float
    total_s: float
    tokens_per_second: float
    rounds: int
    accepted_drafts: int
    accepted_per_round: float
    tokens_per_round: float
    accepted_histogram: list[int]
    propose_ms_per_round: float
    verify_ms_per_round: float
    commit_ms_per_round: float
    propose_s: float
    verify_s: float
    commit_s: float
    native_propose_rounds: int
    compiled_propose_rounds: int
    eager_propose_rounds: int
    native_verify_rounds: int
    compiled_verify_rounds: int
    eager_verify_rounds: int
    exactness_class: str
    block_size: int
    head: str
    quant_bits: int | None = None
    vision_active: bool = False
    rope_delta: int | None = None
    smode_receipt: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        if key in self.__dataclass_fields__:
            return getattr(self, key)
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self.__dataclass_fields__)

    def __len__(self) -> int:
        return len(self.__dataclass_fields__)


def _decode_text(tokenizer: Any, tokens: list[int], stop_ids: frozenset[int]) -> str:
    if tokenizer is None or not hasattr(tokenizer, "decode"):
        return ""
    stripped = list(tokens)
    while stripped and stripped[-1] in stop_ids:
        stripped.pop()
    if not stripped:
        return ""
    try:
        return str(tokenizer.decode(stripped))
    except Exception:
        return ""


def _default_stop_ids(tokenizer: Any) -> frozenset[int]:
    if tokenizer is None:
        return frozenset()
    ids: set[int] = set()
    for attr in ("eos_token_id", "pad_token_id"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int):
            ids.add(val)
    extra = getattr(tokenizer, "eos_token_ids", None)
    if isinstance(extra, (list, tuple, set, frozenset)):
        ids.update(int(x) for x in extra if isinstance(x, int))
    return frozenset(ids)


def generate_block_draft(
    rt: Any,
    prompt_ids: Sequence[int],
    *,
    drafter_rt: FastBlockDrafterRuntime,
    sampler: Sampler | SamplerConfig,
    max_tokens: int,
    seed: int = 0,
    stop_token_ids: Sequence[int] | set[int] | frozenset[int] | None = None,
    token_callback: Callable[[list[int]], None] | None = None,
    vision_splice: Any | None = None,
    smode_session: Any | None = None,
    compiled_verify: bool | None = None,
    native_verify: bool | None = None,
    verify_quiet: bool | None = None,
    propose_quiet: bool = False,
) -> BlockDraftGenerationResult:
    """Generate tokens using a compiled/native block drafter serving lane."""

    started_all = time.perf_counter()
    spec = drafter_rt.spec
    draft_sampler = _to_sampler(sampler)
    rng = np.random.default_rng(int(seed))
    stop_ids = (
        _default_stop_ids(getattr(rt, "tokenizer", None))
        if stop_token_ids is None
        else frozenset(int(t) for t in stop_token_ids)
    )
    max_tokens = max(0, int(max_tokens))
    quant_info = drafter_rt.quantization_info
    quant_bits = int(quant_info["bits"]) if quant_info is not None else None
    exactness = _exactness_class(draft_sampler, smode_session)

    if max_tokens == 0:
        return BlockDraftGenerationResult(
            tokens=[],
            text="",
            finish_reason="length",
            prompt_tokens=len(prompt_ids),
            generated_tokens=0,
            ttft_s=0.0,
            prefill_s=0.0,
            decode_s=0.0,
            total_s=0.0,
            tokens_per_second=0.0,
            rounds=0,
            accepted_drafts=0,
            accepted_per_round=0.0,
            tokens_per_round=0.0,
            accepted_histogram=[0] * (spec.drafts_per_block + 1),
            propose_ms_per_round=0.0,
            verify_ms_per_round=0.0,
            commit_ms_per_round=0.0,
            propose_s=0.0,
            verify_s=0.0,
            commit_s=0.0,
            native_propose_rounds=0,
            compiled_propose_rounds=0,
            eager_propose_rounds=0,
            native_verify_rounds=0,
            compiled_verify_rounds=0,
            eager_verify_rounds=0,
            exactness_class=exactness,
            block_size=int(spec.block_size),
            head=spec.head.value,
            quant_bits=quant_bits,
            vision_active=vision_splice is not None,
            rope_delta=None,
            smode_receipt=(
                smode_session.receipt()
                if smode_session is not None and callable(getattr(smode_session, "receipt", None))
                else None
            ),
        )

    adapter = BlockDraftTargetAdapter(
        rt,
        tap_layers=spec.tap_layers,
        block_size=spec.block_size,
        vision_splice=vision_splice,
        smode_session=smode_session,
        compiled_verify=compiled_verify,
        native_verify=native_verify,
        verify_quiet=verify_quiet,
    )

    tap_tail = (
        len(prompt_ids)
        if spec.context_window is None
        else min(len(prompt_ids), int(spec.context_window))
    )
    prefill_started = time.perf_counter()
    last_logits, prompt_taps = adapter.prefill(
        prompt_ids,
        tail=tap_tail,
        reserve_tokens=max_tokens + spec.block_size,
    )
    first_token = _sample_single_row(last_logits, draft_sampler, rng)
    prefill_s = time.perf_counter() - prefill_started
    ttft_s = time.perf_counter() - started_all

    tokens: list[int] = [int(first_token)]
    stopped = int(first_token) in stop_ids
    if token_callback is not None and not stopped:
        token_callback([int(first_token)])

    propose_native_start = drafter_rt.propose_native
    propose_compiled_start = drafter_rt.propose_compiled
    propose_eager_start = drafter_rt.propose_eager

    rounds = 0
    accepted_counts: list[int] = []
    width_counts: dict[int, int] = {}
    propose_s = 0.0
    verify_s = 0.0
    commit_s = 0.0
    decode_started = time.perf_counter()

    can_fused_round = (
        draft_sampler.greedy
        and adapter._can_compile_verify
        and adapter.is_widened
        and adapter._deferred_gdn_enabled
        and drafter_rt._compiled_enabled
        and spec.context_window is not None
        and int(prompt_taps.shape[0]) > 0
        and not _needs_qwen4_sidecar_aux(adapter.text_model)
        and mx.default_device() == mx.gpu
        and _env_flag(_FUSED_ROUND_ENV, default=True)
    )

    dynamic_width_on = (
        int(spec.block_size) == 8
        and adapter.is_widened
        and (not draft_sampler.greedy)
        and _env_flag(_DYNAMIC_WIDTH_ENV, default=True)
    )
    width_ema_key = "smode" if smode_session is not None else "lossless"
    width_ema_store = getattr(rt, _WIDTH_EMA_ATTR, None)
    if not isinstance(width_ema_store, dict):
        width_ema_store = {}
        try:
            setattr(rt, _WIDTH_EMA_ATTR, width_ema_store)
        except Exception:
            pass
    width_ema = width_ema_store.get(width_ema_key)
    if not isinstance(width_ema, dict):
        width_ema = {
            "v4": 9.9 if smode_session is not None else 10.9,
            "v8": 13.8 if smode_session is not None else 14.8,
            "fixed": 2.45,
        }
        width_ema_store[width_ema_key] = width_ema
    ema_accepted = 5.0

    if len(tokens) < max_tokens and not stopped:
        ring = drafter_rt.new_ring(
            initial_capacity=(
                len(prompt_ids) + max_tokens + spec.block_size
                if spec.context_window is None
                else None
            ),
            dtype=prompt_taps.dtype if int(prompt_taps.shape[0]) > 0 else None,
            headroom=int(spec.block_size) if can_fused_round else 0,
        )
        if int(prompt_taps.shape[0]) > 0:
            drafter_rt.observe(
                ring,
                prompt_taps,
                position=adapter.length - int(prompt_taps.shape[0]),
                sync=True,
            )

        candidates_arg = (
            draft_sampler.top_k if draft_sampler.top_k > 0 else min(64, spec.vocab_size)
        )
        anchor = int(first_token)

        if can_fused_round:
            block_size = int(spec.block_size)
            tap_dim = len(spec.tap_layers) * int(adapter.hidden_size)
            last_taps_3d = mx.zeros((1, block_size, tap_dim), dtype=prompt_taps.dtype)
            mx.eval(last_taps_3d)
            last_pos = int(ring.end)

            while len(tokens) < max_tokens and not stopped:
                position = int(adapter.length)
                width_counts[block_size] = width_counts.get(block_size, 0) + 1
                t_rd = time.perf_counter()
                block_ids, greedy_ids, greedy_bad, new_taps, _route = (
                    adapter.fused_round_greedy(
                        drafter_rt=drafter_rt,
                        ring=ring,
                        prev_taps_3d=last_taps_3d,
                        prev_pos=last_pos,
                        anchor=anchor,
                        pos=position,
                        candidates=candidates_arg,
                        committed_tokens=len(tokens),
                    )
                )
                bad_np = np.asarray(greedy_bad, dtype=bool).reshape(-1)
                if bool(bad_np.any()):
                    raise NonFiniteLogitsError("non-finite logits in block_draft.round")
                block_np = np.asarray(block_ids, dtype=np.int64).reshape(-1)
                best_np = np.asarray(greedy_ids, dtype=np.int64).reshape(-1)
                active_drafts = [int(x) for x in block_np[1:]]
                accepted = len(active_drafts)
                next_token = int(best_np[accepted])
                for i, d in enumerate(active_drafts):
                    if d != int(best_np[i]):
                        accepted = i
                        next_token = int(best_np[i])
                        break
                verify_s += time.perf_counter() - t_rd

                keep = accepted + 1
                produced = [*active_drafts[:accepted], next_token]
                emitted_chunk: list[int] = []
                for tok in produced:
                    if len(tokens) >= max_tokens:
                        break
                    tok_int = int(tok)
                    tokens.append(tok_int)
                    if tok_int in stop_ids:
                        stopped = True
                        break
                    emitted_chunk.append(tok_int)

                if token_callback is not None and emitted_chunk:
                    token_callback(emitted_chunk)

                rounds += 1
                accepted_counts.append(accepted)

                t2 = time.perf_counter()
                adapter.commit(keep, committed_tokens=len(tokens))
                last_taps_3d = new_taps.reshape(1, block_size, tap_dim)
                last_pos = position
                ring.end = position + keep
                if (
                    ring.bounded
                    and ring.window is not None
                    and (ring.end - ring.start) > ring.window
                ):
                    ring.start = ring.end - ring.window
                commit_s += time.perf_counter() - t2
                anchor = next_token
        else:
            while len(tokens) < max_tokens and not stopped:
                t0 = time.perf_counter()
                proposal = drafter_rt.propose(
                    ring,
                    anchor,
                    candidates=candidates_arg,
                    quiet=propose_quiet,
                )
                drafts, q_rows = draft_chain(proposal, draft_sampler, rng)
                dt_prop = time.perf_counter() - t0
                propose_s += dt_prop

                verify_width = int(spec.block_size)
                if dynamic_width_on and rounds >= 3 and ema_accepted < 2.4:
                    verify_width = _choose_dynamic_verify_width(
                        proposal,
                        drafts,
                        block_size=int(spec.block_size),
                        remaining_tokens=max_tokens - len(tokens),
                        cost_short_ms=float(width_ema["fixed"]) + float(width_ema["v4"]),
                        cost_full_ms=float(width_ema["fixed"]) + float(width_ema["v8"]),
                        temperature=float(draft_sampler.temperature),
                        short_width=4,
                    )
                active_drafts = drafts[: verify_width - 1]
                active_q_rows = q_rows[: verify_width - 1]
                width_counts[verify_width] = width_counts.get(verify_width, 0) + 1

                block = [anchor, *active_drafts]
                position = adapter.length
                t1 = time.perf_counter()
                step = adapter.verify(
                    block,
                    sampler=draft_sampler,
                    committed_tokens=len(tokens),
                )
                outcome = _accept_verify_step(
                    active_drafts, active_q_rows, step, draft_sampler, rng
                )
                dt_ver = time.perf_counter() - t1
                verify_s += dt_ver

                keep = outcome.accepted + 1
                produced = [*active_drafts[: outcome.accepted], int(outcome.next_token)]
                emitted_chunk = []
                for tok in produced:
                    if len(tokens) >= max_tokens:
                        break
                    tok_int = int(tok)
                    tokens.append(tok_int)
                    if tok_int in stop_ids:
                        stopped = True
                        break
                    emitted_chunk.append(tok_int)

                if token_callback is not None and emitted_chunk:
                    token_callback(emitted_chunk)

                rounds += 1
                accepted_counts.append(int(outcome.accepted))
                if verify_width == 4 and int(outcome.accepted) >= 3:
                    ema_accepted = 5.0
                else:
                    ema_accepted = 0.65 * ema_accepted + 0.35 * float(outcome.accepted)

                need_next_round = len(tokens) < max_tokens and not stopped
                t2 = time.perf_counter()
                adapter.commit(keep, committed_tokens=len(tokens))
                if need_next_round:
                    drafter_rt.observe(ring, step.taps[:keep], position=position, sync=False)
                dt_com = time.perf_counter() - t2
                commit_s += dt_com
                if dynamic_width_on and step.route == "native":
                    ver_ms = dt_ver * 1000.0
                    if verify_width == 4 and 4.0 <= ver_ms <= 30.0:
                        width_ema["v4"] = 0.85 * float(width_ema["v4"]) + 0.15 * ver_ms
                    elif verify_width == 8 and 6.0 <= ver_ms <= 40.0:
                        width_ema["v8"] = 0.85 * float(width_ema["v8"]) + 0.15 * ver_ms
                    fixed_ms = (dt_prop + dt_com) * 1000.0
                    if 0.5 <= fixed_ms <= 15.0:
                        width_ema["fixed"] = 0.85 * float(width_ema["fixed"]) + 0.15 * fixed_ms
                anchor = int(outcome.next_token)

    adapter.flush_deferred_gdn()
    decode_s = time.perf_counter() - decode_started
    if smode_session is not None:
        compress_gdn = getattr(smode_session, "compress_gdn_states_dv", None)
        if callable(compress_gdn):
            compress_gdn(adapter.cache, stage="post_decode")

    total_s = time.perf_counter() - started_all
    generated = len(tokens)
    accepted_arr = np.asarray(accepted_counts, dtype=np.int64)
    accepted_drafts = int(accepted_arr.sum()) if rounds else 0
    histogram = (
        np.bincount(accepted_arr, minlength=spec.drafts_per_block + 1).tolist()
        if rounds
        else [0] * (spec.drafts_per_block + 1)
    )
    decode_tokens = max(0, generated - 1)
    tps = (
        float(decode_tokens) / decode_s
        if decode_s > 0 and decode_tokens > 0
        else (float(generated) / total_s if total_s > 0 else 0.0)
    )

    smode_receipt = (
        smode_session.receipt()
        if smode_session is not None and callable(getattr(smode_session, "receipt", None))
        else None
    )

    return BlockDraftGenerationResult(
        tokens=tokens,
        text=_decode_text(getattr(rt, "tokenizer", None), tokens, stop_ids),
        finish_reason="stop" if stopped else "length",
        prompt_tokens=len(prompt_ids),
        generated_tokens=generated,
        ttft_s=round(ttft_s, 6),
        prefill_s=round(prefill_s, 6),
        decode_s=round(decode_s, 6),
        total_s=round(total_s, 6),
        tokens_per_second=round(tps, 3),
        rounds=rounds,
        accepted_drafts=accepted_drafts,
        accepted_per_round=round(float(accepted_drafts) / max(1, rounds), 4),
        tokens_per_round=round(float(accepted_drafts + rounds) / max(1, rounds), 4)
        if rounds
        else 0.0,
        accepted_histogram=histogram,
        propose_ms_per_round=round(1000.0 * propose_s / max(1, rounds), 3),
        verify_ms_per_round=round(1000.0 * verify_s / max(1, rounds), 3),
        commit_ms_per_round=round(1000.0 * commit_s / max(1, rounds), 3),
        propose_s=round(propose_s, 6),
        verify_s=round(verify_s, 6),
        commit_s=round(commit_s, 6),
        native_propose_rounds=int(drafter_rt.propose_native - propose_native_start),
        compiled_propose_rounds=int(drafter_rt.propose_compiled - propose_compiled_start),
        eager_propose_rounds=int(drafter_rt.propose_eager - propose_eager_start),
        native_verify_rounds=int(adapter.native_verify_rounds),
        compiled_verify_rounds=int(adapter.compiled_verify_rounds),
        eager_verify_rounds=int(adapter.eager_verify_rounds),
        exactness_class=exactness,
        block_size=int(spec.block_size),
        head=spec.head.value,
        quant_bits=quant_bits,
        vision_active=vision_splice is not None,
        rope_delta=adapter.rope_delta,
        smode_receipt=smode_receipt,
        extra={
            "deferred_gdn_rounds": int(adapter.deferred_gdn_rounds),
            "fused_round_rounds": int(adapter.fused_round_rounds),
            "fused_round_native_rounds": int(adapter.fused_round_native_rounds),
            "verify_width_counts": dict(width_counts),
        },
    )


__all__ = [
    "BLOCK_DRAFTER_ENV",
    "BlockDraftGenerationResult",
    "BlockDraftTargetAdapter",
    "DEFAULT_BLOCK_DRAFTER_SUBDIR",
    "ROUND_SITE",
    "VERIFY_COMPILED_SWITCH",
    "VERIFY_NATIVE_SWITCH",
    "VERIFY_SITE",
    "VerifyStepResult",
    "generate_block_draft",
    "load_or_cached_block_drafter",
    "resolve_block_drafter_path",
]
