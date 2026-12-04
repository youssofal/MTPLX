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
VERIFY_NATIVE_SWITCH = "MTPLX_BLOCK_DRAFTER_VERIFY_NATIVE"
VERIFY_COMPILED_SWITCH = "MTPLX_BLOCK_DRAFTER_VERIFY_COMPILED"
PREFILL_CHUNK = 2048

_DISABLED_VALUES = frozenset({"0", "off", "false", "no", "none", "disabled"})
_AUTO_VALUES = frozenset({"", "1", "on", "true", "yes", "auto"})
_CACHE_ATTR = "_mtplx_block_drafter_cache"
_VERIFY_SITE_ATTR = "_mtplx_block_draft_verify_site"
_GDN_ROW_NAMES = ("qkv", "q", "k", "v", "a", "b")
_PLE_ROW_NAMES = ("ple_hidden", "ple_ids")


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
    use_compact_head: bool = True,
) -> FastBlockDrafterRuntime:
    """Load (or return cached) :class:`FastBlockDrafterRuntime` validated against ``rt``.

    Defaults to 4-bit quantization unless ``quant_bits`` or
    ``MTPLX_BLOCK_DRAFTER_BITS`` overrides (``0``/``16`` keeps high precision).
    Fails closed via ``spec.check_target(...)`` if the checkpoint does not match
    the loaded target model.
    """

    resolved = Path(path).expanduser().resolve()
    text_model_pre = _text_model_of(rt)
    args_pre = getattr(text_model_pre, "args", None)
    hc_pre = int(getattr(args_pre, "hc_count", 1) or 1)
    hidden_pre = int(getattr(args_pre, "hidden_size", 0) or 0)
    auto_default_bits = 8 if (hc_pre > 1 and 0 < hidden_pre <= 2560) else 4
    effective_bits = resolve_quant_bits(
        quant_bits,
        default_bits=auto_default_bits,
        respect_env=True,
    )
    cache_key = (
        str(resolved),
        effective_bits,
        int(quant_group_size),
        bool(quantize_selector),
        bool(use_compact_head),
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
    text_model = _text_model_of(rt)
    head = TargetHead(text_model)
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
    if use_compact_head:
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
    site.pin_before_each_recording(_engine_sites.persistent_operands)
    try:
        object.__setattr__(rt, _VERIFY_SITE_ATTR, site)
    except Exception:
        setattr(rt, _VERIFY_SITE_ATTR, site)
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
        self._rope_delta_arr: mx.array | None = (
            as_rope_delta(self.rope_delta) if self.rope_delta is not None else None
        )
        if self._rope_delta_arr is not None:
            mx.eval(self._rope_delta_arr)

        self.cache: list[Any] = []
        self.length: int = 0
        self._pending: tuple[str, Any, int] | None = None

        self._can_compile_verify = False
        self._state_plan: list[tuple[int, str, int]] = []
        self._shadow: list[Any] | None = None
        self._compiled_programs: dict[tuple[Any, ...], tuple[Any, dict[str, Any]]] = {}
        self._verify_site: ReplaySite | None = None

        # Telemetry counters
        self.native_verify_rounds: int = 0
        self.compiled_verify_rounds: int = 0
        self.eager_verify_rounds: int = 0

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
                taps = (
                    dict.fromkeys(self.tap_layers)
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

        promoted_reserve = max(self.block_size * 2, min(int(reserve_tokens), 1024))
        _promoted, failures = promote_kv_cache_offsets(
            self.cache,
            reserve_tokens=promoted_reserve,
            preserve_paged=True,
        )
        if failures:
            return

        if self.rope_delta is not None:
            stamp_rope_delta(self.cache, self.rope_delta)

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

    def _ensure_verify_capacity(self, width: int) -> bool:
        grew = False
        for idx, kind, _n in self._state_plan:
            entry = self.cache[idx]
            if kind == "qsa":
                needed = entry.size() + int(width)
                if needed > entry.capacity:
                    entry.ensure_capacity(needed + max(256, int(width) * 16))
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
                    entry.ensure_capacity(needed + max(256, int(width) * 16))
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
        read_plan: tuple[int, float, bool] | None,
        exact_flag: bool,
        row_stable_flag: bool,
        smode_tag: str,
    ) -> tuple[Any, dict[str, Any]]:
        key = (
            int(width),
            self.tap_layers,
            bool(use_aux),
            bool(use_rope_delta),
            read_plan,
            bool(exact_flag),
            bool(row_stable_flag),
            smode_tag,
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
        hc_count = self.hc_count
        hidden_size = self.hidden_size
        is_widened = self.is_widened
        plan = list(self._state_plan)
        host: dict[str, Any] = {
            "adapter_ref": weakref.ref(self),
            "capture_schema": None,
            "capture_leaf_count": 0,
            "read_leaf_count": 0,
        }

        def verify_step(input_ids: mx.array, *args: mx.array):
            adapter = host["adapter_ref"]()
            if adapter is None or adapter._shadow is None:
                raise RuntimeError("block_draft verify traced without live shadow cache")
            shadow = adapter._shadow
            rem = list(args)
            compiled_aux = rem.pop(0) if use_aux else None
            rope_delta = rem.pop(0) if use_rope_delta else None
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

            taps_dict: dict[int, Any] = {layer_idx: None for layer_idx in tap_layers}
            if is_widened:
                from ..models.qwen4_exp import (
                    compiled_verify_ple_scope,
                    verify_capture_scope,
                )

                with (
                    attention_phase("decode_verify"),
                    model_forward_kind("target_verify"),
                    exact_verify(exact_flag),
                    row_stable_verify(row_stable_flag),
                    compiled_step_body(),
                    verify_capture_scope(),
                    compiled_verify_ple_scope(compiled_aux),
                ):
                    logits = text_model(input_ids, cache=shadow, taps=taps_dict)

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
                            f"block_draft widened verify missing GDN rows at layer {idx}"
                        )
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

    def _resolve_read_plan(self, sampler: Sampler) -> tuple[int, float, bool] | None:
        if sampler.greedy:
            return GREEDY_STEP_READ_PLAN
        return step_read_plan(_to_sampler_config(sampler))

    def _verify_is_quiet(
        self, site: ReplaySite, committed_tokens: int, family: Any
    ) -> bool:
        if self._verify_quiet_override is not None:
            return bool(self._verify_quiet_override)
        return site.quiet_start(int(committed_tokens), family)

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
                self._can_compile_verify = False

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
        inputs = [*prefix_args, *state_in]

        n_state = len(state_in)
        cap_sig = self._cache_capacity_signature()
        family = (
            int(width),
            self.tap_layers,
            bool(use_aux),
            bool(use_rope_delta),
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
            quiet = self._verify_is_quiet(site, committed_tokens, family)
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
        with (
            compiled_dispatch(identity),
            _smode_scope(self.smode_session, "small_batch_dense_verify_scope"),
        ):
            if ticket is not None and ticket.native:
                outputs = ticket.outputs
                route = "native"
            else:
                try:
                    outputs = fn(*inputs)
                except Exception as exc:
                    if ticket is not None:
                        ticket.abandon(
                            f"exception:{type(exc).__name__}", repr(exc)[:200]
                        )
                    raise
                route = "compiled"

        del inputs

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
            for idx, has_ple in host["capture_schema"]:
                self.cache[idx]._mtplx_verify_rows = tuple(
                    captures_flat[cpos : cpos + len(_GDN_ROW_NAMES)]
                )
                cpos += len(_GDN_ROW_NAMES)
                if has_ple:
                    self.cache[idx]._mtplx_verify_ple = tuple(
                        captures_flat[cpos : cpos + len(_PLE_ROW_NAMES)]
                    )
                    cpos += len(_PLE_ROW_NAMES)
            self._pending = ("widened", before_states, width)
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
        taps_dict: dict[int, Any] = dict.fromkeys(self.tap_layers)
        with (
            attention_phase("decode_verify"),
            model_forward_kind("target_verify"),
            exact_verify(exact_flag),
            row_stable_verify(row_stable_flag),
            self._vision_scope_factory(),
            _smode_scope(self.smode_session, "small_batch_dense_verify_scope"),
            _smode_scope(self.smode_session, "tiered_rot_kv_attention_scope"),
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
        if kind == "widened":
            ok = self.text_model.model.commit_verified_window(
                self.cache,
                pending,
                keep_tokens=keep,
                verified_tokens=verified,
                committed_tokens=committed_tokens,
            )
            if not ok:
                raise RuntimeError(
                    f"widened target cache could not commit {keep} of {verified} verified rows"
                )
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
    propose_s = 0.0
    verify_s = 0.0
    commit_s = 0.0
    decode_started = time.perf_counter()

    if len(tokens) < max_tokens and not stopped:
        ring = drafter_rt.new_ring(
            initial_capacity=(
                len(prompt_ids) + max_tokens + spec.block_size
                if spec.context_window is None
                else None
            ),
            dtype=prompt_taps.dtype if int(prompt_taps.shape[0]) > 0 else None,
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

        while len(tokens) < max_tokens and not stopped:
            t0 = time.perf_counter()
            proposal = drafter_rt.propose(
                ring,
                anchor,
                candidates=candidates_arg,
                quiet=propose_quiet,
            )
            drafts, q_rows = draft_chain(proposal, draft_sampler, rng)
            propose_s += time.perf_counter() - t0

            block = [anchor, *drafts]
            position = adapter.length
            t1 = time.perf_counter()
            step = adapter.verify(
                block,
                sampler=draft_sampler,
                committed_tokens=len(tokens),
            )
            outcome = _accept_verify_step(drafts, q_rows, step, draft_sampler, rng)
            verify_s += time.perf_counter() - t1

            keep = outcome.accepted + 1
            produced = [*drafts[: outcome.accepted], int(outcome.next_token)]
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
            accepted_counts.append(int(outcome.accepted))

            need_next_round = len(tokens) < max_tokens and not stopped
            t2 = time.perf_counter()
            adapter.commit(keep, committed_tokens=len(tokens))
            if need_next_round:
                drafter_rt.observe(ring, step.taps[:keep], position=position, sync=False)
            commit_s += time.perf_counter() - t2
            anchor = int(outcome.next_token)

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
    )


__all__ = [
    "BLOCK_DRAFTER_ENV",
    "BlockDraftGenerationResult",
    "BlockDraftTargetAdapter",
    "DEFAULT_BLOCK_DRAFTER_SUBDIR",
    "VERIFY_COMPILED_SWITCH",
    "VERIFY_NATIVE_SWITCH",
    "VERIFY_SITE",
    "VerifyStepResult",
    "generate_block_draft",
    "load_or_cached_block_drafter",
    "resolve_block_drafter_path",
]
