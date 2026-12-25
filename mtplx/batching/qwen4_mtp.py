"""Dispatch one compiled Qwen4 MTP round at a scheduler cancellation boundary."""

from __future__ import annotations

import logging
import os
import time
import weakref
from collections import OrderedDict

import mlx.core as mx

from .. import compact_vocab_guard, rehearsal
from ..compile_state import compiled_dispatch_scope
from ..constrained import allowed_next
from ..context_copy import context_copy_batched_enabled, context_copy_enabled
from ..engine import runtime, sites, sites_qwen4
from ..engine.contracts import StopReason
from ..engine.site import room_for_check_copies
from ..models.qwen4_exp import BatchedQSACache, PagedBatchedQSACache, free_list_room, recurrent_bytes
from . import penalties
from .qwen4_mtp_graph import RoundGraph
from .qwen4_mtp_ir import reuse_draft_banks, reuse_recurrent_state, reuse_round_state
from .v3_scheduler import V3DecodeStepResult

_LOG = logging.getLogger(__name__)
_STOP = (StopReason.NONE, StopReason.EOS, StopReason.MAX_TOKENS, StopReason.CANCELLED)

AR_BATCH_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)


def ar_batch_bucket(n: int) -> int:
    """Round active AR batch size ``n`` up to the next compiled bucket."""
    n_i = max(1, int(n))
    for bucket in AR_BATCH_BUCKETS:
        if n_i <= bucket:
            return bucket
    return AR_BATCH_BUCKETS[-1]


def full_batch_mask(n: int) -> int:
    """Unsigned ``n``-bit mask (64-bit safe in Python and C++ ``uint64_t``)."""
    n_i = int(n)
    if n_i <= 0:
        return 0
    if n_i >= 64:
        return (1 << 64) - 1
    return (1 << n_i) - 1


def unpad_ar_target_cache(target, n_real):
    """Trim the spare rows a plain step left behind the ``n_real`` agents. Returns whether there were any."""
    trimmed = False
    for entry in target or ():
        if entry is None or getattr(entry, "is_paged", False):
            continue
        if hasattr(entry, "offsets"):
            for attr in ("keys", "values", "raw_keys", "pooled"):
                arr = getattr(entry, attr, None)
                if arr is not None and int(arr.shape[0]) > n_real:
                    setattr(entry, attr, mx.contiguous(arr[:n_real]))
                    trimmed = True
        elif hasattr(entry, "cache"):
            leaves = entry.cache
            for idx, arr in enumerate(leaves):
                if arr is not None and int(arr.shape[0]) > n_real:
                    leaves[idx] = mx.contiguous(arr[:n_real])
                    trimmed = True
    return trimmed


def _ensure_ar_padded_target(target, layers, n_real, bucket_n, *, is_paged, eos_id=0):
    """Pad active target caches once from ``n_real`` to ``bucket_n`` for bucketed AR.

    Paged QSA pools are ``[POOL_CAP, ...]`` and stay completely untouched; only
    linear GDN/PLE arrays (and contiguous QSA banks when unpaged) pad axis 0.
    Subsequent rounds at the same ``bucket_n`` reuse the padded buffers in place.
    """
    if bucket_n <= n_real:
        return
    for layer, entry in zip(layers, target):
        if entry is None:
            continue
        if layer.is_linear:
            leaves = entry.cache
            for idx, arr in enumerate(leaves):
                if arr is None:
                    continue
                cur_b = int(arr.shape[0])
                if cur_b == bucket_n:
                    continue
                if cur_b < bucket_n:
                    pad_rows = bucket_n - cur_b
                    if idx == 3 and arr.dtype == mx.int64:
                        pad_arr = mx.full((pad_rows, *arr.shape[1:]), int(eos_id), dtype=arr.dtype)
                    else:
                        pad_arr = mx.zeros((pad_rows, *arr.shape[1:]), dtype=arr.dtype)
                    leaves[idx] = mx.contiguous(mx.concatenate([arr, pad_arr], axis=0))
                else:
                    leaves[idx] = mx.contiguous(arr[:bucket_n])
        elif not is_paged:
            for attr in ("keys", "values", "raw_keys", "pooled"):
                arr = getattr(entry, attr, None)
                if arr is None:
                    continue
                cur_b = int(arr.shape[0])
                if cur_b == bucket_n:
                    continue
                if cur_b < bucket_n:
                    pad_arr = mx.zeros((bucket_n - cur_b, *arr.shape[1:]), dtype=arr.dtype)
                    setattr(entry, attr, mx.contiguous(mx.concatenate([arr, pad_arr], axis=0)))
                else:
                    setattr(entry, attr, mx.contiguous(arr[:bucket_n]))


def _paged_target_support(target, layers):
    """Validate paged COW QSA caches for native replay; fail closed on unsupported variants."""
    any_paged = False
    for entry, layer in zip(target, layers):
        if layer.is_linear or entry is None:
            continue
        if getattr(entry, "is_paged", False):
            any_paged = True
            if not isinstance(entry, PagedBatchedQSACache):
                return True, "paged_cow_unsupported"
            if getattr(entry, "kv_i8", None) is not None:
                return True, "paged_cow_kv_i8"
            if (
                entry.k_pages is None
                or entry.v_pages is None
                or entry.raw_pages is None
                or entry.pooled_pages is None
            ):
                return True, "paged_cow_unallocated"
            if (
                entry.k_pages.dtype not in (mx.bfloat16, mx.float16)
                or entry.v_pages.dtype != entry.k_pages.dtype
            ):
                return True, "paged_cow_dtype"
            if entry.page_size < entry.ratio or (entry.page_size % entry.ratio) != 0:
                return True, "paged_cow_geometry"
        elif any_paged:
            return True, "paged_cow_mixed_layout"
    return any_paged, None


def request_stats(slot):
    """Only sealed Metal replays count as native. AR and compiled MLX stay visible."""
    receipt = slot.metadata["qwen4_mtp_receipt"]
    total = int(slot.decode_rounds_run)
    # A lookup can be cancelled before the first round publishes.
    rounds = receipt.get("rounds", 0)
    skipped = receipt.get("copy_rounds", 0)
    ar_rounds = receipt.get("ar_rounds", 0)
    # A mixed row substitutes its candidate after the batch draft has run.
    copied = skipped - receipt.get("copy_cancelled", 0) + receipt.get("copy_substitutions", 0)
    declines = {key: v for key, v in receipt.items() if key.startswith("decline.")}
    if total > rounds:
        declines["qwen4_batch_ar"] = total - rounds
    ssd_draft_ns = int(receipt.get("ssd_draft_ns", 0))
    ssd_verify_ns = int(receipt.get("ssd_verify_ns", 0))
    ssd_copy_verify_ns = int(receipt.get("ssd_copy_verify_ns", 0))
    ssd_ar_verify_ns = int(receipt.get("ssd_ar_verify_ns", 0))
    ssd_bridge_ns = int(receipt.get("ssd_bridge_ns", 0))
    ssd_copy_bridge_ns = int(receipt.get("ssd_copy_bridge_ns", 0))
    ssd_ar_bridge_ns = int(receipt.get("ssd_ar_bridge_ns", 0))
    sep_draft_ns = int(receipt.get("sep_draft_ns", 0))
    sep_verify_ns = int(receipt.get("sep_verify_ns", 0))
    sep_round_ns = int(receipt.get("sep_round_ns", 0))
    sep_bridge_ns = int(receipt.get("sep_bridge_ns", 0))
    sep_compile_ns = int(receipt.get("sep_compile_ns", 0))
    sep_cold_ns = int(receipt.get("sep_cold_ns", 0))
    draft_ns = ssd_draft_ns + sep_draft_ns
    verify_ns = ssd_verify_ns + ssd_copy_verify_ns + ssd_ar_verify_ns + sep_verify_ns
    bridge_ns = ssd_bridge_ns + ssd_copy_bridge_ns + ssd_ar_bridge_ns + sep_bridge_ns
    pair_host_ns = max(
        0, int(receipt.get("ssd_pair_ns", 0)) - ssd_draft_ns - ssd_bridge_ns - ssd_verify_ns
    )
    copy_host_ns = max(
        0, int(receipt.get("ssd_copy_step_ns", 0)) - ssd_copy_bridge_ns - ssd_copy_verify_ns
    )
    ar_host_ns = max(
        0, int(receipt.get("ssd_ar_step_ns", 0)) - ssd_ar_bridge_ns - ssd_ar_verify_ns
    )
    step_host_ns = pair_host_ns + copy_host_ns + ar_host_ns
    encode_ns = int(receipt.get("ssd_encode_ns", 0))
    wait_ns = int(receipt.get("ssd_wait_ns", 0))
    native_exec_ns = ssd_draft_ns + ssd_verify_ns + ssd_copy_verify_ns + ssd_ar_verify_ns
    engine_other_ns = max(0, native_exec_ns - encode_ns - wait_ns)
    cold_ns = sep_cold_ns + sep_compile_ns
    shared_equiv = sum(
        v / int(k[6:])
        for k, v in receipt.items()
        if k.startswith("batch_") and k[6:].isdigit() and int(k[6:]) > 0
    )
    experienced_ns = {
        "draft": draft_ns,
        "bridge": bridge_ns,
        "verify": verify_ns,
        "fused_round": sep_round_ns,
        "step_host": step_host_ns,
        "encode": encode_ns,
        "wait": wait_ns,
        "engine_other": engine_other_ns,
        "compile": sep_compile_ns,
        "cold_fallback": cold_ns,
    }
    phases = {
        "basis": "host_monotonic_no_gpu_clock",
        "rounds": rounds,
        "shared_rounds_equiv": round(shared_equiv, 4),
        "experienced_s": {k: v / 1e9 for k, v in experienced_ns.items()},
        "server_share_s": {
            "draft": int(receipt.get("draft_share_ns", 0)) / 1e9,
            "bridge": int(receipt.get("bridge_share_ns", 0)) / 1e9,
            "verify": int(receipt.get("verify_share_ns", 0)) / 1e9,
            "step": int(receipt.get("step_share_ns", 0)) / 1e9,
            "cold": int(receipt.get("cold_share_ns", 0)) / 1e9,
        },
        "per_round_ms": (
            {k: round(v / 1e6 / rounds, 3) for k, v in experienced_ns.items()}
            if rounds > 0
            else {}
        ),
    }
    if overlap := int(receipt.get("ssd_overlap", 0)):
        phases["ssd_overlap_rounds"] = overlap
    return {
        "qwen4_mtp_receipt": dict(receipt),
        "qwen4_mtp_phases": phases,
        "draft_time_s": draft_ns / 1e9,
        "verify_time_s": (verify_ns + sep_round_ns) / 1e9,
        "fused_round_time_s": sep_round_ns / 1e9,
        "draft_total_rounds": max(0, rounds - skipped - ar_rounds),
        "draft_native_rounds": receipt.get("draft_replay", 0),
        "verify_total_rounds": total,
        "verify_native_rounds": receipt.get("verify_replay", 0),
        "ar_total_rounds": ar_rounds,
        "ar_native_rounds": receipt.get("ar_replay", 0),
        "decline_counters": declines,
        "context_copy_active": copied > 0,
        "context_copy_probes": receipt.get("copy_probes", 0),
        "context_copy_rounds": copied,
        "context_copy_drafted_tokens": receipt.get("copy_drafted", 0),
        "context_copy_accepted_tokens": receipt.get("copy_accepted", 0),
        "context_copy_accepted_blocks": receipt.get("copy_full", 0),
    }


def _template_specs(template, batch_size):
    """Extract contiguous dummy-shape metadata from a contiguous or paged trunk template."""
    if getattr(template, "is_paged", False):
        kp = getattr(template, "k_pages", None)
        vp = getattr(template, "v_pages", None)
        rp = getattr(template, "raw_pages", None)
        if kp is None or vp is None or rp is None:
            return None
        return (
            (int(batch_size), int(kp.shape[1]), 0, int(kp.shape[-1])), kp.dtype,
            (int(batch_size), int(vp.shape[1]), 0, int(vp.shape[-1])), vp.dtype,
            (int(batch_size), 0, int(rp.shape[-1])), rp.dtype,
        )
    ks = getattr(template, "keys", None)
    vs = getattr(template, "values", None)
    rs = getattr(template, "raw_keys", None)
    if ks is None or vs is None or rs is None:
        return None
    return (
        (int(batch_size), int(ks.shape[1]), 0, int(ks.shape[-1])), ks.dtype,
        (int(batch_size), int(vs.shape[1]), 0, int(vs.shape[-1])), vs.dtype,
        (int(batch_size), 0, int(rs.shape[-1])), rs.dtype,
    )


def _reserve(cache, layers, end, *, template=None):
    """At cohort changes and capacity edges only. Never reserve the context ceiling."""
    for entry, layer in zip(cache, layers, strict=True):
        if not isinstance(entry, BatchedQSACache):
            continue
        idx = layer.self_attn.indexer
        if idx is None:
            return False
        if entry.keys is None or entry.raw_keys is None:
            # An exact trunk-only restore or post-AR refresh starts the draft bank at zero.
            # Read shapes and dtypes from either contiguous or paged trunk caches, never contents.
            if (
                template is None
                or entry.max_offset
                or entry.keys is not None
                or entry.raw_keys is not None
            ):
                return False
            spec = _template_specs(template, entry.batch_size)
            if spec is None:
                return False
            k_shape, k_dtype, v_shape, v_dtype, raw_shape, raw_dtype = spec
            if (
                k_shape[1] != layer.self_attn.n_kv_heads
                or k_shape[-1] != layer.self_attn.head_dim
                or raw_shape[-1] != idx.head_dim
            ):
                return False
            k_src = mx.zeros(k_shape, dtype=k_dtype)
            v_src = mx.zeros(v_shape, dtype=v_dtype)
            raw_src = mx.zeros(raw_shape, dtype=raw_dtype)
        else:
            k_src, v_src, raw_src = entry.keys, entry.values, entry.raw_keys
        entry.indexer_budget = idx.ratio * idx.block_topk
        entry._ensure_kv_capacity(end, k_src, v_src)
        entry._ensure_raw_capacity(end, raw_src)
        entry._ensure_pooled_capacity((end + idx.ratio - 1) // idx.ratio, entry.raw_keys)
        if any(p != o // idx.ratio for o, p in zip(entry.offsets, entry.pooled_lens)):
            idx._extend_pooled_batched(entry, entry.offsets)
    return True


def forget_carried(cache):
    """An uncompiled round moves these rows: the next compiled one starts from the streams' own state."""
    for entry in cache or ():
        if (binding := getattr(entry, "_batch_mtp", None)) is not None:
            binding.carried = None


def _live_step(engine, program, inputs, extra_refs):
    # ReplaySite owns all checks, timing, and failure accounting. Its live
    # callback can submit and collect in one crossing at the same deadline.
    outputs, reason, _, _ = engine.step_round(program, inputs, extra_refs=extra_refs)
    return outputs, reason, 1, None


def _draft_key(geometry):
    keys, depth, _, draft_blocks, _, draft_cap, _, (_, draws, _), short = geometry
    return keys, depth, draft_blocks, draft_cap, draws, short


def _short_head(lm):
    """(projection, token ids) of the likely words, the table one stream drafts from too, or None."""

    head, ids = getattr(getattr(lm, "_mtplx_frspec_draft_head", None), "head", None), getattr(lm, "_mtplx_frspec_ids", None)
    return (head, ids) if head is not None and ids is not None and int(head.weight.shape[0]) == int(ids.shape[0]) else None


def _blocks(entry, end):
    # Capacity, not a growing prefix slice, determines the score graph shape.
    # Invalid blocks are masked by the live per-row offsets in pooled_block_scores.
    if end // entry.ratio <= entry.indexer_budget // entry.ratio:
        return 0
    return int(entry.pooled.shape[1])


def _sidecar(lm):
    """A CPU sidecar needs one bridge between two otherwise independent tapes."""
    idxs = lm.model._ple_stage_idxs
    if not idxs:
        return None
    if len(idxs) != 1:
        raise ValueError("multi_ple")
    i = idxs[0]
    ple = lm.model.layers[i].ple
    if ple.conv_state_len < 4:
        raise ValueError("short_ple_history")
    embed = ple.ple_embedding
    table = getattr(embed.ngram_embedding, "_sidecar", None)
    if getattr(embed, "_gpu_ple_table", None) is not None or table is None:
        return None
    native = getattr(table, "_native_ssd", None)
    if native is None or native.closed or embed.ngram_size != 3:
        raise ValueError("ssd_layout")
    params = tuple(tuple(map(int, arr)) for arr in embed._np_consts())
    return i, table, native, (*params, int(embed.eos_id))


def _normalize_target_contiguous(layers, target, *, is_paged: bool) -> None:
    """Normalize target cache leaves in an isolated frame so no leaf refs linger in run()."""
    for layer, entry in zip(layers, target):
        if entry is None:
            continue
        if layer.is_linear:
            leaves = entry.cache
            for idx, leaf in enumerate(leaves):
                if leaf is not None:
                    leaves[idx] = mx.contiguous(leaf)
        elif not is_paged:
            for attr in ("keys", "values", "raw_keys", "pooled"):
                arr = getattr(entry, attr, None)
                if arr is not None:
                    setattr(entry, attr, mx.contiguous(arr))


def _weights(lm):
    """The single-row verifier also reads the installed recurrent lookup tables."""
    from ..kernels import gdn_rows_fused as rows
    from ..kernels import hc_verify_read as hc_read

    arrays = sites.module_weights(lm)
    dtypes = {
        layer.linear_attn.conv1d.weight.dtype for layer in lm.model.layers
        if layer.is_linear and rows.COMPILED in (getattr(layer.linear_attn, "_mtplx_gdn_rows", None) or ())
    }
    for dtype in dtypes:
        arrays.extend((rows.beta_table(dtype), rows.gate_table(dtype, rows.COMPILED)))
    arrays.extend(hc_read.cached_down_inject_arrays())
    return arrays


class _Named(Exception):
    """The step was traced and its kernels handed to macOS. Nothing was computed."""


class _Runner:
    native = None  # the compiled engine, where this group runs on it
    naming = False  # trace the next round for the kernels it needs, and compute nothing (``name``)
    short_head = None  # (projection, token ids) of the likely words, where the pack has them
    unproved = None  # steps the idle server still has to run once (``group_rehearsal``), None before it began

    def __init__(self, lm):
        self.lm = lm
        self.seen = set()
        self.programs = OrderedDict()
        self.sites = {}
        self.disabled = None
        self.aux = None
        mtp = getattr(lm, "mtp", None)
        self.has_mtp_head = mtp is not None and len(getattr(mtp, "layers", ())) == 1
        lm_args = getattr(lm, "args", None)
        inner_args = getattr(getattr(lm, "model", None), "args", None)
        # Qwen4 reserves the vocabulary from EOS onward for control/media ids.
        self.copy_limit = (
            (getattr(lm_args, "eos_id", None) or getattr(lm_args, "vocab_size", 0))
            if (lm_args is not None and context_copy_enabled() and context_copy_batched_enabled())
            else 0
        )
        self.shadow = os.getenv("MTPLX_CONTEXT_COPY_BATCHED", "").lower() == "shadow"
        if mx.default_device() != mx.gpu:
            self.disabled = "cpu"
        elif not runtime.enabled() or not hasattr(runtime.native_module(), "build_side_by_side"):
            self.disabled = "engine_unavailable"
        elif (
            lm_args is None
            or inner_args is None
            or getattr(inner_args, "indexer_compress_ratio", 0) < 4
            or getattr(lm.model, "_gdn_compile_explicit_off", False)
        ):
            self.disabled = "geometry"
        else:
            self.native = runtime.native_module()
            try:
                self.aux = _sidecar(lm)
            except ValueError as exc:
                self.disabled = str(exc)
                return
            # History-only prefill leaves part of the draft head lazy. The
            # compiler would capture file reads, so those weights never get a
            # stable buffer for either tape to pin. Resolve them once, before
            # tracing the first graph, including its history-only verifier.
            if self.has_mtp_head:
                mx.eval(sites.module_weights(lm.mtp))
                self.short_head = _short_head(lm)

    def _drafts_short(self, states, keys) -> bool:
        """Whether this group drafts from the likely words only. Any proposal is exact, so this is about speed alone:
        a stream whose text keeps leaving the table (other scripts) takes its group back to the whole vocabulary.

        That costs everybody a full read of the word table for each draft, an eighth of the round's energy, so the rare
        words of ordinary code (up to a fifth of a window) are not worth it."""

        if self.short_head is None or not all(key[0] or 0 < key[2] <= 256 for key in keys):
            return False
        whole = False
        for st in states:
            guard = st.extra.get("draft_vocabulary")
            told = st.extra.get("committed_tokens")
            if guard is None:
                guard = st.extra["draft_vocabulary"] = compact_vocab_guard.for_head(
                    self.lm._mtplx_frspec_draft_head, enter=0.35, exit=0.15)
                if guard is not None and told:
                    guard.seed(told)
                    guard.seen = len(told)
            elif told:
                guard.observe(told)
            whole = whole or (guard is not None and guard.full)
        return not whole

    def _site(self, stage):
        if stage not in self.sites:
            from ..qwen4_round_program import _resolve_round_split

            attribute = "_mtplx_batch_" + stage
            fresh = getattr(self.lm, attribute, None) is None
            transform = (
                None
                if stage in ("ar", "ar_ssd")
                else {"draft": reuse_draft_banks, "round": reuse_round_state}.get(stage, reuse_recurrent_state)
            )
            site = self.sites[stage] = sites.site_for(
                self.lm, attribute, "qwen4.batch." + stage,
                weights=_weights, pin_operands=True, settle_copies=True,
                split=_resolve_round_split(),
                transform_recording=transform,
                family_spans_rows=True,
            )
            # A one-row survivor lazily builds the draft head's hyper-connection
            # packs after the multi-row site's initial pin. Both tapes must see
            # those weights as pinned from their first one-row recording.
            if fresh:
                from ..kernels import hc_verify_read as hc_read

                site.pin_before_each_recording(hc_read.cached_down_inject_arrays)
                if self.has_mtp_head and stage not in ("ar", "ar_ssd"):
                    head = weakref.ref(self.lm.mtp)
                    site.pin_before_each_recording(lambda: sites.module_weights(head()))
            sites_qwen4.ensure_spin_lead()
        return self.sites[stage]

    def _decline(self, slots, reason, *, depth=1):
        is_ar = int(depth) == 0
        if reason not in self.seen:
            self.seen.add(reason)
            _LOG.warning(
                "Qwen4 %s batch using uncompiled path B=%d reason=%s",
                "AR" if is_ar else "MTP", len(slots), reason,
            )
        if is_ar:
            refuse_stages = ("ar_ssd",) if self.aux else ("ar",)
        else:
            refuse_stages = ("draft", "verify") if self.aux else ("round",)
        for stage in refuse_stages:
            self._site(stage).refuse(reason)
        keys = ("rounds", "ar_rounds", "decline." + reason) if is_ar else ("rounds", "decline." + reason)
        for slot in slots:
            receipt = slot.metadata.setdefault("qwen4_mtp_receipt", {})
            for key in keys:
                receipt[key] = receipt.get(key, 0) + 1

    def _execute(self, stage, geometry, program, inputs, draft, target, stages, *, extra_inputs=()):
        fn, windows = program
        site = self._site(stage)
        ticket = None
        if draft:
            self.native.batch_mtp_feed(inputs, draft)
        if target is not None:
            self.native.batch_mtp_feed(inputs, target)
        if extra_inputs:
            inputs.extend(extra_inputs)
        keys, depth, blocks, draft_blocks, _, _, copying, _, short = geometry
        # A stream that joins or ends changes the rows, not the step. Once one
        # size has run live the next is recorded on its first round.
        laws = frozenset(keys)
        if stage == "draft":
            site_key = _draft_key(geometry)
            family = laws, depth, bool(draft_blocks), short
        else:
            site_key = geometry if stage == "round" else geometry[:-1]
            family = laws, depth, bool(blocks), bool(draft_blocks), copying
        if not self.naming and site.plan(site_key, family=family):
            ticket = site.begin(
                site_key, inputs, planned=True, kin=family, windows=windows, admit=room_for_check_copies,
                live_run=_live_step if runtime.fast_step_enabled() else None,
            )
        replay = ticket is not None and ticket.native
        if replay:
            outputs = ticket.outputs
        else:
            try:
                with compiled_dispatch_scope(geometry):
                    outputs = fn(*inputs)
            except (ValueError, TypeError, RuntimeError, AttributeError) as exc:
                if ticket is not None:
                    ticket.abandon("batch_trace", str(exc))
                # No target state was installed. An SSD draft, if present,
                # has written only past its logical end. Never retry a failed
                # native launch or an evaluation that may have mutated state.
                raise _TraceDeclined(stage, geometry) from exc
        if self.naming:
            self.native.build_side_by_side(outputs)
            if stage != "draft":
                raise _Named
            outputs = [mx.zeros(a.shape, a.dtype) for a in outputs]  # all the check's trace reads of a draft
        try:
            # State always starts after the four result arrays, except a draft
            # where its four QSA leaves follow the sampled supports.
            pos = len(outputs) - 4 if target is None else 4
            end = self.native.batch_mtp_install(outputs, pos, draft) if draft else pos
            if target is not None:
                end = self.native.batch_mtp_install(outputs, end, target)
            if end != len(outputs):
                raise RuntimeError("Qwen4 MTP output layout mismatch")
            inputs.clear()
            if not replay:
                if not self.naming:
                    build_kernels(self.native, outputs)
                mx.eval(*outputs)
        except Exception as exc:
            if ticket is not None:
                ticket.abandon("batch_mtp", str(exc))
            raise
        if ticket is not None:
            ticket.finish(outputs)
        if not replay:
            reason = ticket.reason if ticket else site.last_decline
            stages[f"decline.{stage}.{reason}"] = 1
            if (stage, reason) not in self.seen and rehearsal.active() is None:
                self.seen.add((stage, reason))
                _LOG.warning("Qwen4 MTP batch %s used compiled MLX B=%d reason=%s",
                             stage, len(geometry[0]), reason)
        if stage in ("round", "draft"):
            stages["draft_replay"] = int(replay)
        if stage in ("ar", "ar_ssd"):
            stages["ar_replay"] = int(replay)
        if stage != "draft":
            stages["verify_replay"] = int(replay)
            stages["commit_replay"] = int(replay)
        return outputs

    def run(self, driver, states, slots, depth):
        if self.disabled:
            return self._decline(slots, self.disabled, depth=depth)
        is_ar = int(depth) == 0
        if not is_ar and not self.has_mtp_head:
            return self._decline(slots, "geometry", depth=depth)
        started = time.perf_counter()
        target = driver._active_cache
        draft = [] if is_ar else driver._active_mtp_cache
        if target is None or (not is_ar and draft is None):
            return self._decline(slots, "unbound_cache", depth=depth)
        lead = target[self.lm.model.fa_idx]
        head = None if is_ar else draft[0]
        head_paged = head is not None and getattr(head, "is_paged", False)
        is_paged, paged_err = _paged_target_support(target, self.lm.model.layers)
        if paged_err is not None:
            return self._decline(slots, paged_err, depth=depth)
        if head_paged and not is_paged:
            return self._decline(slots, "paged_draft_unsupported", depth=depth)
        n_real = len(slots)
        width = 1 + int(depth)
        bucket_n = ar_batch_bucket(n_real) if is_ar else n_real
        active_mask = full_batch_mask(n_real)
        end = lead.max_offset + width
        d_end = 0 if is_ar else (head.max_offset + width)
        binding = getattr(lead, "_batch_mtp", None)
        if binding is None or (head is not None and binding.head() is not head) or binding.n_real != n_real:
            binding = lead._batch_mtp = _Cohort(slots, head, self.lm.args.vocab_size)
        carried = (
            binding.carried
            if (
                binding.carried_bucket == bucket_n
                and binding.carried_real == n_real
                and binding.carried_depth == int(depth)
            )
            else None
        )
        binding.carried = None
        if binding.image_tail and binding.in_image_block(lead):
            return self._decline(slots, "image_tail", depth=depth)
        if carried is None:
            # Prefill/eager-AR handoffs may carry strided views on linear-state
            # leaves (GDN conv/ssm or PLE conv/ngram) or rectangular QSA banks.
            # Normalize in a helper frame so no loop-variable leaf ref survives
            # into _ssd_step() and bumps Py_REFCNT > 2 in batch_mtp_step.
            if bucket_n == n_real:
                unpad_ar_target_cache(target, n_real)
            _normalize_target_contiguous(self.lm.model.layers, target, is_paged=is_paged)

        paged_extra: tuple = ()
        paged_spec = None
        if is_paged:
            extra_list = []
            pad_b = bucket_n if is_ar else None
            for entry, layer in zip(target, self.lm.model.layers):
                if layer.is_linear or entry is None:
                    continue
                idx = layer.self_attn.indexer
                if idx is None:
                    return self._decline(slots, "unbound_cache", depth=depth)
                entry.indexer_budget = idx.ratio * idx.block_topk
                if any(p != o // idx.ratio for o, p in zip(entry.offsets, entry.pooled_lens)):
                    idx._extend_pooled_batched(entry, entry.offsets)
                wp = entry.ensure_tail_pages_writable(width, bucket_pool=True, pad_batch=pad_b)
                pt = entry.replay_page_table(bucket_pages=True, pad_batch=pad_b)
                if width == 1:
                    extra_list.extend((pt, wp))
                else:
                    extra_list.extend((pt, wp[0], wp[1]))
            paged_extra = tuple(extra_list)
            max_pages = int(paged_extra[0].shape[1]) if paged_extra else 1
            dense_cap = min(
                max_pages * int(lead.page_size),
                int(lead.indexer_budget or 2048) + int(lead.page_size),
            )
            head_cap = None
            if head_paged:
                # The draft and the repair after the check write rows d to d + depth.
                idx = self.lm.mtp.layers[0].self_attn.indexer
                if head.pooled_pages is None:  # nobody's draft history has an index block yet, as after plain rounds
                    head.open_like(lead)
                head.indexer_budget = idx.ratio * idx.block_topk
                if any(p != o // idx.ratio for o, p in zip(head.offsets, head.pooled_lens)):
                    idx._extend_pooled_batched(head, head.offsets)
                wp = head.ensure_tail_pages_writable(width, bucket_pool=True)
                # The history ends a row before the chat, or starts late. It takes the chat's table width: one
                # of its own would be another step for every page the longest history grows by. Only a prompt
                # past 131,072 tokens keeps no more of it than the smallest table holds, and scans no more.
                window = max_pages > 512 and max(head.slot_num_pages) <= 64
                pt = head.page_table_array(min_pages=64 if window else max_pages)
                draft_pages = int(pt.shape[1])
                paged_extra += (pt, *wp)
                head_cap = min(draft_pages * int(head.page_size), int(head.indexer_budget) + int(head.page_size))
                binding.draft_cap = "paged", draft_pages
            paged_spec = (int(lead.page_size), dense_cap, head_cap)
            # Not how many pages the pool holds: a row is reached by its page
            # number, and a pool that grows keeps its programs.
            cap_key = ("paged", int(lead.page_size), max_pages)
            if not is_ar and not head_paged and d_end > binding.draft_cap:
                from .admission import qwen4_batch_rows

                reserved = max(getattr(s, "reserved_tokens", 0) for s in slots)
                d_rows = qwen4_batch_rows(d_end, reserved)
                if not _reserve(draft, self.lm.mtp.layers, d_rows, template=lead):
                    return self._decline(slots, "unbound_cache", depth=depth)
                binding.draft_cap = _capacity(head)
        else:
            if end > binding.cap or (not is_ar and d_end > binding.draft_cap):
                from .admission import qwen4_batch_rows

                if is_ar:
                    unpad_ar_target_cache(target, n_real)
                reserved = max(getattr(s, "reserved_tokens", 0) for s in slots)
                t_rows = qwen4_batch_rows(end, reserved)
                ok_t = _reserve(target, self.lm.model.layers, t_rows)
                ok_d = True if is_ar else _reserve(
                    draft, self.lm.mtp.layers, qwen4_batch_rows(d_end, reserved), template=lead
                )
                if not (ok_t and ok_d):
                    return self._decline(slots, "unbound_cache", depth=depth)
                binding.cap = _capacity(lead)
                if not is_ar:
                    binding.draft_cap = _capacity(head)
            cap_key = binding.cap

        if self._in_pieces(bucket_n, bucket_n * width):
            # Such a step has a key of its own, so the faster one recorded after the check takes its place.
            cap_key = cap_key, "in pieces"

        if is_ar:
            eos_id = int(getattr(self.lm.args, "eos_id", 0) or 0)
            _ensure_ar_padded_target(
                target, self.lm.model.layers, n_real, bucket_n, is_paged=is_paged, eos_id=eos_id
            )

        (cursor, hidden), meta, draws, samplers, rounds = self.native.batch_mtp_prepare(
            states,
            slots,
            depth,
            lead.offsets,
            [] if is_ar else head.offsets,
            carried,
            bucket_n=bucket_n,
            pad_offset_stride=int(lead.ratio) if (is_ar and is_paged) else 0,
        )
        vocab = int(self.lm.args.vocab_size)
        draws = penalties.beside(draws, states, slots, vocab)
        allowed = None
        if is_ar:
            # A stream with a grammar writes plainly, so what it may write next is known by now.
            allowed = allowed_next([st.extra.get("grammar") for st in states] + [None] * (bucket_n - n_real), vocab)
            if allowed is not None:
                paged_extra += (mx.array(allowed),)
            candidates = None
            mixed = False
            copying = False
        else:
            candidates = self.native.batch_mtp_copy(
                states, slots, depth, self.copy_limit, self.shadow,
                self.aux is not None and binding.sparse_rows is not None,
            )
            mixed = isinstance(candidates, tuple)
            copying = candidates is not None and not mixed
            if copying and self.aux is not None and binding.sparse_rows is not None:
                # A round in which every agent copies is too rare for a step of its own, which
                # somebody would wait for: the copied words take the place of the drafts.
                candidates, mixed, copying = (active_mask, candidates), True, False

        if is_paged:
            max_pages_b = int(paged_extra[0].shape[1]) if paged_extra else 1
            blocks = (
                0
                if end // lead.ratio <= (lead.indexer_budget or 2048) // lead.ratio
                else max_pages_b * int(lead.bpp)
            )
        else:
            blocks = _blocks(lead, end)
        if is_ar:
            draft_blocks = 0
        elif head_paged:  # scored whenever the chat is, so that both cross 2,048 tokens in the same round
            draft_blocks = draft_pages * int(head.bpp) if blocks else 0
        else:
            draft_blocks = _blocks(head, d_end)
        bucket_keys = (
            binding.keys + (binding.keys[0],) * (bucket_n - n_real)
            if (is_ar and bucket_n > n_real)
            else binding.keys
        )
        # Only verification reads the stop list. Different widths need
        # distinct live programs but share the same draft and trace wrapper.
        # The draws are wider in a group with penalties (``penalties.beside``).
        geometry = (
            bucket_keys,
            depth,
            blocks,
            draft_blocks,
            cap_key,
            0 if is_ar else binding.draft_cap,
            copying,
            (meta.shape[1], draws.shape[2], allowed is not None),
            not is_ar and not copying and self._drafts_short(states, binding.keys),
        )
        if geometry in self.seen:
            return self._decline(slots, "graph_trace", depth=depth)
        stages = {f"batch_{n_real}": 1, f"depth_{depth}": 1}
        if is_ar and bucket_n > n_real:
            stages[f"ar_bucket_{bucket_n}"] = 1
        context = cursor, hidden, meta, draws
        publish = states, slots, V3DecodeStepResult, _STOP, stages
        overlay = (*candidates, binding.sparse_rows, self.copy_limit) if mixed else ()
        completed = resume = None
        # The step writes every agent's state into new arrays and frees the old ones for the next round.
        if carried is None:
            binding.state_bytes = recurrent_bytes(target)
        free_list_room(binding.state_bytes)
        if self.aux:
            stages["ssd_gathers"] = 1
            if runtime.fast_step_enabled():
                ar_ids = mx.contiguous(cursor[:, :1], stream=mx.cpu) if is_ar else None
                completed, resume = self._ssd_step(
                    geometry,
                    context,
                    draft,
                    target,
                    overlay,
                    publish,
                    ar_ids if is_ar else (candidates if copying else None),
                    extra_inputs=paged_extra,
                    active_mask=active_mask if (is_ar and bucket_n > n_real) else 0,
                )
        if completed is None:
            completed = self._separate(
                driver,
                geometry,
                context,
                draft,
                target,
                samplers,
                candidates,
                overlay,
                publish,
                resume,
                extra_inputs=paged_extra,
                active_mask=active_mask if (is_ar and bucket_n > n_real) else 0,
                paged_spec=paged_spec,
            )
        positions, wide, (results, accepted) = completed
        if is_ar:
            driver.ar_batched_steps += 1
        binding.carried = (positions, wide)
        binding.carried_bucket = bucket_n
        binding.carried_real = n_real
        binding.carried_depth = int(depth)
        # Price sustained native rounds only. Recording, bit checks and
        # prompt substitutions otherwise poison the prior for later cohorts.
        if is_ar:
            if stages.get("ar_replay") or stages.get("verify_replay"):
                driver._observe_mtp_planner_locked(
                    0,
                    batch_size=n_real,
                    all_greedy=binding.greedy,
                    drafted=0,
                    accepted=0,
                    wall_ms=(time.perf_counter() - started) * 1000,
                    min_decode_rounds=rounds,
                )
        else:
            if not mixed and stages.get("draft_replay") and stages["verify_replay"]:
                driver._observe_mtp_planner_locked(
                    depth, batch_size=n_real, all_greedy=binding.greedy, drafted=n_real * depth,
                    accepted=accepted, wall_ms=(time.perf_counter() - started) * 1000,
                    min_decode_rounds=rounds,
                )
            driver.mtp_batched_steps += 1
        return results

    def _ssd_step(
        self,
        geometry,
        context,
        draft,
        target,
        overlay,
        publish,
        copy_ids=None,
        *,
        extra_inputs=(),
        active_mask=0,
    ):
        """Return a complete packet, or resume at the first unsubmitted stage."""
        i, table, native, params = self.aux
        if table._verify_revision_on_gather:
            return None, None  # this diagnostic must run immediately before the read
        is_ar = geometry[1] == 0
        copying = copy_ids is not None
        first = None if (copying or is_ar) else self._site("draft").live_step(_draft_key(geometry))
        last_stage = "ar_ssd" if is_ar else ("copy_verify" if copying else "verify")
        last = self._site(last_stage).live_step(geometry[:-1])
        if last is None or (not copying and not is_ar and (first is None or first.engine is not last.engine)):
            return None, None
        step_args = [
            first.entry.program if first is not None else None,
            last.entry.program,
            context,
            draft,
            target,
            native,
            i,
            *params,
            (copy_ids,) if copying else overlay,
            publish,
        ]
        if extra_inputs or active_mask:
            step_args.extend((tuple(extra_inputs), int(active_mask)))
        result = last.engine.batch_mtp_step(*step_args)
        stages = publish[-1]
        if result is None:
            key_u = "ssd_ar_unavailable" if is_ar else ("ssd_copy_unavailable" if copying else "ssd_pair_unavailable")
            stages[key_u] = 1
            return None, None
        reason, draft_stats, verify_stats, bridge_ns, payload = result
        if first is not None and not first.finish(draft_stats, "" if draft_stats else reason):
            stages["ssd_pair_draft." + reason] = 1
            return None, None
        if last.finish(verify_stats, reason):
            return payload, None
        if is_ar:
            stages["ssd_ar_verify." + reason] = 1
            return None, payload
        if copying:
            # The verifier declined before submission. Reuse its untouched SSD panel.
            stages["ssd_copy_verify." + reason] = 1
            return None, payload
        # The checked draft ran. Its SSD panel, proposals and four head
        # banks belong to this turn even when the verifier layout changed.
        stages["ssd_pair_verify." + reason] = 1
        stages["draft_replay"] = 1
        stages["sep_bridge_ns"] = int(bridge_ns)
        n = max(1, len(publish[1]))
        if draft_wall := int(draft_stats.get("wall_ns") or 0):
            stages["sep_draft_ns"] = draft_wall
            stages["draft_share_ns"] = (draft_wall + n // 2) // n
        if bridge_ns:
            stages["bridge_share_ns"] = (int(bridge_ns) + n // 2) // n
        self.native.batch_mtp_install(payload, len(payload) - 4, draft)
        return None, payload[:-4]

    def _maybe_extend_verify_widths(self, driver, batch_size: int, depth: int) -> None:
        """Prove a new round's hyper-connection widths, and the draft head's one expert layer at its own.

        Not the trunk's expert layers: that check takes seconds, and a group is waiting. Up to 16 rows they
        were checked at load. A wider size runs 16 rows at a time until the idle server has checked it
        (``group_rehearsal``).
        """
        trunk_rows = int(batch_size) * (1 + int(depth))
        draft_widths = (
            tuple(dict.fromkeys((int(batch_size), int(batch_size) * int(depth))))
            if int(depth) > 0 and self.has_mtp_head
            else ()
        )
        if driver is not None:
            if trunk_rows >= 2:
                driver._maybe_extend_hc_verify_width(trunk_rows)
            for w in draft_widths:
                if w >= 2 and w != trunk_rows:
                    driver._maybe_extend_hc_verify_width(w)
        rt = getattr(getattr(driver, "state", None), "runtime", None)
        if draft_widths:
            from .. import runtime as _rt_mod

            try:
                eff_mode = getattr(rt, "_mtplx_moe_grouped_down_mode", None)
                eff_proofs = getattr(rt, "_mtplx_moe_grouped_proofs", None)
                _rt_mod.extend_qwen4_moe_grouped_verify(
                    self.lm.mtp,
                    draft_widths,
                    down_mode=eff_mode,
                    proofs=eff_proofs,
                )
            except Exception as exc:
                _LOG.warning(
                    "Qwen4 MoE grouped verify draft extend failed at M=%s: %s",
                    draft_widths,
                    exc,
                )

    def _in_pieces(self, streams: int, rows: int) -> bool:
        """Whether a shared round runs its experts 16 rows at a time, because nobody has checked its size yet."""

        from ..kernels import moe_grouped_verify as grouped
        from ..kernels import moe_wide

        if streams < 2 or rows <= grouped.PIECE:
            return False
        return any(
            not grouped.checked(block, rows) and not moe_wide.serves(block, rows) and grouped.serves_in_pieces(block, rows)
            for block in (getattr(layer, "mlp", None) for layer in self.lm.model.layers)
        )

    def _separate(
        self,
        driver,
        geometry,
        context,
        draft,
        target,
        samplers,
        candidates,
        overlay,
        publish,
        resume,
        *,
        extra_inputs=(),
        active_mask=0,
        paged_spec=None,
    ):
        keys, depth, blocks, draft_blocks, _, _, copying, _, short = geometry
        cursor, hidden, meta, draws = context
        states, slots, _, _, stages = publish
        n = max(1, len(slots))
        is_ar = depth == 0

        def _share(ns):
            return (ns + n // 2) // n

        # MLX specializes the trace on actual input shapes. The wrapper does
        # not capture bank capacities. Metal still keys on the full geometry.
        trace_key = keys, depth, blocks, draft_blocks, copying, short, paged_spec
        if self._in_pieces(len(keys), len(keys) * (1 + depth)):
            trace_key += ("in pieces",)
        program = self.programs.get(trace_key)
        if program is None:
            t_compile = time.perf_counter_ns()
            self._maybe_extend_verify_widths(driver, len(keys), depth)
            graph = RoundGraph(
                self.lm,
                depth,
                samplers,
                blocks,
                draft_blocks,
                paged_page_size=paged_spec[0] if paged_spec is not None else None,
                paged_dense_cap=paged_spec[1] if paged_spec is not None else None,
                short_head=self.short_head if short else None,
                draft_dense_cap=paged_spec[2] if paged_spec is not None else None,
            )
            if is_ar:
                program = None, graph.compile("ar_ssd" if self.aux else "ar")
            elif copying:
                program = None, graph.compile("copy_ssd" if self.aux else "copy")
            elif self.aux:
                program = graph.compile("draft"), graph.compile("verify")
            else:
                program = None, graph.compile("round")
            if len(self.programs) >= 16:
                self.programs.popitem(last=False)
            self.programs[trace_key] = program
            compile_ns = time.perf_counter_ns() - t_compile
            stages["sep_compile_ns"] = compile_ns
            stages["cold_share_ns"] = stages.get("cold_share_ns", 0) + _share(compile_ns)
        self.programs.move_to_end(trace_key)
        first, last = program
        inputs = [cursor, meta, draws]
        stage = "round"
        if is_ar:
            stage = "ar_ssd" if self.aux else "ar"
            if self.aux:
                if resume is not None:
                    inputs.append(resume.pop())
                else:
                    t_bridge = time.perf_counter_ns()
                    ar_ids_sep = mx.contiguous(cursor[:, :1], stream=mx.cpu)
                    inputs.append(self._gather(ar_ids_sep, target))
                    bridge_ns = time.perf_counter_ns() - t_bridge
                    stages["sep_bridge_ns"] = stages.get("sep_bridge_ns", 0) + bridge_ns
                    stages["bridge_share_ns"] = stages.get("bridge_share_ns", 0) + _share(bridge_ns)
        elif copying:
            stage = "copy_verify"
            stages["copy_rounds"] = 1
            inputs.extend((candidates, hidden))
            if self.aux:
                if resume is not None:
                    inputs.append(resume.pop())
                else:
                    t_bridge = time.perf_counter_ns()
                    inputs.append(self._gather(candidates, target))
                    bridge_ns = time.perf_counter_ns() - t_bridge
                    stages["sep_bridge_ns"] = stages.get("sep_bridge_ns", 0) + bridge_ns
                    stages["bridge_share_ns"] = stages.get("bridge_share_ns", 0) + _share(bridge_ns)
        elif resume is not None:
            stage = "verify"
            inputs.extend(resume)
            resume.clear()
        elif first is not None:
            stage = "verify"
            t_draft = time.perf_counter_ns()
            proposed = self._execute(
                "draft", geometry, first, [cursor, hidden, draws], draft, None, stages,
                extra_inputs=extra_inputs[-3:] if getattr(draft[0], "is_paged", False) else (),
            )
            draft_ns = time.perf_counter_ns() - t_draft
            stages["sep_draft_ns"] = stages.get("sep_draft_ns", 0) + draft_ns
            stages["draft_share_ns"] = stages.get("draft_share_ns", 0) + _share(draft_ns)
            if not stages.get("draft_replay"):
                stages["sep_cold_ns"] = stages.get("sep_cold_ns", 0) + draft_ns
                stages["cold_share_ns"] = stages.get("cold_share_ns", 0) + _share(draft_ns)
            # The anchor was written by the neural draft. Repair will
            # overwrite all later draft rows with the selected target history.
            t_bridge = time.perf_counter_ns()
            proposed = (
                self.native.batch_mtp_overlay(proposed, *overlay) if overlay else proposed[:-4]
            )
            aux = self._gather(proposed[0], target)
            bridge_ns = time.perf_counter_ns() - t_bridge
            stages["sep_bridge_ns"] = stages.get("sep_bridge_ns", 0) + bridge_ns
            stages["bridge_share_ns"] = stages.get("bridge_share_ns", 0) + _share(bridge_ns)
            inputs.extend((aux, *proposed))
            del proposed
        else:
            inputs.append(hidden)
        t_ver = time.perf_counter_ns()
        if extra_inputs:
            outputs = self._execute(
                stage, geometry, last, inputs, draft, target, stages, extra_inputs=extra_inputs
            )
        else:
            outputs = self._execute(stage, geometry, last, inputs, draft, target, stages)
        ver_ns = time.perf_counter_ns() - t_ver
        vkey = "sep_round_ns" if stage == "round" else "sep_verify_ns"
        stages[vkey] = stages.get(vkey, 0) + ver_ns
        stages["verify_share_ns"] = stages.get("verify_share_ns", 0) + _share(ver_ns)
        if not stages.get("verify_replay"):
            stages["sep_cold_ns"] = stages.get("sep_cold_ns", 0) + ver_ns
            stages["cold_share_ns"] = stages.get("cold_share_ns", 0) + _share(ver_ns)
        packet, positions, wide, logits = outputs[:4]
        if active_mask:
            delivered = self.native.batch_mtp_publish(
                states, slots, target, draft, packet, wide, logits, V3DecodeStepResult, _STOP, stages,
                overlay[0] if overlay else 0, active_mask,
            )
        else:
            delivered = self.native.batch_mtp_publish(
                states, slots, target, draft, packet, wide, logits, V3DecodeStepResult, _STOP, stages,
                overlay[0] if overlay else 0,
            )
        return positions, wide, delivered

    def _gather(self, ids, target):
        i, table, native, params = self.aux
        if table._verify_revision_on_gather:
            table.verify_revisions()
        return self.native.batch_mtp_gather(native, ids, target[i][3], *params)


class _TraceDeclined(Exception):
    pass


def _capacity(entry):
    return min(entry.keys.shape[2], entry.raw_keys.shape[1], entry.pooled.shape[1] * entry.ratio)


class _Cohort:
    """Attached to one merged bank. Removal, reordering and append all replace it."""

    def __init__(self, slots, head, vocab):
        from ..server.openai import _qwen4_sampler_key

        self.head = weakref.ref(head) if head is not None else (lambda: None)
        self.n_real = len(slots)
        self.keys = tuple(_qwen4_sampler_key(slot.metadata.get("sampler")) for slot in slots)
        self.greedy = all(key[0] for key in self.keys)
        # Same group/row order as RoundGraph.draft. Dense laws stay on-device.
        sampled = [key for key in dict.fromkeys(self.keys) if not key[0]]
        self.sparse_rows = tuple(
            tuple(i for i, k in enumerate(self.keys) if k == key) for key in sampled
        ) if all(0 < key[2] <= 256 and key[2] < vocab for key in sampled) else None
        self.image_tail = tuple(
            (i, len(s.prompt_ids)) for i, s in enumerate(slots)
            if s.metadata.get("vision_tail_block_in_image")
        )
        self.cap = self.draft_cap = 0
        self.state_bytes = 0
        self.carried = None
        self.carried_bucket = 0
        self.carried_real = 0
        self.carried_depth = -1

    def in_image_block(self, lead):
        return any(lead.offsets[i] // lead.ratio == n // lead.ratio for i, n in self.image_tail)


def runner_of(driver):
    """The driver's round programs, made on first use."""

    if getattr(driver, "_batch_mtp_runner", None) is None:
        driver._batch_mtp_runner = _Runner(driver.lm)
    return driver._batch_mtp_runner


def build_kernels(native, outputs) -> None:
    """The kernels these unevaluated arrays need and nobody has built yet: all at once, not one after another."""

    if native is not None:
        native.build_side_by_side(outputs, 60.0)


def name(driver, states, slots, depth) -> None:
    """Hand the kernels of this round to macOS, which builds them beside whatever runs. Computes nothing and
    uses up the given streams' state, so it is for invented ones (``group_rehearsal``)."""

    runner = runner_of(driver)
    runner.naming = True
    try:
        runner.run(driver, states, slots, depth)
    except _Named:
        pass
    finally:
        runner.naming = False


def decode(driver, states, slots, depth):
    runner = runner_of(driver)
    try:
        return runner.run(driver, states, slots, depth)
    except _TraceDeclined as exc:
        stage, geometry = exc.args
        _LOG.exception("Qwen4 MTP %s graph trace failed B=%d depth=%d", stage, len(slots), depth)
        runner.seen.add(geometry)
        return runner._decline(slots, "graph_trace", depth=depth)
