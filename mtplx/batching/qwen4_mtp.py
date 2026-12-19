"""Dispatch one compiled Qwen4 MTP round at a scheduler cancellation boundary."""

from __future__ import annotations

import logging
import os
import time
import weakref
from collections import OrderedDict

import mlx.core as mx

from ..compile_state import compiled_dispatch_scope
from ..context_copy import context_copy_batched_enabled, context_copy_enabled
from ..engine import runtime, sites, sites_qwen4
from ..engine.contracts import StopReason
from ..engine.site import room_for_check_copies
from ..models.qwen4_exp import BatchedQSACache
from .qwen4_mtp_graph import RoundGraph
from .qwen4_mtp_ir import reuse_draft_banks, reuse_recurrent_state
from .v3_scheduler import V3DecodeStepResult

_LOG = logging.getLogger(__name__)
_STOP = (StopReason.NONE, StopReason.EOS, StopReason.MAX_TOKENS, StopReason.CANCELLED)


def request_stats(slot):
    """Only sealed Metal replays count as native. AR and compiled MLX stay visible."""
    receipt = slot.metadata["qwen4_mtp_receipt"]
    total = int(slot.decode_rounds_run)
    # A lookup can be cancelled before the first round publishes.
    rounds = receipt.get("rounds", 0)
    skipped = receipt.get("copy_rounds", 0)
    # A mixed row substitutes its candidate after the batch draft has run.
    copied = skipped - receipt.get("copy_cancelled", 0) + receipt.get("copy_substitutions", 0)
    declines = {key: v for key, v in receipt.items() if key.startswith("decline.")}
    if total > rounds:
        declines["qwen4_batch_ar"] = total - rounds
    ssd_draft_ns = int(receipt.get("ssd_draft_ns", 0))
    ssd_verify_ns = int(receipt.get("ssd_verify_ns", 0))
    ssd_copy_verify_ns = int(receipt.get("ssd_copy_verify_ns", 0))
    ssd_bridge_ns = int(receipt.get("ssd_bridge_ns", 0))
    ssd_copy_bridge_ns = int(receipt.get("ssd_copy_bridge_ns", 0))
    sep_draft_ns = int(receipt.get("sep_draft_ns", 0))
    sep_verify_ns = int(receipt.get("sep_verify_ns", 0))
    sep_round_ns = int(receipt.get("sep_round_ns", 0))
    sep_bridge_ns = int(receipt.get("sep_bridge_ns", 0))
    sep_compile_ns = int(receipt.get("sep_compile_ns", 0))
    sep_cold_ns = int(receipt.get("sep_cold_ns", 0))
    draft_ns = ssd_draft_ns + sep_draft_ns
    verify_ns = ssd_verify_ns + ssd_copy_verify_ns + sep_verify_ns
    bridge_ns = ssd_bridge_ns + ssd_copy_bridge_ns + sep_bridge_ns
    pair_host_ns = max(
        0, int(receipt.get("ssd_pair_ns", 0)) - ssd_draft_ns - ssd_bridge_ns - ssd_verify_ns
    )
    copy_host_ns = max(
        0, int(receipt.get("ssd_copy_step_ns", 0)) - ssd_copy_bridge_ns - ssd_copy_verify_ns
    )
    step_host_ns = pair_host_ns + copy_host_ns
    encode_ns = int(receipt.get("ssd_encode_ns", 0))
    wait_ns = int(receipt.get("ssd_wait_ns", 0))
    native_exec_ns = ssd_draft_ns + ssd_verify_ns + ssd_copy_verify_ns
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
        "draft_total_rounds": rounds - skipped,
        "draft_native_rounds": receipt.get("draft_replay", 0),
        "verify_total_rounds": total,
        "verify_native_rounds": receipt.get("verify_replay", 0),
        "decline_counters": declines,
        "context_copy_active": copied > 0,
        "context_copy_probes": receipt.get("copy_probes", 0),
        "context_copy_rounds": copied,
        "context_copy_drafted_tokens": receipt.get("copy_drafted", 0),
        "context_copy_accepted_tokens": receipt.get("copy_accepted", 0),
        "context_copy_accepted_blocks": receipt.get("copy_full", 0),
    }


def _reserve(cache, layers, end, *, template=None):
    """At cohort changes and capacity edges only. Never reserve the context ceiling."""
    for entry, layer in zip(cache, layers, strict=True):
        if not isinstance(entry, BatchedQSACache):
            continue
        idx = layer.self_attn.indexer
        if idx is None:
            return False
        source = entry
        if entry.keys is None or entry.raw_keys is None:
            # An exact trunk-only restore starts the draft bank at zero.
            # Use the matching trunk layer for shapes, never its contents.
            if (template is None or entry.max_offset or entry.keys is not None
                    or entry.raw_keys is not None or template.keys.shape[1] != layer.self_attn.n_kv_heads
                    or template.keys.shape[-1] != layer.self_attn.head_dim
                    or template.raw_keys.shape[-1] != idx.head_dim):
                return False
            source = template
        entry.indexer_budget = idx.ratio * idx.block_topk
        entry._ensure_kv_capacity(end, source.keys, source.values)
        entry._ensure_raw_capacity(end, source.raw_keys)
        entry._ensure_pooled_capacity((end + idx.ratio - 1) // idx.ratio, entry.raw_keys)
        if any(p != o // idx.ratio for o, p in zip(entry.offsets, entry.pooled_lens)):
            idx._extend_pooled_batched(entry, entry.offsets)
    return True


def _live_step(engine, program, inputs, extra_refs):
    # ReplaySite owns all checks, timing, and failure accounting. Its live
    # callback can submit and collect in one crossing at the same deadline.
    outputs, reason, _, _ = engine.step_round(program, inputs, extra_refs=extra_refs)
    return outputs, reason, 1, None


def _draft_key(geometry):
    keys, depth, _, draft_blocks, _, draft_cap, _, _ = geometry
    return keys, depth, draft_blocks, draft_cap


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


def _weights(lm):
    """The single-row verifier also reads the installed recurrent lookup tables."""
    from ..kernels import gdn_rows_fused as rows

    arrays = sites.module_weights(lm)
    dtypes = {
        layer.linear_attn.conv1d.weight.dtype for layer in lm.model.layers
        if layer.is_linear and rows.COMPILED in (getattr(layer.linear_attn, "_mtplx_gdn_rows", None) or ())
    }
    for dtype in dtypes:
        arrays.extend((rows.beta_table(dtype), rows.gate_table(dtype, rows.COMPILED)))
    return arrays


class _Runner:
    def __init__(self, lm):
        self.lm = lm
        self.seen = set()
        self.programs = OrderedDict()
        self.sites = {}
        self.disabled = None
        self.aux = None
        # Qwen4 reserves the vocabulary from EOS onward for control/media ids.
        self.copy_limit = (lm.args.eos_id or lm.args.vocab_size) if (
            context_copy_enabled() and context_copy_batched_enabled()
        ) else 0
        self.shadow = os.getenv("MTPLX_CONTEXT_COPY_BATCHED", "").lower() == "shadow"
        if mx.default_device() != mx.gpu:
            self.disabled = "cpu"
        elif not runtime.enabled() or not hasattr(runtime.native_module(), "batch_mtp_overlay"):
            self.disabled = "engine_unavailable"
        elif (len(lm.mtp.layers) != 1 or lm.model.args.indexer_compress_ratio < 4
              or lm.model._gdn_compile_explicit_off):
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
            mx.eval(sites.module_weights(lm.mtp))

    def _site(self, stage):
        if stage not in self.sites:
            from ..qwen4_round_program import _resolve_round_split

            attribute = "_mtplx_batch_" + stage
            fresh = getattr(self.lm, attribute, None) is None
            site = self.sites[stage] = sites.site_for(
                self.lm, attribute, "qwen4.batch." + stage,
                weights=_weights, pin_operands=True, settle_copies=True,
                split=_resolve_round_split(),
                transform_recording=reuse_draft_banks if stage == "draft" else reuse_recurrent_state,
            )
            # A one-row survivor lazily builds the draft head's hyper-connection
            # packs after the multi-row site's initial pin. Both tapes must see
            # those weights as pinned from their first one-row recording.
            if fresh:
                head = weakref.ref(self.lm.mtp)
                site.pin_before_each_recording(lambda: sites.module_weights(head()))
            sites_qwen4.ensure_spin_lead()
        return self.sites[stage]

    def _decline(self, slots, reason):
        if reason not in self.seen:
            self.seen.add(reason)
            _LOG.warning("Qwen4 MTP batch using uncompiled path B=%d reason=%s", len(slots), reason)
        for stage in (("draft", "verify") if self.aux else ("round",)):
            self._site(stage).refuse(reason)
        for slot in slots:
            receipt = slot.metadata.setdefault("qwen4_mtp_receipt", {})
            for key in ("rounds", "decline." + reason):
                receipt[key] = receipt.get(key, 0) + 1

    def _execute(self, stage, geometry, program, inputs, draft, target, stages):
        fn, windows = program
        site = self._site(stage)
        ticket = None
        self.native.batch_mtp_feed(inputs, draft)
        if target is not None:
            self.native.batch_mtp_feed(inputs, target)
        keys, depth, blocks, draft_blocks, _, _, copying, _ = geometry
        if stage == "draft":
            site_key = _draft_key(geometry)
            family = keys, depth, bool(draft_blocks)
        else:
            site_key = geometry
            family = keys, depth, bool(blocks), bool(draft_blocks), copying
        if site.plan(site_key, family=family):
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
        try:
            # State always starts after the four result arrays, except a draft
            # where its four QSA leaves follow the sampled supports.
            pos = len(outputs) - 4 if target is None else 4
            end = self.native.batch_mtp_install(outputs, pos, draft)
            if target is not None:
                end = self.native.batch_mtp_install(outputs, end, target)
            if end != len(outputs):
                raise RuntimeError("Qwen4 MTP output layout mismatch")
            inputs.clear()
            if not replay:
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
            if (stage, reason) not in self.seen:
                self.seen.add((stage, reason))
                _LOG.warning("Qwen4 MTP batch %s used compiled MLX B=%d reason=%s",
                             stage, len(geometry[0]), reason)
        if stage in ("round", "draft"):
            stages["draft_replay"] = int(replay)
        if stage != "draft":
            stages["verify_replay"] = int(replay)
            stages["commit_replay"] = int(replay)
        return outputs

    def run(self, driver, states, slots, depth):
        if self.disabled:
            return self._decline(slots, self.disabled)
        started = time.perf_counter()
        target, draft = driver._active_cache, driver._active_mtp_cache
        lead, head = target[self.lm.model.fa_idx], draft[0]
        if getattr(lead, "is_paged", False) or getattr(head, "is_paged", False):
            return self._decline(slots, "paged_cow_cache")
        width = 1 + depth
        end, d_end = lead.max_offset + width, head.max_offset + width
        binding = getattr(lead, "_batch_mtp", None)
        if binding is None or binding.head() is not head:
            binding = lead._batch_mtp = _Cohort(slots, head, self.lm.args.vocab_size)
        carried = binding.carried if driver.ar_batched_steps == binding.ar_step else None
        binding.carried = None
        if binding.image_tail and binding.in_image_block(lead):
            return self._decline(slots, "image_tail")
        if carried is None and self.lm.model._ple_stage_idxs:
            # AR retains strided views of [old, new]. Normalize just the two
            # short PLE tails at handoff, leaving the replay safety fence on.
            ple = target[self.lm.model._ple_stage_idxs[0]]
            ple[2], ple[3] = mx.contiguous(ple[2]), mx.contiguous(ple[3])
        if end > binding.cap or d_end > binding.draft_cap:
            from .admission import qwen4_batch_rows

            reserved = max(getattr(s, "reserved_tokens", 0) for s in slots)
            t_rows = qwen4_batch_rows(end, reserved)
            d_rows = qwen4_batch_rows(d_end, reserved)
            if not (_reserve(target, self.lm.model.layers, t_rows)
                    and _reserve(draft, self.lm.mtp.layers, d_rows, template=lead)):
                return self._decline(slots, "unbound_cache")
            binding.cap, binding.draft_cap = _capacity(lead), _capacity(head)
        (cursor, hidden), meta, draws, samplers, rounds = self.native.batch_mtp_prepare(
            states, slots, depth, lead.offsets, head.offsets, carried,
        )
        candidates = self.native.batch_mtp_copy(
            states, slots, depth, self.copy_limit, self.shadow,
            self.aux is not None and binding.sparse_rows is not None,
        )
        mixed = isinstance(candidates, tuple)
        copying = candidates is not None and not mixed
        blocks, draft_blocks = _blocks(lead, end), _blocks(head, d_end)
        # Only verification reads the stop list. Different widths need
        # distinct live programs but share the same draft and trace wrapper.
        geometry = (binding.keys, depth, blocks, draft_blocks, binding.cap, binding.draft_cap,
                    copying, meta.shape[1])
        if geometry in self.seen:
            return self._decline(slots, "graph_trace")
        stages = {f"batch_{len(states)}": 1, f"depth_{depth}": 1}
        context = cursor, hidden, meta, draws
        publish = states, slots, V3DecodeStepResult, _STOP, stages
        overlay = (*candidates, binding.sparse_rows, self.copy_limit) if mixed else ()
        completed = resume = None
        if self.aux:
            stages["ssd_gathers"] = 1
            if runtime.fast_step_enabled():
                completed, resume = self._ssd_step(
                    geometry, context, draft, target, overlay, publish, candidates if copying else None,
                )
        if completed is None:
            completed = self._separate(
                driver, geometry, context, draft, target, samplers, candidates, overlay, publish, resume,
            )
        positions, wide, (results, accepted) = completed
        binding.carried = (positions, wide)
        binding.ar_step = driver.ar_batched_steps
        # Price sustained neural rounds only. Recording, bit checks and
        # prompt substitutions otherwise poison the prior for later cohorts.
        if not mixed and stages.get("draft_replay") and stages["verify_replay"]:
            driver._observe_mtp_planner_locked(
                depth, batch_size=len(states), all_greedy=binding.greedy, drafted=len(states) * depth,
                accepted=accepted, wall_ms=(time.perf_counter() - started) * 1000,
                min_decode_rounds=rounds,
            )
        driver.mtp_batched_steps += 1
        return results

    def _ssd_step(self, geometry, context, draft, target, overlay, publish, copy_ids=None):
        """Return a complete packet, or resume at the first unsubmitted stage."""
        i, table, native, params = self.aux
        if table._verify_revision_on_gather:
            return None, None  # this diagnostic must run immediately before the read
        copying = copy_ids is not None
        first = None if copying else self._site("draft").live_step(_draft_key(geometry))
        last = self._site("copy_verify" if copying else "verify").live_step(geometry)
        if last is None or (not copying and (first is None or first.engine is not last.engine)):
            return None, None
        result = last.engine.batch_mtp_step(
            first.entry.program if first is not None else None, last.entry.program, context, draft, target,
            native, i, *params, (copy_ids,) if copying else overlay, publish,
        )
        stages = publish[-1]
        if result is None:
            stages["ssd_copy_unavailable" if copying else "ssd_pair_unavailable"] = 1
            return None, None
        reason, draft_stats, verify_stats, bridge_ns, payload = result
        if first is not None and not first.finish(draft_stats, "" if draft_stats else reason):
            stages["ssd_pair_draft." + reason] = 1
            return None, None
        if last.finish(verify_stats, reason):
            return payload, None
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

    def _separate(self, driver, geometry, context, draft, target, samplers, candidates,
                  overlay, publish, resume):
        keys, depth, blocks, draft_blocks, _, _, copying, _ = geometry
        cursor, hidden, meta, draws = context
        states, slots, _, _, stages = publish
        n = max(1, len(slots))

        def _share(ns):
            return (ns + n // 2) // n

        # MLX specializes the trace on actual input shapes. The wrapper does
        # not capture bank capacities. Metal still keys on the full geometry.
        trace_key = keys, depth, blocks, draft_blocks, copying
        program = self.programs.get(trace_key)
        if program is None:
            t_compile = time.perf_counter_ns()
            driver._maybe_extend_hc_verify_width(len(keys) * (1 + depth))
            graph = RoundGraph(self.lm, depth, samplers, blocks, draft_blocks)
            if copying:
                program = None, graph.compile("copy_ssd" if self.aux else "copy")
            elif self.aux:
                program = graph.compile("draft"), graph.compile("verify")
            else:
                program = None, graph.compile("round")
            if len(self.programs) >= 8:
                self.programs.popitem(last=False)
            self.programs[trace_key] = program
            compile_ns = time.perf_counter_ns() - t_compile
            stages["sep_compile_ns"] = compile_ns
            stages["cold_share_ns"] = stages.get("cold_share_ns", 0) + _share(compile_ns)
        self.programs.move_to_end(trace_key)
        first, last = program
        inputs = [cursor, meta, draws]
        stage = "round"
        if copying:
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
        outputs = self._execute(stage, geometry, last, inputs, draft, target, stages)
        ver_ns = time.perf_counter_ns() - t_ver
        vkey = "sep_round_ns" if stage == "round" else "sep_verify_ns"
        stages[vkey] = stages.get(vkey, 0) + ver_ns
        stages["verify_share_ns"] = stages.get("verify_share_ns", 0) + _share(ver_ns)
        if not stages.get("verify_replay"):
            stages["sep_cold_ns"] = stages.get("sep_cold_ns", 0) + ver_ns
            stages["cold_share_ns"] = stages.get("cold_share_ns", 0) + _share(ver_ns)
        packet, positions, wide, logits = outputs[:4]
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

        self.head = weakref.ref(head)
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
        self.ar_step = -1
        self.carried = None

    def in_image_block(self, lead):
        return any(lead.offsets[i] // lead.ratio == n // lead.ratio for i, n in self.image_tail)


def decode(driver, states, slots, depth):
    runner = getattr(driver, "_batch_mtp_runner", None)
    if runner is None:
        runner = driver._batch_mtp_runner = _Runner(driver.lm)
    try:
        return runner.run(driver, states, slots, depth)
    except _TraceDeclined as exc:
        stage, geometry = exc.args
        _LOG.exception("Qwen4 MTP %s graph trace failed B=%d depth=%d", stage, len(slots), depth)
        runner.seen.add(geometry)
        return runner._decline(slots, "graph_trace")
