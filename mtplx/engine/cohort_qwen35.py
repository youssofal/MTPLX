"""One recorded Qwen verify program over independently owned request caches."""

from collections import Counter, OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from hashlib import sha256
from itertools import accumulate
from math import prod
from typing import Callable, TYPE_CHECKING

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache

from ..attention_context import (
    attention_phase,
    row_stable_verify,
    row_stable_verify_enabled,
    row_stable_verify_required,
)
from ..backends.geometry import Geometry
from ..compile_state import compiled_step_body
from ..gdn_capture import _gdn_tape_meta, resolve_gdn_capture_backend
from ..batching.cohort_cache import CohortKV, KVLayout, reserve_member_cache
from ..kernels import launch_cuts
from ..kernels.cohort_verify import group_plan, verify_rows
from ..kernels.expert_block import cohort
from ..system_memory import admission_shortfall_bytes, read_system_memory
from . import sites
from .site import compare_outputs, private_copy

CUT = cohort.CUT
_PRIVATE_HISTORY_PRESSURE = "insufficient room for the private cohort verification histories"
if TYPE_CHECKING:
    from ..a3b_mtp_batch import A3BMTPBatchGeometry


def _admit(nbytes):
    memory = read_system_memory()
    return memory is not None and admission_shortfall_bytes(memory, growth_bytes=nbytes, floor="shed") == 0


def _weights(phase):
    """What a phase's programs bind and nothing writes. A proposal also projects through the
    draft output head, which the model's parameter list skips (an underscore attribute); the
    ordinary draft site pins it the same way, so a large compact head is never a refused constant."""
    if phase == "draft":
        from ..draft_program import _pins

        return _pins
    if phase in ("verify", "commit"):
        from . import sites_qwen35

        return sites_qwen35.verify_weights
    return sites.model_arrays


def _site(runtime, phase):
    return sites.site_for(
        runtime,
        "_mtplx_cohort_" + phase,
        "qwen35.cohort." + phase,
        weights=_weights(phase),
        names=sites.named_model_arrays,
        pin_operands=True,
        split=0,
        settle_copies=True,
    )


@lru_cache(maxsize=32)
def _device_read(plan):
    from ..fast_sampling import step_read

    if plan == "greedy":
        def read(logits):
            rows = logits.reshape(-1, logits.shape[-1])
            invalid = mx.logical_or(mx.any(mx.isnan(rows), axis=-1), mx.isinf(mx.max(rows, axis=-1)))
            return mx.argmax(rows, axis=-1), invalid
    else:
        read = partial(step_read, plan=plan)
    return mx.compile(read)


def _member_rows(array, widths):
    """Rectangular rounds use batch views. Ragged verify rows share a single sequence axis."""
    if widths is None:
        return [array[i:i+1] for i in range(array.shape[0])]
    return mx.split(array, list(accumulate(widths[:-1])), axis=1)


def _joined(parts, axis=0):
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=axis)


def _operand_layout(arrays):
    return tuple((tuple(array.shape), array.dtype) for array in arrays)


@lru_cache(maxsize=128)
def _proof_geometry(streams, widths, layouts, operands, bank_starts):
    """Describe short independent histories of the same layout, without retaining any request arrays."""
    count = max(widths) if isinstance(widths, tuple) else widths
    required = streams + count
    leaves = [(shape, dtype, None) for shape, dtype in operands]
    leaves[0] = (*operands[0], "tokens")
    leaves[1] = (*operands[1], "rotary")
    short_layouts = []
    for i, (layout, start) in enumerate(zip(layouts, bank_starts, strict=True)):
        unit = layout.block_size or 1
        blocks = (required + unit - 1) // unit
        capacity = blocks * unit
        short_layouts.append(replace(layout, static_max_offset=capacity if layout.static_max_offset is not None else None,
                                     draft_extent=capacity if layout.draft_extent else 0))
        pages = layout.block_size and layout.quantization is None
        for slot in range(layout.leaves):
            shape, dtype = operands[start + slot]
            if slot == 2:
                leaves[start + slot] = (shape, dtype, i % streams + 1)
            else:
                size = list(shape)
                size[0 if pages else 2] = blocks if pages else capacity
                leaves[start + slot] = (tuple(size), dtype, "scale" if slot > 2 else None)
    return streams, widths, tuple(short_layouts), tuple(leaves)


def _proof_operands(leaves, vocab):
    """Use reproducible, distinct inputs for each member and strictly positive quantization scales."""
    arrays = []
    for i, (shape, dtype, value) in enumerate(leaves):
        if value == "tokens":
            array = ((mx.arange(prod(shape)) * 17 + 1) % vocab).reshape(shape)
        elif value == "rotary":
            array = -mx.arange(prod(shape)).reshape(shape)
        elif isinstance(value, int):
            array = mx.full(shape, value, dtype)
        elif mx.issubdtype(dtype, mx.floating):
            low, high = (0.01, 0.03) if value == "scale" else (-0.125, 0.125)
            array = mx.random.uniform(low, high, shape=shape, key=mx.random.key(i))
        else:
            array = mx.random.randint(0, 128, shape=shape, key=mx.random.key(i))
        arrays.append(array.astype(dtype))
    mx.eval(*arrays)
    return arrays


class CohortProgram:
    """Inputs are token rows, per-request positions, and explicit mutable leaves.

    The compiled scalar calls are the reference at every new shape. A shared
    expert graph only serves after all its outputs match those calls, including
    the state for a rejection. ReplaySite then checks the recorded Metal
    program against the selected graph.
    """

    def __init__(self, runtime, geometry, phase, *, capture_backend=None):
        self.runtime = runtime
        self.geometry = geometry
        self.phase = phase
        self.target = phase in ("verify", "commit")
        self.draft_row = None
        if phase == "draft" and getattr(runtime, "mtp_adapter_path", None) is None:
            from ..kernels import draft_step
            self.draft_row = draft_step.cohort_forward(runtime)
        self.site = _site(runtime, phase)
        self.backend = resolve_gdn_capture_backend(capture_backend)
        self.tape = phase == "verify" and self.backend == "linear_gdn_from_conv_tape"
        # The tape is small. Only a rejected proposal needs a prefix replay.
        self.capture_fields = ("conv_states", "tape", "conv_out", "g") if self.tape else ("conv_states", "states")
        if self.tape and phase == "verify":
            text = getattr(runtime.model, "language_model", runtime.model)
            self.recurrent_metadata = {
                i: _gdn_tape_meta(layer.linear_attn) for i, layer in enumerate(text.model.layers) if layer.is_linear
            }
        self.compiled = OrderedDict()
        self.choices = OrderedDict()
        self.last_route = "unseen"
        self.last_grouped = False
        self.last_shared_expert_layers = 0
        self.shared_layers_by_width = {}
        self.checked_residual_widths = set()
        self.checked_output_widths = set()
        self.last_decline = None
        self.last_indirect = 0
        self.last_verify_cuts = {}
        self.last_cut_refusals = ()
        self.last_shared_inputs = False
        self.last_support = None
        self._rotary_origins = ()
        self._rotary_deltas = None

    def _deltas(self, rows):
        origins = tuple(row.rope_delta for row in rows)
        if len(origins) == len(self._rotary_origins) and all(a is b for a, b in zip(origins, self._rotary_origins)):
            return self._rotary_deltas
        # The origin belongs to the request. Reuse the same small replay
        # operand until a request joins, leaves or restores another origin.
        if all(delta is None for delta in origins):
            packed = mx.zeros((len(origins),), dtype=mx.int32)
        else:
            zero = mx.array(0, mx.int32)
            packed = mx.stack([zero if delta is None else delta.reshape(()) for delta in origins])
        self._rotary_origins, self._rotary_deltas = origins, packed
        return packed

    def _compiled(self, layouts, grouped, widths=None, *, row_stable=False):
        key = (layouts, grouped, widths, bool(row_stable))
        if key not in self.compiled:
            if len(self.compiled) >= 96:
                self.compiled.popitem(last=False)
            receipts = {}
            def trace(*inputs):
                with launch_cuts.capture_forward() as routes:
                    outputs = self._step(*inputs, layouts=layouts, grouped=grouped, widths=widths, row_stable=row_stable)
                receipts[_operand_layout(inputs)] = routes
                return outputs
            graph = mx.compile(trace)
            def call(*inputs):
                outputs = graph(*inputs)
                receipts[_operand_layout(inputs)].publish()
                return outputs
            self.compiled[key] = call
        self.compiled.move_to_end(key)
        return self.compiled[key]

    def _step(self, tokens, deltas, *leaves, layouts, grouped, widths, row_stable=False):
        streams = deltas.shape[0]
        row_axis = 1 if widths is not None else 0
        kinds = self.geometry.layer_kinds if self.target else ("full_attention",)
        row_caches = [[] for _ in range(streams)]
        args = iter(leaves)
        banks = iter(layouts)
        hidden = next(args) if not self.target else None
        for kind in kinds:
            if kind == "linear_attention":
                for cache in row_caches:
                    entry = ArraysCache(2)
                    entry[0], entry[1] = next(args), next(args)
                    cache.append(entry)
            else:
                for row, cache in enumerate(row_caches):
                    spec = next(banks)
                    cache.append(spec.shadow([next(args) for _ in range(spec.leaves)], deltas[row]))
        if self.phase == "verify":
            with attention_phase("decode_verify"), compiled_step_body(), row_stable_verify(row_stable):
                results = verify_rows(
                    self.runtime.model,
                    _member_rows(tokens, widths),
                    row_caches,
                    grouped=grouped,
                    backend=self.backend,
                )
            outputs = [mx.concatenate([r[i] for r in results], axis=row_axis) for i in (0, 1)]
        elif self.phase == "commit":
            with attention_phase("decode_verify"), compiled_step_body(), row_stable_verify(row_stable):
                results = verify_rows(
                    self.runtime.model,
                    [tokens[i : i + 1] for i in range(streams)],
                    row_caches,
                    grouped=False,
                    backend=self.backend,
                )
            outputs = [mx.concatenate([r[i] for r in results], axis=0) for i in (0, 1)]
        else:
            exact_draft = self.draft_row is not None and all(layout.draft_extent for layout in layouts)
            # The stock proposal is an ordinary decode forward. Its proved
            # scalar gates and expert products use that same arithmetic when
            # their Metal operations are recorded here.
            with attention_phase("ar_decode"), (nullcontext() if exact_draft else compiled_step_body()):
                prepared = None
                if grouped == "shared_inputs":
                    from ..kernels import draft_input_norms, token_embedding
                    text = getattr(self.runtime.model, "language_model", self.runtime.model)
                    embeddings = token_embedding.lookup(text.model.embed_tokens, tokens)
                    prepared = draft_input_norms.output(text.mtp, embeddings, hidden,
                                                        self.runtime.contract.concat_order, streams=streams)
                    if prepared is None:
                        raise ValueError("the model no longer serves this draft input layout")
                draft_inputs = [{}] * streams if prepared is None else [
                    {"joined_inputs": prepared[i:i+1]} for i in range(streams)
                ]
                if exact_draft:
                    values = [
                        self.draft_row(hidden[i:i+1], tokens[i:i+1], cache[0], layout.draft_extent,
                                       None if prepared is None else (embeddings[i:i+1], prepared[i:i+1]))
                        for i, (cache, layout) in enumerate(zip(row_caches, layouts, strict=True))
                    ]
                    outputs = [mx.concatenate(column) for column in zip(*values, strict=True)]
                elif self.phase == "draft":
                    values = [
                        self.runtime.draft_mtp(
                            hidden[i : i + 1],
                            tokens[i : i + 1],
                            mtp_cache=cache,
                            return_hidden=True,
                            mtp_hidden_variant="post_norm",
                            **draft_inputs[i],
                        )
                        for i, cache in enumerate(row_caches)
                    ]
                    outputs = [mx.concatenate(column) for column in zip(*values, strict=True)]
                else:
                    values = [
                        self.runtime.update_mtp_cache(
                            hidden[i : i + 1],
                            tokens[i : i + 1],
                            mtp_cache=cache,
                            mtp_hidden_variant="post_norm",
                            **draft_inputs[i],
                        )
                        for i, cache in enumerate(row_caches)
                    ]
                    outputs = [mx.concatenate(values)]
        for i, kind in enumerate(kinds):
            if kind == "linear_attention":
                # A request owns its recurrent state and rollback tape. Returning
                # the leaves directly avoids copying them into a shared buffer
                # whose alias layout changes when only one member rolls back.
                for cache, result in zip(row_caches, results, strict=True):
                    if self.phase == "commit":
                        outputs.extend((cache[i][0], cache[i][1]))
                    else:
                        outputs.extend(result[2][i][name] for name in self.capture_fields)
                        if self.tape:
                            outputs.append(cache[i][1])
            else:
                for cache in row_caches:
                    outputs.extend(cache[i].cache)
        return tuple(outputs)

    def _solo_rows(self, layouts, tokens, deltas, *leaves, widths=None, row_stable=False):
        """Separate compiled B1 invocations form the oracle, also when a joint kernel declines."""
        kinds = self.geometry.layer_kinds if self.target else ("full_attention",)
        inputs = [[row, deltas[i:i+1]] for i, row in enumerate(_member_rows(tokens, widths))]
        args = iter(leaves)
        banks = iter(layouts)
        member_layouts = [[] for _ in inputs]
        if not self.target:
            hidden = next(args)
            for i, row in enumerate(inputs):
                row.append(hidden[i : i + 1])
        for kind in kinds:
            if kind == "linear_attention":
                for row in inputs:
                    row.extend((next(args), next(args)))
            else:
                for row, member in zip(inputs, member_layouts, strict=True):
                    spec = next(banks)
                    member.append(spec)
                    row.extend(next(args) for _ in range(spec.leaves))
        outputs = [
            iter(self._compiled(tuple(member), False, row_stable=row_stable)(*row))
            for row, member in zip(inputs, member_layouts, strict=True)
        ]
        banks = iter(layouts)
        row_axis = 1 if widths is not None else 0

        def collect():
            return _joined([next(row) for row in outputs], row_axis)

        flat = [collect()] if self.phase == "append" else [collect(), collect()]
        for kind in kinds:
            for row in outputs:
                n = len(self.capture_fields) + int(self.tape) if kind == "linear_attention" else next(banks).leaves
                flat.extend(next(row) for _ in range(n))
        return tuple(flat)

    def _qualify_group(self, key, *, row_stable=False):
        from ..kernels.first_use import Mismatch, gpu_minima

        streams, width, layouts, leaves = key
        layers = getattr(self.runtime.model, "language_model", self.runtime.model).model.layers
        counts = width if isinstance(width, tuple) else None
        rows = sum(counts) if counts is not None else streams * width
        if rows > 32 or rows * self.geometry.experts.per_token > 1024:
            return None, "more token rows than the grouped expert kernel takes"
        if self.phase == "verify":
            with row_stable_verify(row_stable):
                routes = [route for layer in layers if (route := group_plan(layer, width)) is not None]
            self.shared_layers_by_width[(width, row_stable)] = len(routes)
            modes = []
            if routes:
                pairable = any(binding.geometry.routed_in == binding.geometry.routed_up
                               and plan.routed["routed_in"] == plan.routed["routed_up"] for binding, plan in routes)
                if pairable:
                    modes.append("paired")
                modes.append("separate")
            if counts is None or len(set(counts)) < streams:
                # A slower grouped expert product need not disqualify shared
                # attention, recurrent and normalization kernels.
                modes.append("shared_rows")
            if not modes:
                return None, "no complete expert plan or equal-width members"
        else:
            from ..kernels import draft_input_norms
            text = getattr(self.runtime.model, "language_model", self.runtime.model)
            allowed = getattr(getattr(text, "mtp", None), "_mtplx_draft_norm_widths", ()) or ()
            if not launch_cuts.requested(draft_input_norms.CUT) or width not in allowed:
                return None, "draft input pair unavailable at this member width"
            modes = ("shared_inputs",)
        if not _admit(4 * sum(prod(shape) * dtype.size for shape, dtype, _ in leaves)):
            return None, _PRIVATE_HISTORY_PRESSURE
        scalar = partial(self._solo_rows, layouts, widths=counts, row_stable=row_stable)
        samples = None

        def fixture():
            nonlocal samples
            if samples is None:
                samples = _proof_operands(leaves, self.geometry.vocab)
            return samples

        def isolated_inputs(arrays):
            copies = [private_copy(array) for array in arrays]
            mx.eval(*copies)
            return copies

        def prove():
            with launch_cuts.capture_forward():
                reference = scalar(*isolated_inputs(fixture()))
                mx.eval(*reference)
                diff = compare_outputs(joint(*isolated_inputs(fixture())), reference)
            return (None, Mismatch(f"cohort differs at output {diff['output']}")) if diff else (True, None)

        proofs = getattr(self.runtime, "kernel_proofs", None)
        if self.phase == "verify" and proofs is not None:
            from ..kernels import residual_norm
            with row_stable_verify(False):
                for rows, members in Counter(counts or (width,) * streams).items():
                    if members > 1:
                        self.bind_output_width(rows, proofs)
                if launch_cuts.requested(residual_norm.CUT):
                    for rows, members in Counter(counts or (width,) * streams).items():
                        if members > 1 and (rows, members) not in self.checked_residual_widths:
                            residual_norm.install(layers, proofs, streams=members, row_widths=(rows,))
                            self.checked_residual_widths.add((rows, members))

        def race(_plan):
            operands = [*_weights(self.phase)(self.runtime), *sites.persistent_operands()]
            with launch_cuts.capture_forward():
                return gpu_minima(scalar, joint, fixture(), pinned=operands,
                                  include_encode=True, fresh_inputs=isolated_inputs)

        requested_cuts = sorted(name for name in launch_cuts.CUTS if launch_cuts.requested(name))
        identity = [self.phase, streams, width, self.backend, requested_cuts, sha256(repr(key).encode()).hexdigest()[:24]]
        if row_stable:
            identity.append("row_stable")
        reasons = []
        with row_stable_verify(row_stable):
            for mode in modes:
                joint = self._compiled(layouts, mode, counts, row_stable=row_stable)
                _, reason = prove() if proofs is None else proofs.decide(CUT, [*identity, mode], prove, race=race, idle=False)
                if reason is None:
                    return mode, None
                reasons.append(f"{mode}: {reason}")
        return None, ", ".join(reasons)

    def bind_output_width(self, width, proofs):
        if width not in self.checked_output_widths:
            from ..kernels.cohort_verify import install_output_projections
            text = getattr(self.runtime.model, "language_model", self.runtime.model)
            install_output_projections(text, width, proofs)
            self.checked_output_widths.add(width)

    def __call__(self, tokens, cache, hidden=None, *, sampler=None, widths=None, row_stable=None):
        from ..fast_sampling import sparse_distributions_from_step_read, step_read_plan

        self.last_support = None
        streams = len(widths) if widths is not None else tokens.shape[0]
        counts = widths if widths is not None else (int(tokens.shape[1]),) * streams
        width_key = widths if widths is not None else counts[0]
        first_kv = next(entry for entry in cache if isinstance(entry, CohortKV))
        deltas = self._deltas(first_kv.rows)
        flat = [tokens, deltas]
        if hidden is not None:
            flat.append(hidden)
        windows = []
        bank_layouts = []
        bank_starts = []
        for entry in cache:
            if isinstance(entry, CohortKV):
                for i, (row, width) in enumerate(zip(entry.rows, counts, strict=True)):
                    start = len(flat)
                    layout = KVLayout.of(row)
                    if self.draft_row and width == 1 and not layout.block_size:
                        from ..graphbank import _dense_lane_rows
                        extent = min(row.keys.shape[2], _dense_lane_rows(entry.bounds[i] + 1, 1, row.step))
                        layout = replace(layout, draft_extent=extent)
                    bank_layouts.append(layout)
                    bank_starts.append(start)
                    flat.extend(row.cache)
                    # Physical pages store adjacent block and token axes. Dense
                    # and packed banks (including their scales) are head-major.
                    axis = (0, 1) if layout.block_size and layout.quantization is None else 2
                    windows.extend((start + slot, axis, start + 2, width)
                                   for slot in range(layout.leaves) if slot != 2)
            elif isinstance(entry, tuple):
                # The member's actual recurrent leaves enter the recorder. Packing belongs to its shared tile.
                for row in entry:
                    flat.extend((row[0], row[1]))
            elif streams == 1:
                flat.extend((entry[0], entry[1]))
            else:
                # A caller holding already packed recurrent tensors uses their existing request views.
                for i in range(streams):
                    flat.extend((entry[0][i:i+1], entry[1][i:i+1]))
        # Capacities are per request. Neither another request's maximum offset
        # nor a padding row changes an attention reduction.
        layouts = tuple(bank_layouts)
        if not self.target:
            row_stable = False
        elif row_stable is not None:
            row_stable = bool(row_stable) or row_stable_verify_required()
        else:
            row_stable = bool(
                row_stable_verify_required()
                or (sampler is not None and sampler.temperature <= 0 and row_stable_verify_enabled())
            )
        family = _proof_geometry(streams, width_key, layouts, _operand_layout(flat), tuple(bank_starts))
        scalar = partial(self._solo_rows, layouts, widths=widths, row_stable=row_stable)
        selected = scalar
        mode = None
        reason = None
        if self.phase in ("verify", "draft", "append") and streams > 1:
            choice_key = (family, row_stable)
            if choice_key in self.choices:
                self.choices.move_to_end(choice_key)
                mode, reason = self.choices[choice_key]
            else:
                mode, reason = self._qualify_group(family, row_stable=row_stable)
                if reason != _PRIVATE_HISTORY_PRESSURE:
                    if len(self.choices) >= 96:
                        self.choices.popitem(last=False)
                    self.choices[choice_key] = mode, reason
                if reason:
                    launch_cuts.declined(CUT, reason)
            if mode is not None:
                selected = self._compiled(layouts, mode, widths, row_stable=row_stable)
        plan = None
        if sampler is not None and not sampler.presence_penalty and not sampler.frequency_penalty:
            plan = "greedy" if sampler.temperature <= 0 else step_read_plan(sampler)
        program_key = (self.phase, mode, streams, width_key, layouts, plan, row_stable)
        ticket = self.site.begin(program_key, flat, admit=_admit, extra_refs=1, windows=windows,
                                 protect_banks=True, kin=(self.phase, mode, family, plan, row_stable))
        try:
            if ticket.native:
                out = ticket.outputs
                routes = ticket.entry.forward_routes
            else:
                # A scalar graph per member still forms one physical verify.
                # All repeated layer/member refusals are counted once here.
                with launch_cuts.capture_forward() as routes, row_stable_verify(row_stable):
                    out = selected(*flat)
            if not ticket.native and plan is not None:
                out = (*out, *_device_read(plan)(out[0]))
            ticket.finish(out)
        except BaseException as exc:
            ticket.abandon("cohort_graph_error", f"{type(exc).__name__}: {exc}")
            raise
        if not ticket.native and ticket.entry is not None:
            ticket.entry.forward_routes = routes
        if routes is not None:
            routes.publish()
        self.last_cut_refusals = tuple(sorted(routes.refused)) if routes is not None else ()
        self.last_route = "native" if ticket.native else ticket.reason
        self.last_grouped = self.phase == "verify" and mode in ("paired", "separate")
        self.last_shared_expert_layers = self.shared_layers_by_width.get((width_key, row_stable), 0) if self.last_grouped else 0
        self.last_decline = reason
        self.last_indirect = ticket.entry.cut_dispatches.get("indirect_dispatches", 0) if ticket.native else 0
        self.last_verify_cuts = ({name: count for name, count in ticket.entry.cut_dispatches.items()
                                  if name != "indirect_dispatches"} if ticket.native and self.phase == "verify" else {})
        self.last_shared_inputs = (ticket.native and mode == "shared_inputs"
                                   and ticket.entry.cut_dispatches.get("draft_input_norms") == 1)
        if ticket.native and self.last_grouped:
            launch_cuts.model_verdict(CUT, None)
            launch_cuts.engaged(CUT)
        leaves = iter(out[1 if self.phase == "append" else 2:])
        captures = {}
        for i, entry in enumerate(cache):
            if isinstance(entry, CohortKV):
                for row in entry.rows:
                    row.cache[:] = [next(leaves) for _ in row.cache]
            else:
                capture = self._restore_recurrent(entry, leaves, streams, widths)
                if capture is not None:
                    captures[i] = capture
        arrays = tuple(leaves)
        if arrays and plan is not None:
            if plan == "greedy":
                ids, invalid = arrays
                reads = [None if bad else tok for tok, bad in zip(ids.tolist(), invalid.tolist(), strict=True)]
            else:
                reads = sparse_distributions_from_step_read(arrays, plan, out[0], sampler)
            if reads is not None:
                boundaries = list(accumulate(counts, initial=0))
                self.last_support = [reads[start:end] for start, end in zip(boundaries, boundaries[1:])]
        if self.phase == "verify":
            return out[0], out[1], captures
        return (out[0], out[1]) if self.phase in ("draft", "commit") else out[0]

    def _restore_recurrent(self, entry, leaves, streams, widths):
        individual = isinstance(entry, tuple)
        captures, convs, states = [], [], []
        for i in range(streams):
            if self.phase == "commit":
                conv, final = next(leaves), next(leaves)
            else:
                capture = {name: next(leaves) for name in self.capture_fields}
                conv = capture["conv_states"][:, -1]
                if self.tape:
                    previous = entry[i][1] if individual else entry[1]
                    capture["state_in"] = previous if individual or streams == 1 else previous[i:i+1]
                    final = next(leaves)
                else:
                    final = capture["states"][:, -1]
                captures.append(capture)
            if individual:
                entry[i][0], entry[i][1] = conv, final
            else:
                convs.append(conv)
                states.append(final)
        if not individual:
            entry[0], entry[1] = _joined(convs), _joined(states)
        if not captures:
            return None
        if streams == 1:
            return captures[0]
        if individual:
            return {name: tuple(member[name] for member in captures) for name in captures[0]}
        return {name: _joined([member[name] for member in captures], int(widths is not None and name != "state_in"))
                for name in captures[0]}


def bind(runtime, *, capture_backend=None):
    from ..artifacts import load_config

    geometry = Geometry.from_config(load_config(runtime.model_path))
    verify, draft, append = (
        CohortProgram(runtime, geometry, phase, capture_backend=capture_backend)
        for phase in ("verify", "draft", "append")
    )
    return geometry, verify, draft, append


def prefill(
    runtime,
    prompt_ids,
    *,
    abort_check=None,
    vision_splice=None,
    observability=None,
    **options,
):
    """The same scalar prefill, image cache identity and disk restore as a solo request."""
    from ..dense_mrope import dense_mrope_scope, state_of
    from ..generation import restore_or_prefill_prompt_state

    with dense_mrope_scope(state_of(vision_splice)):
        state = restore_or_prefill_prompt_state(
            runtime,
            prompt_ids,
            base_hidden_variant="post_norm",
            mtp_hidden_variant="post_norm",
            mtp_history_policy="committed",
            abort_check=abort_check,
            vision_splice=vision_splice,
            **options,
        )
    if observability is not None:
        observability.update(
            session_cache_hit=state.cache_hit,
            cached_tokens=state.cached_tokens,
            ssd_cache_hit=state.ssd_cache_hit,
            ssd_cached_tokens=state.ssd_cached_tokens,
            ssd_restore_s=state.ssd_restore_s,
            new_prefill_tokens=state.suffix_tokens,
            prompt_eval_time_s=state.prompt_eval_time_s,
            cache_source=state.cache_source,
            cache_miss_reason=state.cache_miss_reason,
            # The same chunk report a solo request logs: where its prefill forwards ended.
            prefill_forwards=dict(getattr(state, "prefill_forwards", None) or {}),
        )
    return (
        state.trunk_cache,
        state.logits,
        state.hidden,
        state.committed_mtp_cache,
        state.prompt_eval_time_s,
        state.prompt_mtp_history_time_s,
        state.mtp_history_position_base,
        tuple(state.gdn_boundaries),
    )


@dataclass
class NativeCohortLane:
    geometry: "A3BMTPBatchGeometry"
    config_fingerprint: str
    prefill_request: Callable
    native_programs: tuple[CohortProgram, CohortProgram, CohortProgram]
    commit_token: CohortProgram
    selfcheck: dict
    verify_strategy: str = "capture_commit"
    numerics_profile = "b1-exact"
    route_id = "qwen35_native_cohort"
    attention_route_id = "request_local_kv"


def install(
    runtime,
    *,
    speculative_depth=1,
    cohort_slots=8,
    prefill_chunk_tokens=2048,
    capture_backend=None,
    verify_strategy="capture_commit",
):
    from ..a3b_mtp_batch import A3BMTPBatchGeometry
    from ..artifacts import load_config
    from ..backends.signature import text_section

    config = load_config(runtime.model_path)
    geometry, verify, draft, append = bind(runtime, capture_backend=capture_backend)
    if (proofs := getattr(runtime, "kernel_proofs", None)) is not None:
        verify.bind_output_width(speculative_depth + 1, proofs)
    batch = A3BMTPBatchGeometry(
        cohort_slots=cohort_slots,
        speculative_depth=speculative_depth,
        verify_tokens=1 + speculative_depth,
        projection_rows=cohort_slots * (1 + speculative_depth),
        prefill_chunk_tokens=prefill_chunk_tokens,
        hidden_size=geometry.width,
        vocab_size=geometry.vocab,
        hidden_layers=geometry.layers,
        num_kv_heads=geometry.kv_heads,
        head_dim=geometry.head_dim,
        experts=geometry.experts.count,
        experts_per_token=geometry.experts.per_token,
        max_context_tokens=int(text_section(config)["max_position_embeddings"]),
    )
    return NativeCohortLane(
        geometry=batch,
        config_fingerprint=repr(geometry),
        prefill_request=partial(prefill, runtime),
        native_programs=(verify, draft, append),
        commit_token=CohortProgram(runtime, geometry, "commit", capture_backend=capture_backend),
        selfcheck={
            "ok": launch_cuts.serves(CUT),
            "proof": "expert grouping at install, scalar and native checks per shape",
        },
        verify_strategy=verify_strategy,
    )


def run_members(program, steps, *, sampler=None, row_stable=None):
    """Bind the live members of one round. KV allocations remain in their individual request rows."""
    from ..dense_mrope import dense_mrope_scope

    if len(steps) == 1:
        _, ids, entries, hidden = steps[0]
        with dense_mrope_scope(None):
            return [program(ids, entries, hidden, sampler=sampler, row_stable=row_stable)]
    counts = tuple(int(step[1].shape[1]) for step in steps)
    widths = counts if len(set(counts)) > 1 else None
    if widths is not None and program.phase != "verify":
        raise ValueError(f"different token widths in {program.phase}")
    ids = mx.concatenate([step[1] for step in steps], axis=1 if widths is not None else 0)
    hidden = None if steps[0][3] is None else mx.concatenate([step[3] for step in steps], axis=0)
    grouped_cache = []
    for entries in zip(*(step[2] for step in steps), strict=True):
        if isinstance(entries[0], CohortKV):
            # Binding peers to a program takes references, without expanding or copying their banks.
            grouped_cache.append(CohortKV.bind(entries))
        else:
            grouped_cache.append(entries)
    with dense_mrope_scope(None):
        output = program(ids, grouped_cache, hidden, sampler=sampler, widths=widths, row_stable=row_stable)
    if program.phase == "append":
        return [output[i : i + 1] for i in range(len(steps))]
    if program.phase == "draft":
        return [(output[0][i : i + 1], output[1][i : i + 1]) for i in range(len(steps))]
    logits, hidden_out, captures = output
    logits_rows, hidden_rows = _member_rows(logits, widths), _member_rows(hidden_out, widths)
    by_member = [{index: {} for index in captures} for _ in steps]
    for index, capture in captures.items():
        for name, leaf in capture.items():
            parts = leaf if isinstance(leaf, tuple) else _member_rows(leaf, None if name == "state_in" else widths)
            for i, part in enumerate(parts):
                by_member[i][index][name] = part
    return list(zip(logits_rows, hidden_rows, by_member, strict=True))


def final_state(lane, request, row, cache, mtp_cache, tokens, logits, hidden, reason, checkpoints):
    """Hand the ordinary session bank scalar caches at the exact emitted token boundary."""
    from ..dense_mrope import dense_mrope_scope
    from ..generation import GenerationFinalState

    def unpack(entries):
        scalar = []
        for entry in entries:
            if isinstance(entry, CohortKV):
                scalar.append(entry.rows[row].demote())
            else:
                c = ArraysCache(2)
                c[0], c[1] = entry[0][row : row + 1], entry[1][row : row + 1]
                scalar.append(c)
        return scalar

    expected = len(request.prompt_ids) + len(tokens)
    positions = {entry.bounds[row] for entry in cache if isinstance(entry, CohortKV)}
    aligned = len(positions) == 1
    position = next(iter(positions)) if aligned else -1
    aligned = aligned and all(entry.bounds[row] == position - 1 for entry in mtp_cache)
    if aligned and position == expected - 1 and tokens:
        # The correction or bonus has already been emitted. Both histories
        # still need that one token, just as at the end of solo MTP.
        token = mx.array([[tokens[-1]]], dtype=mx.int32)
        reserve_member_cache(cache, 1)
        reserve_member_cache(mtp_cache, 1)
        commit_row_stable = bool(
            row_stable_verify_required()
            or (
                getattr(request, "sampler", None) is not None
                and request.sampler.temperature <= 0
                and row_stable_verify_enabled()
            )
        )
        with dense_mrope_scope(None):
            appended = lane.native_programs[2](token, mtp_cache, hidden)
            last, hidden = lane.commit_token(token, cache, row_stable=commit_row_stable)
            logits = last[:, -1, :]
            mx.eval(appended, logits, hidden)
    target, history = unpack(cache), unpack(mtp_cache)
    target_positions = {entry.offset for entry in target if not isinstance(entry, ArraysCache)}
    safe = aligned and target_positions == {expected} and all(entry.offset == expected - 1 for entry in history)
    return GenerationFinalState(
        final_trunk_cache=target,
        final_logits=logits,
        final_hidden=hidden,
        final_committed_mtp_cache=history,
        generated_token_ids=tuple(tokens),
        safe_to_commit=safe,
        finish_reason=reason,
        mtp_history_policy="committed",
        prompt_gdn_boundaries=checkpoints,
    )
