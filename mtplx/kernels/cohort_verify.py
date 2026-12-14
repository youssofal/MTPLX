"""Build the shared expert and projection operations in a request-local verify walk."""

from collections import defaultdict

import mlx.core as mx
import mlx.nn as nn

from ..attention_context import row_stable_verify, row_stable_verify_required
from ..gdn_capture import verify_layer_steps
from . import expert_block, launch_cuts, parallel_projections
from .expert_block import cohort, products
from .expert_block.geometry import Unfit, dense_product


def install_output_projections(text, width, proofs):
    """Find each original output matrix's scalar arithmetic at its member width."""
    from . import attention_verify, recurrent_projections, verify_head

    matrices = defaultdict(list)
    for layer in text.model.layers:
        if layer.is_linear:
            matrices[recurrent_projections.CUT, "cohort_recurrent_output"].append(layer.linear_attn.out_proj)
        else:
            matrices[attention_verify.PROJECTIONS, "cohort_attention_output"].append(layer.self_attn.o_proj)
    if not text.args.tie_word_embeddings:
        matrices[verify_head.CUT, "cohort_vocabulary_output"].append(text.lm_head)
    with row_stable_verify(False):
        for (cut, kind), items in matrices.items():
            if not launch_cuts.requested(cut):
                continue
            groups = defaultdict(list)
            refused = set()
            for matrix in items:
                if type(matrix) is not nn.QuantizedLinear or matrix.scales.dtype not in (mx.bfloat16, mx.float16):
                    refused.add("output projection requires its original type or forward")
                    continue
                try:
                    shape = dense_product(matrix, kind)
                except Unfit as exc:
                    refused.add(str(exc))
                    continue
                groups[shape, matrix.scales.dtype].append(matrix)
            for reason in sorted(refused):
                launch_cuts.declined(cut, f"{kind}: {reason}", at_install=True)
            for (shape, dtype), group in groups.items():
                forms, why = parallel_projections.select((group[0],), (group[-1],), (shape,), width,
                    launch_cuts.COMPILED, proofs, cut=cut, names=("projected",), kind=kind)
                if forms is None:
                    launch_cuts.declined(cut, f"{kind} at {width} rows: {why}", at_install=True)
                    continue
                row_stable_form = None
                if width == 1:
                    if forms[0] in (products.FAST, products.PLAIN):
                        row_stable_form = forms[0]
                else:
                    existing_one = getattr(group[0], "_mtplx_cohort_output_rows", {}).get(1)
                    if existing_one is not None and existing_one[1] in (products.FAST, products.PLAIN):
                        row_stable_form = existing_one[1]
                    else:
                        stable_forms, _ = parallel_projections.select(
                            (group[0],), (group[-1],), (shape,), 1,
                            launch_cuts.COMPILED, proofs, cut=cut, names=("projected",), kind=kind,
                        )
                        if stable_forms is not None and stable_forms[0] in (products.FAST, products.PLAIN):
                            row_stable_form = stable_forms[0]
                for matrix in group:
                    plans = getattr(matrix, "_mtplx_cohort_output_rows", {})
                    plans[width] = (shape, forms[0], dtype)
                    matrix._mtplx_cohort_output_rows = plans
                    if row_stable_form is not None:
                        stable = getattr(matrix, "_mtplx_cohort_output_row_stable", {})
                        stable[width] = (shape, row_stable_form, dtype)
                        matrix._mtplx_cohort_output_row_stable = stable


def _output_plan(matrix, width):
    if row_stable_verify_required() and width > 1:
        return getattr(matrix, "_mtplx_cohort_output_row_stable", {}).get(width)
    return getattr(matrix, "_mtplx_cohort_output_rows", {}).get(width)


def _output_members(matrix, cut, kind, width, streams, forward):
    """Collect just the ordinary projections reached by this group. Other routes keep their output."""
    plan = _output_plan(matrix, width)
    if streams == 1 or plan is None or not launch_cuts.requested(cut):
        return [forward(i, None) for i in range(streams)]
    shape, form, dtype = plan
    collected, results = [], []

    def collect(value):
        if value.shape != (1, width, shape.inputs) or value.dtype != dtype:
            launch_cuts.declined(cut, f"{kind} input layout differs from its first-use check")
            return matrix(value)
        collected.append((len(results), value))
        return value

    for i in range(streams):
        results.append(forward(i, collect))
    if len(collected) == 1:
        index, value = collected[0]
        results[index] = matrix(value), results[index][1]
    elif collected:
        indices, rows = zip(*collected, strict=True)
        (output,) = parallel_projections.launch((matrix,), (shape,), (form,), mx.concatenate(rows, axis=1),
                                              names=("projected",), kind=kind, rows_per_stream=width)
        for index, value in zip(indices, mx.split(output, len(indices), axis=1), strict=True):
            results[index] = value, results[index][1]
        launch_cuts.engaged(cut)
    return results


def group_plan(layer, width):
    if not launch_cuts.requested(expert_block.CUT):
        return None
    raw_binding = getattr(layer, expert_block._ATTR, None)
    if raw_binding is None:
        return None
    binding = getattr(raw_binding, "_inner", raw_binding)
    plans_map = getattr(binding, "plans", None)
    if not plans_map:
        return None
    top_k = int(getattr(getattr(binding, "geometry", None), "top_k", 0))
    if raw_binding is not binding and top_k > 8:
        return None
    widths = tuple(dict.fromkeys(width)) if isinstance(width, tuple) else (width,)
    if row_stable_verify_required():
        binding_widths = getattr(binding, "widths", None)
        if binding_widths is not None and any(w not in binding_widths for w in widths):
            return None
        if any(w not in expert_block.WIDTHS or (top_k > 0 and w * top_k >= expert_block._SORTED_PAIRS) for w in widths):
            return None
        plan = plans_map.get((1, expert_block.COMPILED))
        if plan is None or plan.kernels != 4:
            return None
        all_forms = (*plan.front.values(), *plan.routed.values(), *plan.ending.values())
        if any(form not in (products.FAST, products.PLAIN) for form in all_forms):
            return None
        return binding, plan
    plans = [plans_map.get((w, expert_block.COMPILED)) for w in widths]
    if any(p is None or p.kernels != 4 for p in plans):
        return None
    plan = plans[0]
    if any((p.front, p.routed, p.ending) != (plan.front, plan.routed, plan.ending) for p in plans[1:]):
        # A solo width that uses a different reduction must retain that arithmetic.
        return None
    forms = (
        plan.routed["routed_in"],
        plan.routed["routed_up"],
        plan.ending["routed_down"],
    )
    if any(form not in (products.FAST, products.PLAIN) for form in forms):
        return None
    return binding, plan


def _recurrent_members(members, backend):
    """Run the selected scalar recurrent tile over independent heads of every stream."""
    from ..gdn_capture import (
        _gdn_input_projections,
        _gdn_tape_meta,
        gdn_forward_with_capture,
    )
    from ..kernels import recurrent_projections, recurrent_rows

    gdn = members[0][0]
    inputs = [member[1] for member in members]
    caches = [member[3] for member in members]
    streams, width = len(inputs), inputs[0].shape[1]
    bound = getattr(gdn, recurrent_rows._ATTR, None)
    recurrent_cut = getattr(bound, "cut", recurrent_rows.CUT)
    recurrent_ctx = launch_cuts.call_context() or expert_block.COMPILED
    layout = bound.plans.get((width, recurrent_ctx)) if bound is not None else None
    projected = None
    binding = getattr(gdn, "_mtplx_recurrent_inputs", None)
    if binding is not None:
        products_out = recurrent_projections.project(binding, mx.concatenate(inputs, axis=1),
                                                     layer=gdn, rows_per_stream=width)
        if products_out is not None:
            projected = tuple(x.reshape(streams, width, -1) for x in products_out)
    fused = None
    if (
        backend == "linear_gdn_from_conv_tape"
        and layout
        and launch_cuts.requested(recurrent_cut)
        and all(
            mask is None and cache is not None and cache[0] is not None and cache[1] is not None
            for _, _, mask, cache in members
        )
    ):
        if projected is not None:
            qkv, z, b, a = projected
        else:
            qkv, z, b, a = (
                mx.concatenate(parts) for parts in zip(*(_gdn_input_projections(gdn, x) for x in inputs))
            )
        conv = mx.concatenate([entry[0] for entry in caches])
        state = mx.concatenate([entry[1] for entry in caches])
        fused = recurrent_rows.rows(
            gdn,
            qkv,
            z.reshape(streams, width, gdn.num_v_heads, gdn.head_v_dim),
            a,
            b,
            conv,
            state,
            None,
            streams=streams,
        )
    def forward(stream, project):
        _, value, mask, entry = members[stream]
        if fused is None:
            return gdn_forward_with_capture(
                gdn, value, mask=mask, cache=entry, capture_backend=backend, cohort=True,
                projections=None if projected is None else tuple(x[stream:stream+1] for x in projected),
                output_projection=project,
            )
        out, conv_out, conv_states, gates, final, tape, last_conv = fused
        row = slice(stream, stream + 1)
        capture = {
            "conv_states": conv_states[row],
            "conv_out": conv_out[row],
            "g": gates[row],
            "state_in": entry[1],
            "tape": tape[row],
            "gdn_meta": _gdn_tape_meta(gdn),
        }
        entry[0], entry[1] = last_conv[row], final[row]
        entry.advance(width)
        projection = gdn.out_proj if project is None else project
        return projection(out[row].reshape(1, width, -1)), capture

    return _output_members(gdn.out_proj, recurrent_projections.CUT, "cohort_recurrent_output", width, streams, forward)


def _attention_members(members):
    from ..kernels import attention_verify

    attn = members[0][0]
    if type(attn).__call__ is not getattr(type(attn), "_mtplx_attention_with_projections", None):
        return [attn(value, mask=mask, cache=row) for _, value, mask, row in members]
    inputs = [value for _, value, _, _ in members]
    width, streams = inputs[0].shape[1], len(members)
    projected = attention_verify.project(attn, mx.concatenate(inputs, axis=1), rows_per_stream=width)
    rows = ([None] * streams if projected is None
            else list(zip(*(mx.split(value, streams, axis=1) for value in projected), strict=True)))

    def forward(i, project):
        _, value, mask, row = members[i]
        return attn(value, mask=mask, cache=row, projections=rows[i], output_projection=project), None

    results = _output_members(attn.o_proj, attention_verify.PROJECTIONS, "cohort_attention_output", width, streams, forward)
    return [value for value, _ in results]


def _width_groups(members, fn):
    """Head and recurrent kernels keep each member's proven solo width."""
    by_width = {}
    for i, member in enumerate(members):
        by_width.setdefault(int(member[1].shape[1]), []).append(i)
    if len(by_width) == 1:
        return fn(members)
    results = [None] * len(members)
    for indices in by_width.values():
        values = fn([members[i] for i in indices])
        for i, value in zip(indices, values, strict=True):
            results[i] = value
    return results


def _residual_members(members):
    from . import residual_norm

    norm = members[0][0]
    streams = len(members)
    if streams in getattr(norm, "_mtplx_residual_norm_streams", ()):
        inputs = mx.concatenate([member[1] for member in members])
        residuals = mx.concatenate([member[2] for member in members])
        result = residual_norm.output(norm, inputs, residuals, streams=streams)
        if result is not None:
            summed, normalized = result
            return [(summed[i:i+1], normalized[i:i+1]) for i in range(streams)]
    # Each generator evaluates its original post-attention norm when the
    # shared width is unavailable or a diagnostic norm was selected.
    return [None] * streams


def _embed_members(members):
    from . import token_embedding
    ids = mx.concatenate([tokens for _, tokens in members])
    vectors = token_embedding.lookup(members[0][0], ids)
    return mx.split(vectors, len(members), axis=0)


def _head_members(members):
    from ..kernels import verify_head

    text = members[0][0]
    normalized = [member[1] for member in members]
    width = normalized[0].shape[1]
    head = getattr(text, "lm_head", None)
    has_verify_head = all(member[2] is not None for member in members)
    no_verify_head = all(member[2] is None for member in members)
    row_stable = row_stable_verify_required() and width > 1
    if has_verify_head or no_verify_head or not row_stable:
        plan = (
            getattr(head, "_mtplx_cohort_output_rows", {}).get(width)
            if has_verify_head
            else _output_plan(head, width)
        )
        if plan is not None and len(members) > 1 and launch_cuts.requested(verify_head.CUT):
            shape, form, dtype = plan
            if all(value.dtype == dtype and value.shape == (1, width, shape.inputs) for value in normalized):
                (logits,) = parallel_projections.launch((head,), (shape,), (form,), mx.concatenate(normalized, axis=1),
                    names=("projected",), kind="cohort_vocabulary_output", rows_per_stream=width)
                launch_cuts.engaged(verify_head.CUT)
                return mx.split(logits, len(members), axis=1)
        binding = getattr(text, "_mtplx_verify_head_offsets", None)
        if binding is not None and launch_cuts.requested(verify_head.CUT) and binding[0] is text.lm_head:
            head, shape, plans, _ = binding
            if has_verify_head or not row_stable:
                form = plans.get(width)
            else:
                form = plans.get(1) if plans.get(1) in (products.FAST, products.PLAIN) else None
            if form is not None:
                logits = verify_head.launch(head, shape, form, mx.concatenate(normalized, axis=1), [],
                                            rows_per_stream=width)[0]
                return mx.split(logits, len(members), axis=1)
    outputs = []
    for _, value, offsets in members:
        logits = verify_head.output(offsets, value)
        if logits is None:
            logits = text.model.embed_tokens.as_linear(value) if text.args.tie_word_embeddings else text.lm_head(value)
        outputs.append(logits)
    return outputs


def verify_rows(model, ids, row_caches, *, grouped, backend):
    """Walk layers in lockstep. Shared projections use each member's solo reduction order."""
    text = getattr(model, "language_model", model)
    group_experts = grouped in ("paired", "separate")
    if grouped == "shared_rows":
        launch_cuts.declined(cohort.CUT, "expert products kept their independent member plans")
    embeddings = (_width_groups([(text.model.embed_tokens, tokens) for tokens in ids], _embed_members)
                  if grouped else [None] * len(ids))
    jobs = [
        verify_layer_steps(
            model,
            tokens,
            cache,
            True,
            hidden_variant="post_norm",
            capture_backend=backend,
            collect_recurrent=bool(grouped),
            collect_attention=grouped,
            collect_residual=bool(grouped),
            collect_head=grouped,
            input_embeddings=embedding,
        )
        for tokens, cache, embedding in zip(ids, row_caches, embeddings, strict=True)
    ]
    widths = tuple(int(tokens.shape[1]) for tokens in ids)
    results = []

    def _advance(values=None):
        next_awaiting = []
        if values is None:
            for job in jobs:
                try:
                    next_awaiting.append(next(job))
                except StopIteration as end:
                    results.append(end.value)
        else:
            for job, value in zip(jobs, values, strict=True):
                try:
                    next_awaiting.append(job.send(value))
                except StopIteration as end:
                    results.append(end.value)
        if next_awaiting and len(next_awaiting) != len(jobs):
            raise RuntimeError("verify streams diverged across cohort members")
        return next_awaiting

    awaiting = _advance()
    for decoder_layer in text.model.layers:
        if not awaiting:
            break
        if len(awaiting[0]) == 4:
            fn = (lambda group: _recurrent_members(group, backend)) if decoder_layer.is_linear else _attention_members
            values = _width_groups(awaiting, fn)
            awaiting = _advance(values)
        if grouped:
            residuals = _width_groups(awaiting, _residual_members)
            awaiting = _advance(residuals)
        if not awaiting:
            break
        if any(len(item) != len(awaiting[0]) or item[0] is not awaiting[0][0] for item in awaiting):
            raise RuntimeError("verify streams disagree on the next layer")
        if len(awaiting[0]) == 3 and awaiting[0][0] is decoder_layer:
            route = group_plan(decoder_layer, widths) if group_experts else None
            if route:
                hidden = cohort.block_output(
                    *route, [item[1] for item in awaiting], [item[2] for item in awaiting], paired=grouped == "paired"
                )
            else:
                hidden = [expert_block.layer_output(*item) for item in awaiting]
            awaiting = _advance(hidden)
    if grouped and awaiting:
        outputs = _width_groups(awaiting, _head_members)
        _advance(outputs)
    if len(results) != len(jobs):
        raise RuntimeError("incomplete cohort verify")
    return results
