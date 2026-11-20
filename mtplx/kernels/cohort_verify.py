"""Build the shared expert and projection operations in a request-local verify walk."""

import mlx.core as mx

from ..gdn_capture import verify_layer_steps
from . import expert_block, launch_cuts
from .expert_block import cohort, products


def group_plan(layer, width):
    if not launch_cuts.requested(expert_block.CUT):
        return None
    binding = getattr(layer, expert_block._ATTR, None)
    if binding is None:
        return None
    widths = tuple(dict.fromkeys(width)) if isinstance(width, tuple) else (width,)
    plans = [binding.plans.get((w, expert_block.COMPILED)) for w in widths]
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
    layout = bound.plans.get((width, expert_block.COMPILED)) if bound is not None else None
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
        and launch_cuts.requested(recurrent_rows.CUT)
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
    if fused is None:
        return [gdn_forward_with_capture(
            gdn, value, mask=mask, cache=cache, capture_backend=backend, cohort=True,
            projections=None if projected is None else tuple(x[i:i+1] for x in projected),
        ) for i, (_, value, mask, cache) in enumerate(members)]
    out, conv_out, conv_states, gates, final, tape, last_conv = fused
    results = []
    for stream, entry in enumerate(caches):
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
        results.append((gdn.out_proj(out[row].reshape(1, width, -1)), capture))
    return results


def _attention_members(members):
    from ..kernels import attention_verify

    attn = members[0][0]
    projected = None
    if type(attn).__call__ is getattr(type(attn), "_mtplx_attention_with_projections", None):
        inputs = [value for _, value, _, _ in members]
        projected = attention_verify.project(
            attn, mx.concatenate(inputs, axis=1), rows_per_stream=inputs[0].shape[1]
        )
    if projected is None:
        return [attn(value, mask=mask, cache=row) for _, value, mask, row in members]
    rows = zip(*(mx.split(value, len(members), axis=1) for value in projected), strict=True)
    return [
        attn(value, mask=mask, cache=row, projections=operands)
        for (_, value, mask, row), operands in zip(members, rows, strict=True)
    ]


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
    binding = getattr(text, "_mtplx_verify_head_offsets", None)
    if (binding is not None and launch_cuts.requested(verify_head.CUT)
            and binding[0] is text.lm_head and width in binding[2]):
        head, shape, plans, _ = binding
        logits = verify_head.launch(head, shape, plans[width], mx.concatenate(normalized, axis=1), [],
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
    awaiting = [next(job) for job in jobs]
    results = []
    for decoder_layer in text.model.layers:
        if len(awaiting[0]) == 4:
            fn = (lambda group: _recurrent_members(group, backend)) if decoder_layer.is_linear else _attention_members
            values = _width_groups(awaiting, fn)
            awaiting = [job.send(value) for job, value in zip(jobs, values, strict=True)]
        if grouped:
            residuals = _width_groups(awaiting, _residual_members)
            awaiting = [job.send(value) for job, value in zip(jobs, residuals, strict=True)]
        layer = awaiting[0][0]
        if any(item[0] is not layer for item in awaiting):
            raise RuntimeError("verify streams disagree on the next layer")
        route = group_plan(layer, widths) if group_experts else None
        if route:
            hidden = cohort.block_output(
                *route, [item[1] for item in awaiting], [item[2] for item in awaiting], paired=grouped == "paired"
            )
        else:
            hidden = [expert_block.layer_output(*item) for item in awaiting]
        awaiting = []
        for job, value in zip(jobs, hidden, strict=True):
            try:
                awaiting.append(job.send(value))
            except StopIteration as end:
                results.append(end.value)
    if grouped:
        outputs = _width_groups(awaiting, _head_members)
        for job, output in zip(jobs, outputs, strict=True):
            try:
                job.send(output)
            except StopIteration as end:
                results.append(end.value)
    if len(results) != len(jobs):
        raise RuntimeError("incomplete cohort verify")
    return results
