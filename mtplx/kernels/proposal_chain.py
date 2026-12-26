"""Replay the dependent sampled draft rows together, with the original host draws and checks."""

from dataclasses import replace
from functools import lru_cache

import mlx.core as mx

from mtplx import draft_program, draft_replay, qwen4_draft_device_chain as sampling
from mtplx.graphbank import dense_attention_class
from . import draft_step, launch_cuts
from .first_use import Incomplete, gpu_minima

CUT = "exact_proposal_chain"


def _body(step, plan, project, extents, order, variant):
    def forward(hidden, token, keys, values, offset, rotary, draws, ids):
        reader = replace(plan, ids_mx=ids)
        outputs = []
        for j, extent in enumerate(extents):
            row, hidden, keys, values, _ = draft_step.program(
                step.text, hidden, token, keys, values, offset + j, rotary + j,
                extent=extent, order=order, variant=variant, table=step.table, project=project,
            )
            support = sampling.row_support(reader, row)
            token = sampling.device_predict(reader, *support, draws[j]).reshape(1, 1).astype(mx.int32)
            outputs.extend((*support, token, hidden))
        return [*outputs, keys, values]

    return forward


def _qualify(step, rt, entry, head, plan, positions, inputs, extents, order, variant, candidate, checks, classes):
    from mlx_lm.models.cache import KVCache
    from mtplx.engine.site import compare_outputs, private_copy
    from mtplx.engine.sites_qwen4 import persistent_operands

    start = entry.offset

    def reference(hidden, token, keys, values, offset, rotary, draws, ids):
        cache = KVCache()
        cache.keys, cache.values, cache.offset = keys.view(keys.dtype), values.view(values.dtype), start
        reader = replace(plan, ids_mx=ids)
        outputs = []
        for j, position in enumerate(positions):
            logits, hidden = step.text.mtp_forward(
                hidden, token, mtp_cache=[cache], concat_order=order, return_hidden=True,
                mtp_hidden_variant=variant, position_offset=position,
            )
            support = sampling.device_support(reader, logits)
            token = sampling.device_predict(reader, *support, draws[j]).reshape(1, 1).astype(mx.int32)
            outputs.extend((*support, token, hidden))
        return [*outputs, cache.keys, cache.values]

    @lru_cache(maxsize=1)
    def operands():
        safe = list(inputs)
        safe[2:4] = [private_copy(a) for a in inputs[2:4]]
        mx.eval(safe)
        return safe
    def live_binding():
        safe = operands()
        for token, draws in ((safe[1], safe[6]), (mx.zeros_like(safe[1]), 1.0 - safe[6])):
            args = [safe[0], token, *safe[2:6], draws, safe[7]]
            stock, other = reference(*args), candidate(*args)
            diff = compare_outputs(other, stock)
            if diff is not None:
                return None, f"proposal row, pick, hidden or history differs: {diff}"
        return True, None

    previous = getattr(head, "_prescatter_last", None)
    try:
        match, why = draft_step.check_once(checks, "binding", live_binding)
        if not match:
            return None, why
        def attention_classes():
            for extent in dict(zip(classes, extents)).values():
                result, reason = step._attention_class(inputs[:6], entry.step, extent)
                if result is None:
                    return None, reason
            return True, None

        shape = [str(inputs[0].dtype), list(step.geometry[1:]), classes, order, variant, step.component_settings(),
                 plan.rows, plan.top_k, plan.temperature, plan.top_p, plan.ascending,
                 [position is None for position in positions]]
        # exact_proposal_chain replaces multi-step eager Python drafting with
        # one native ReplaySite command buffer; racing two single-CB recordings
        # in gpu_minima falsely rejects native replay as a "tie" on dense/MoE
        # trunks when optional draft sub-cuts are off.
        return step.proofs.decide(CUT, shape, attention_classes)
    finally:
        if plan.head is not None:
            object.__setattr__(head, "_prescatter_last", previous)


def run(rt, plan, hidden, token, cache, uniforms, positions, variant):
    """Return the three support arrays, predicted token and hidden at every issued depth."""
    if not uniforms or not launch_cuts.serves(CUT):
        return None

    def decline(why):
        launch_cuts.declined(CUT, why)
        return None

    step = getattr(rt, "_mtplx_exact_draft", None)
    if step is None:
        draft_step.bind_after_head_install(rt)
        step = getattr(rt, "_mtplx_exact_draft", None)
    if step is None or draft_replay.recording():
        return decline("draft layer unavailable or a per-step diagnostic capture is active")
    bound = step.binding(rt, hidden, token, cache, positions[0], CUT)
    if bound is None:
        return None
    entry, head, project, compact, capture, origin = bound
    if compact != (plan.head is not None) or (compact and (not capture or plan.head is not head)):
        return decline("the selected reader uses a separate head")
    desc = draft_step._project_descriptor(project)
    out_rows = desc[1] if desc is not None else int(project.weight.shape[0])
    if plan.rows != out_rows or plan.ids_mx.shape != (plan.rows,):
        return decline("the compact projection and reader have different domains")
    if compact and head._prescatter_last is not None:
        return decline("a previous draft still owns its compact row")
    depth, start, cap = len(uniforms), entry.offset, entry.keys.shape[2]
    if start + depth > cap:
        return decline("the proposal chain crosses a history allocation")
    if any(p != (None if positions[0] is None else positions[0] + j) for j, p in enumerate(positions)):
        return decline("the rotary positions change stride within this round")
    from mtplx.dense_mrope import DenseMRopeAdapter, dense_mrope_state
    state = dense_mrope_state()
    if state is not None and state.mtp_aligned and isinstance(step.text.mtp.layers[0].self_attn.rope, DenseMRopeAdapter):
        for j in range(1, depth):
            base = start + j if positions[j] is None else positions[j]
            if state.plan(base, 1) != ("shift", origin + j):
                return decline("image rotary axes change within this round")

    order = rt.contract.concat_order
    if variant in (None, "auto", "contract"):
        variant = rt.contract.hidden_variant
    extents = (draft_step._draft_extent(start + depth, cap),) * depth
    contract = (order, variant, positions[0] is None, depth, plan.rows, plan.vocab_rows,
                plan.top_k, plan.temperature, plan.top_p, plan.ascending, str(plan.ids_mx.dtype))
    binding, checks = step.qualification(CUT, head, project, contract)
    key = (binding, cap, extents)
    inputs = [hidden, token, entry.keys, entry.values, mx.array(start, mx.int32), mx.array(origin, mx.int32),
              mx.array(uniforms, mx.float32), plan.ids_mx]
    if key not in step.chains:
        body = _body(step, plan, draft_step._projection(project), extents, order, variant)
        classes = tuple(dense_attention_class(extent) for extent in extents)
        if classes not in checks and dense_attention_class(start + 1) != classes[0]:
            return decline(draft_step.CROSSING)
        def qualify_classes():
            if not draft_step._room_for(6 * (entry.keys.nbytes + entry.values.nbytes) + 4 * depth * plan.rows):
                return None, Incomplete("memory admission for proving the proposal chain")
            return _qualify(step, rt, entry, head, plan, positions, inputs, extents, order, variant, body, checks, classes)
        allowed, reason = draft_step.check_once(checks, classes, qualify_classes)
        step.chains[key] = body if allowed else None, reason
        if len(step.chains) > 16:
            step.chains.popitem(last=False)
    step.chains.move_to_end(key)
    body, why = step.chains[key]
    if body is None:
        return decline(why)

    site = draft_program.draft_site(rt)
    geometry = (CUT, key)
    windows = [(2, 2, 4, depth), (3, 2, 4, depth)]
    ticket = None
    if site.plan(geometry, family=(CUT, id(head), depth)):
        ticket = site.begin(geometry, inputs, planned=True, extra_refs=1, windows=windows,
                            admit=draft_step._room_for, kin=(CUT, binding))
    outputs = ticket.outputs if ticket is not None and ticket.native else body(*inputs)
    if ticket is not None:
        ticket.finish(outputs)
    entry.keys, entry.values = outputs[-2:]
    entry.offset += depth
    rt._count("draft_mtp_calls", depth)
    launch_cuts.engaged(CUT)
    return [outputs[i:i + 5] for i in range(0, depth * 5, 5)]


launch_cuts.register(CUT, "A", "issue dependent sampled MTP proposals together and confirm each original draw",
                     lambda: None if mx.metal.is_available() else "no Metal device", bind_hybrid=draft_step.bind)
