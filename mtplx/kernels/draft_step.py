"""A single draft forward over the live prefix of its existing key/value history."""

from collections import OrderedDict
from functools import lru_cache
import sys

import mlx.core as mx
import mlx.nn as nn

from . import attention_verify, draft_input_norms, history_rows, launch_cuts, residual_norm, token_embedding
from .expert_block import layer_output, tables
from .first_use import Incomplete, gpu_minima

CUT = "exact_draft_step"


def _room_for(nbytes):
    from mtplx.system_memory import admission_shortfall_bytes, read_system_memory
    return admission_shortfall_bytes(read_system_memory(), growth_bytes=nbytes, floor="shed") == 0


def check_once(checks, key, check):
    """Memoize the live check for this loaded head, including an unfinished attempt."""
    if key not in checks:
        try:
            checks[key] = check()
        except Exception as exc:
            checks[key] = (None, Incomplete(f"first use: {type(exc).__name__}: {exc}"))
    return checks[key]


@lru_cache(maxsize=1)
def _gate():
    return mx.fast.metal_kernel(
        name="mtplx_draft_attention_gate",
        input_names=["attended", "query_and_gate", "sigmoid"],
        output_names=["gated"],
        source="""
            uint i = thread_position_in_grid.x;
            uint head = i / D;
            T factor = sigmoid[as_type<ushort>(query_and_gate[(2 * head + 1) * D + i % D])];
            gated[i] = T(float(attended[i]) * float(factor));
        """,
    )


def gate(attended, query_and_gate, table):
    d, heads = attended.shape[-1], attended.shape[1]
    (out,) = _gate()(
        inputs=[attended, query_and_gate, table], template=[("T", attended.dtype), ("D", d)],
        grid=(heads * d, 1, 1), threadgroup=(min(heads * d, 256), 1, 1),
        output_shapes=[(1, 1, heads * d)], output_dtypes=[attended.dtype],
    )
    return out


def program(text, hidden, token, keys, values, offset, rotary, *, extent, order, variant, table, project):
    """One MTP layer. ``offset`` owns the row write and mask. ``rotary`` owns its position."""
    mtp = text.mtp
    layer = mtp.layers[0]
    attn = layer.self_attn
    embedding = token_embedding.lookup(text.model.embed_tokens, token)
    x = mtp.fc(draft_input_norms.joined(mtp, embedding, hidden, order))
    normalized = layer.input_layernorm(x)
    q_gate, key, value = attn.q_proj(normalized), attn.k_proj(normalized), attn.v_proj(normalized)
    rotated = (attention_verify._fused_rotation(attn, q_gate, key, rotary)
               if launch_cuts.requested(attention_verify.ROTARY) else None)
    query, key = rotated if rotated is not None else attention_verify.rotate(attn, q_gate, key, rotary)
    value = value.reshape(1, 1, attn.num_key_value_heads, -1).transpose(0, 2, 1, 3)
    write = history_rows.writer(attn, keys, values, key, value, offset)
    if write is None:
        keys = mx.slice_update(keys, key, offset, axes=(2,))
        values = mx.slice_update(values, value, offset, axes=(2,))
    else:
        keys, values = write(keys, key, offset), write(values, value, offset)
    attended = mx.fast.scaled_dot_product_attention(
        query, keys[..., :extent, :], values[..., :extent, :], scale=attn.scale, mask=mx.arange(extent) <= offset
    )
    residual, normed = residual_norm.add_rows(layer.post_attention_layernorm, x,
                                               attn.o_proj(gate(attended, q_gate, table)), draft=True)
    pre = layer_output(layer, residual, normed, draft=True)
    post = mtp.norm(pre)
    following = text._mixed_hidden(variant, previous=hidden, fc_hidden=x, pre_norm=pre,
                                   post_norm=post, input_embeds=embedding)
    return project(post), following, keys, values, post


def _geometry(text):
    mtp = getattr(text, "mtp", None)
    layers = getattr(mtp, "layers", ())
    if len(layers) != 1 or getattr(layers[0], "is_linear", True):
        return None
    attn = getattr(layers[0], "self_attn", None)
    norms = (getattr(mtp, "pre_fc_norm_embedding", None), getattr(mtp, "pre_fc_norm_hidden", None),
             getattr(attn, "q_norm", None), getattr(attn, "k_norm", None))
    if any(type(norm) is not nn.RMSNorm for norm in norms):
        return None
    e, h, q, k = norms
    dtype = e.weight.dtype
    if (dtype not in (mx.bfloat16, mx.float16) or any(norm.weight.dtype != dtype for norm in norms)
            or any(norm.weight.ndim != 1 or norm.weight.size % 128 or not 128 <= norm.weight.size <= 4096 for norm in norms)
            or e.weight.shape != h.weight.shape or q.weight.shape != k.weight.shape or e.eps != h.eps or q.eps != k.eps):
        return None
    from mtplx.attention_split import _attention_has_gated_q_proj
    from mtplx.dense_mrope import DenseMRopeAdapter

    rope = attn.rope.inner if isinstance(attn.rope, DenseMRopeAdapter) else attn.rope
    if type(rope) is not nn.RoPE or not _attention_has_gated_q_proj(attn):
        return None
    return (dtype, e.weight.size, attn.num_key_value_heads, q.weight.size)


class Step:
    """The loaded draft layer's exact programs and their first-use results."""

    def __init__(self, text, geometry, proofs):
        self.text, self.geometry, self.proofs = text, geometry, proofs
        self.plans = OrderedDict()
        self.chains = OrderedDict()
        # Hold each bound head and its exact weight objects while its proof is
        # cached. Native replay programs still key their buffers by capacity.
        self.head_checks = OrderedDict()
        self.table = tables.gate(geometry[0], tables.EAGER)

    def qualification(self, cut, head, project, contract):
        leaves = (head, project.weight, project.scales, project.biases, getattr(head, "_ids", None))
        key = (cut, tuple(id(leaf) for leaf in leaves), contract, self.component_settings())
        if key not in self.head_checks:
            self.head_checks[key] = (leaves, {})
            if len(self.head_checks) > 32:
                self.head_checks.popitem(last=False)
        self.head_checks.move_to_end(key)
        return key, self.head_checks[key][1]

    def component_settings(self):
        bound = getattr(self.text.mtp.layers[0].self_attn, "_mtplx_history_writer", None)
        return (launch_cuts.requested(attention_verify.ROTARY),
                launch_cuts.requested(token_embedding.CUT),
                bool(bound and 1 in bound[3] and launch_cuts.requested(history_rows.CUT)))

    def _qualify(self, rt, inputs, entry, head, compact, capture, spec, position_offset, fn, checks, category):
        from mlx_lm.models.cache import KVCache
        from mtplx.draft_program import _pins
        from mtplx.engine.site import compare_outputs, private_copy

        length = entry.offset
        variant, order, extent = spec
        @lru_cache(maxsize=1)
        def operands():
            safe = list(inputs)
            safe[2:4] = [private_copy(a) for a in inputs[2:4]]
            mx.eval(safe)
            return safe

        def history(k, v):
            twin = KVCache()
            twin.keys, twin.values, twin.offset = k.view(k.dtype), v.view(v.dtype), length
            return twin

        def stock(h, t, k, v, offset, rotary):
            twin = history(k, v)
            previous = head._prescatter_last if capture else None
            try:
                logits, following = self.text.mtp_forward(
                    h, t, mtp_cache=[twin], concat_order=order, return_hidden=True,
                    mtp_hidden_variant=variant, position_offset=position_offset,
                )
                if capture:
                    saved = head._prescatter_last
                    if saved is None or saved[0] is not logits:
                        raise RuntimeError("eager draft output has no matching compact row")
                    return saved[1], following, twin.keys, twin.values, saved[2]
            finally:
                if capture:
                    object.__setattr__(head, "_prescatter_last", previous)
            return logits, following, twin.keys, twin.values

        def candidate(h, t, k, v, offset, rotary):
            logits, following, next_keys, next_values, post = fn(h, t, k, v, offset, rotary)
            if compact and not capture:
                logits = head.expand_logits(logits, post, remember=False)
            if capture:
                return logits, following, next_keys, next_values, post
            return logits, following, next_keys, next_values

        def prove():
            safe = operands()
            for h, t in ((safe[0], safe[1]), (safe[0] * .75, mx.zeros_like(safe[1]))):
                args = [h, t, *safe[2:]]
                before, after = stock(*args), candidate(*args)
                mx.eval(before, after)
                diff = compare_outputs(list(after), list(before))
                if diff is not None:
                    return None, f"eager draft output or history differs: {diff}"
                del before, after
            return True, None

        # A request can select a new compact vocabulary or head at the same shape.
        # Check this live binding even when a source-keyed race was cached on disk.
        match, why = check_once(checks, "binding", prove)
        if not match:
            return None, why
        project = head.head if compact else head
        shape = [str(inputs[0].dtype), list(self.geometry[1:]), self.text.mtp.layers[0].self_attn.num_attention_heads,
                 category, order, variant, capture, self.component_settings(),
                 position_offset is not None, list(project.weight.shape),
                 project.bits, project.group_size, str(project.mode)]
        return self.proofs.decide(CUT, shape, lambda: self._attention_class(inputs, entry.step, extent),
                                  race=lambda _: gpu_minima(stock, candidate, operands(), pinned=[*_pins(rt), self.table]))

    def _attention_class(self, inputs, step, extent):
        from mtplx.engine.runtime import Engine
        from mtplx.graphbank import dense_attention_class

        attn = self.text.mtp.layers[0].self_attn
        _, _, keys, values, _, _ = inputs
        first, last = dense_attention_class(extent)
        # Cover both edges of this reduction. The final class has no upper
        # dispatch threshold. Exercise at least one full growth step there.
        end = last if last is not None else max(extent, first + step - 1)
        if end > keys.shape[2]:
            bank_shape = (*keys.shape[:2], end, keys.shape[3])
            if not _room_for(4 * end * keys.shape[1] * keys.shape[3] * keys.dtype.size):
                raise MemoryError("memory admission for the attention-class endpoint")
            keys, values = [mx.random.normal(bank_shape, key=mx.random.key(seed)).astype(keys.dtype)
                            for seed in (343, 732)]
        shape = (1, attn.num_attention_heads, 1, keys.shape[-1])
        query = mx.random.normal(shape, key=mx.random.key(8571)).astype(keys.dtype)
        mx.eval(query, keys, values)
        engine = Engine(label="draft attention reduction")
        for n in dict.fromkeys((first, end)):
            def stock(q, k, v):
                return mx.fast.scaled_dot_product_attention(q, k[..., :n, :], v[..., :n, :], scale=attn.scale)
            def masked(q, k, v):
                return mx.fast.scaled_dot_product_attention(q, k[..., :end, :], v[..., :end, :],
                                                           scale=attn.scale, mask=mx.arange(end) < n)
            def record(fn):
                p, (row,) = engine.record_function(fn, [query, keys, values], name="draft reduction")
                schedule = tuple(s.kernel_name.replace("_boolmask_", "_nomask_") for s in p.ir.steps
                                 if s.kernel_name.startswith("sdpa_vector"))
                return schedule, row
            before, reference = record(stock)
            after, actual = record(masked)
            if not before or before != after or not launch_cuts.bits_equal(reference, actual):
                return None, "padding changes the stock vector attention reduction"
        return True, None

    def binding(self, rt, hidden, token, cache, position_offset, cut):
        from mlx_lm.models.cache import KVCache
        from mtplx import draft_program
        from mtplx.dense_mrope import DenseMRopeAdapter, dense_mrope_state

        def decline(why):
            launch_cuts.declined(cut, why)
            return None

        if not launch_cuts.requested(CUT):
            return None
        if not cache or len(cache) != 1 or type(cache[0]) is not KVCache or rt.mtp_adapter_path is not None:
            return decline("draft cache or depth adapter needs its original forward")
        if draft_program.capacity_views(cache)[0] is not cache[0] or launch_cuts.call_context() == launch_cuts.COMPILED:
            return decline("another draft program owns this call")
        if any(not launch_cuts.requested(name) for name in (draft_input_norms.CUT, attention_verify.CUT, residual_norm.CUT, "expert_block")):
            return decline("a component cut is switched off")
        entry = cache[0]
        dtype, width, heads, d = self.geometry
        if (hidden.shape != (1, 1, width) or hidden.dtype != dtype or token.shape != (1, 1)
                or token.dtype != mx.int32 or entry.keys is None or entry.values is None or entry.keys.ndim != 4
                or not isinstance(entry.offset, int) or not 0 <= entry.offset < entry.keys.shape[2]
                or entry.keys.shape != (1, heads, entry.keys.shape[2], d) or entry.values.shape != entry.keys.shape
                or entry.keys.dtype != dtype or entry.values.dtype != dtype):
            return decline("draft inputs, history growth or element type")
        if position_offset is not None and not isinstance(position_offset, int):
            return decline("draft position needs the caller's tensor origin")
        # KVCache normally updates the array object its caller holds. Rebind a
        # leaf only where the cache owns the sole Python reference. The native
        # executor separately checks MLX storage ownership before any write.
        if sys.getrefcount(entry.keys) != 2 or sys.getrefcount(entry.values) != 2:
            return decline("draft history arrays are borrowed")
        origin = entry.offset if position_offset is None else position_offset
        rope = self.text.mtp.layers[0].self_attn.rope
        state = dense_mrope_state()
        if state is not None and state.mtp_aligned and isinstance(rope, DenseMRopeAdapter):
            kind, origin = state.plan(origin, 1)
            if kind != "shift":
                return decline("image row uses separate rotary axes")
        head = getattr(self.text, "_mtplx_draft_lm_head", None)
        compact = callable(getattr(head, "expand_logits", None))
        project = head.head if compact else head
        if type(project) is not nn.QuantizedLinear:
            return decline("draft projection uses a separate head implementation")
        capture = bool(compact and head._prescatter_capture)
        return entry, head, project, compact, capture, origin

    def run(self, rt, hidden, token, cache, order, variant, position_offset):
        from mtplx import draft_program
        from mtplx.graphbank import _dense_lane_rows, dense_attention_class

        def decline(why):
            launch_cuts.declined(CUT, why)
            return None

        bound = self.binding(rt, hidden, token, cache, position_offset, CUT)
        if bound is None:
            return None
        entry, head, project, compact, capture, origin = bound
        cap = entry.keys.shape[2]
        extent = min(cap, _dense_lane_rows(entry.offset + 1, 1, entry.step))
        spec = (variant, order, extent)
        binding, checks = self.qualification(CUT, head, project, (order, variant, capture, position_offset is not None))
        key = (binding, cap, extent)
        inputs = [hidden, token, entry.keys, entry.values, mx.array(entry.offset, mx.int32), mx.array(origin, mx.int32)]
        if key not in self.plans:
            def fn(*arrays):
                return program(self.text, *arrays, extent=extent, order=order, variant=variant,
                               table=self.table, project=project)
            category = dense_attention_class(extent)
            def qualify_class():
                if not _room_for(4 * (entry.keys.nbytes + entry.values.nbytes) + 4 * project.weight.shape[0] * hidden.dtype.size):
                    return None, Incomplete("memory admission for the private draft histories")
                return self._qualify(rt, inputs, entry, head, compact, capture, spec, position_offset, fn, checks, category)
            allowed, reason = check_once(checks, category, qualify_class)
            self.plans[key] = (head, fn if allowed else None, reason)
            if len(self.plans) > 16:
                self.plans.popitem(last=False)
        self.plans.move_to_end(key)
        _, fn, reason = self.plans[key]
        if fn is None:
            return decline(reason)

        site = draft_program.draft_site(rt)
        geometry = (CUT, key)
        ticket = None
        if site.plan(geometry, family=(CUT, id(head), variant, order)):
            ticket = site.begin(geometry, inputs, planned=True, extra_refs=1, windows=draft_program._WINDOWS,
                                admit=_room_for)
        result = ticket.outputs if ticket is not None and ticket.native else fn(*inputs)
        if ticket is not None:
            ticket.finish(result)
        if ticket is None or not ticket.native:
            launch_cuts.engaged(CUT)
        logits, following, entry.keys, entry.values, post = result
        entry.offset += 1
        return (head.expand_logits(logits, post) if compact else logits), following


def install(rt, proofs):
    if not launch_cuts.serves(CUT):
        return
    text = getattr(rt.model, "language_model", rt.model)
    geometry = _geometry(text)
    if geometry is None:
        launch_cuts.declined(CUT, "MTP layer, norm or gated rotary geometry")
        return
    attention = text.mtp.layers[0].self_attn
    if not hasattr(attention, "_mtplx_history_writer"):
        history_rows.install([attention], proofs)
    rt._mtplx_exact_draft = Step(text, geometry, proofs)


def bind(hybrid):
    if hybrid.runtime.mtp_enabled:
        install(hybrid.runtime, hybrid.proofs)


launch_cuts.register(CUT, "A", "replay a complete single-row draft projection, attention and expert layer",
                     lambda: None if mx.metal.is_available() else "no Metal device",
                     bind_hybrid=bind, replay_markers=("mtplx_draft_attention_gate_",))
