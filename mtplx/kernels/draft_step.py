"""A single draft forward over the live prefix of its existing key/value history."""

from collections import OrderedDict
from functools import lru_cache
import os
import sys

import mlx.core as mx
import mlx.nn as nn

from . import attention_verify, draft_input_norms, history_rows, launch_cuts, residual_norm, token_embedding
from .expert_block import layer_output, tables
from .first_use import Incomplete, gpu_minima
from .hc_prefill import device_threadgroup_cap

CUT = "exact_draft_step"
#: The first proof of a class compares bits with the library's step, which reads the exact history.
CROSSING = "the first proof of an attention class waits for a round inside it"
_KV_CACHE_TYPE = None


def _kv_cache_type():
    global _KV_CACHE_TYPE
    if _KV_CACHE_TYPE is None:
        from mlx_lm.models.cache import KVCache

        _KV_CACHE_TYPE = KVCache
    return _KV_CACHE_TYPE


def _room_for(nbytes):
    from mtplx.system_memory import admission_shortfall_bytes, read_system_memory
    return admission_shortfall_bytes(read_system_memory(), growth_bytes=nbytes, floor="shed") == 0


def _draft_extent(last: int, cap: int) -> int:
    """Rows a draft attends over whose last word is written as row ``last``: one number for all its words.

    A program is recorded for one number. It is the check's (``graphbank._dense_lane_rows``), so a chat that was
    cut and kept its longer history reads as many rows as any chat of its length. Inside an attention class it
    gives the library's bits. In the round that crosses into the next class the words before the crossing are
    rounded as the later ones are. That moves a proposal's last bits, never what an answer may say: the check
    accepts or redraws each word by the target's own distribution.
    """
    from mtplx.graphbank import _DENSE_CLASS_FROM, _DENSE_CLASS_UP_TO, _dense_lane_rows

    alone = last in _DENSE_CLASS_FROM and last in _DENSE_CLASS_UP_TO and last < cap  # 1,024 and 65,536
    return _dense_lane_rows(last + alone, 1, cap)


def reserve_draft_history(cache, live: int) -> bool:
    """Give a sole-owned single-layer KVCache whole steps of memory: the check's own (``graphbank.stepped_size``),
    so that one rehearsed chat proves both.

    Avoids 256-row KVCache boundary declines mid-round (``start + depth > cap``). Never
    shrinks a buffer and fails closed under low RAM.
    """
    from mtplx.graphbank import stepped_size

    if not cache or len(cache) != 1 or type(cache[0]) is not _kv_cache_type():
        return False
    entry = cache[0]
    if (
        entry.keys is None
        or entry.values is None
        or entry.keys.ndim != 4
        or entry.values.shape != entry.keys.shape
        or entry.keys.dtype != entry.values.dtype
        or not isinstance(entry.offset, int)
    ):
        return False
    batch, heads, current, width = entry.keys.shape
    if batch != 1:
        return False
    target = stepped_size(max(entry.offset, int(live), current - 1), True)[0]
    if target <= current:
        return False
    if sys.getrefcount(entry.keys) > 2 or sys.getrefcount(entry.values) > 2:
        return False
    dtype = entry.keys.dtype
    if not _room_for(3 * target * heads * width * dtype.size):
        return False
    zeros = mx.zeros((1, heads, target - current, width), dtype=dtype)
    entry.keys = mx.concatenate([entry.keys, zeros], axis=2)
    entry.values = mx.concatenate([entry.values, zeros], axis=2)
    del zeros
    mx.eval(entry.keys, entry.values)
    return True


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


def gate(attended, query_and_gate, table, *, on_gpu: bool):
    d, heads = attended.shape[-1], attended.shape[1]
    if not on_gpu:
        gate_part = query_and_gate.reshape(1, 1, heads, 2, d)[..., 1, :].reshape(1, 1, heads * d)
        factor = table[gate_part.view(mx.uint16).astype(mx.uint32)]
        return (
            attended.transpose(0, 2, 1, 3).reshape(1, 1, heads * d).astype(mx.float32)
            * factor.astype(mx.float32)
        ).astype(attended.dtype)
    (out,) = _gate()(
        inputs=[attended, query_and_gate, table], template=[("T", attended.dtype), ("D", d)],
        grid=(heads * d, 1, 1), threadgroup=(min(heads * d, 256), 1, 1),
        output_shapes=[(1, 1, heads * d)], output_dtypes=[attended.dtype],
    )
    return out


def program(text, hidden, token, keys, values, offset, rotary, *, extent, order, variant, table, project,
            prepared_inputs=None):
    """One MTP layer. ``offset`` owns the row write and mask. ``rotary`` owns its position."""
    mtp = text.mtp
    layer = mtp.layers[0]
    attn = layer.self_attn
    on_gpu = launch_cuts.on_gpu()
    if prepared_inputs is None:
        embedding = token_embedding.lookup(text.model.embed_tokens, token)
        join = draft_input_norms.joined if (on_gpu and launch_cuts.requested(draft_input_norms.CUT)) else draft_input_norms.stock
        joined = join(mtp, embedding, hidden, order)
    else:
        embedding, joined = prepared_inputs
    x = mtp.fc(joined)
    normalized = layer.input_layernorm(x)
    q_gate, key, value = attn.q_proj(normalized), attn.k_proj(normalized), attn.v_proj(normalized)
    rotated = (attention_verify._fused_rotation(attn, q_gate, key, rotary)
               if (on_gpu and launch_cuts.requested(attention_verify.ROTARY)) else None)
    query, key = rotated if rotated is not None else attention_verify.rotate(attn, q_gate, key, rotary)
    value = value.reshape(1, 1, attn.num_key_value_heads, -1).transpose(0, 2, 1, 3)
    write = history_rows.writer(attn, keys, values, key, value, offset) if on_gpu else None
    if write is None:
        keys = mx.slice_update(keys, key, offset, axes=(2,))
        values = mx.slice_update(values, value, offset, axes=(2,))
    else:
        keys, values = write(keys, key, offset), write(values, value, offset)
    attended = mx.fast.scaled_dot_product_attention(
        query, keys[..., :extent, :], values[..., :extent, :], scale=attn.scale, mask=mx.arange(extent) <= offset
    )
    projected = attn.o_proj(gate(attended, q_gate, table, on_gpu=on_gpu))
    dense = getattr(layer, "_mtplx_dense_mlp", None)
    if dense is not None:
        residual, normed = dense.post_norm(layer.post_attention_layernorm, x, projected, draft=True)
        pre = dense.output(layer.mlp, residual, normed, draft=True)
    else:
        if on_gpu and launch_cuts.requested(residual_norm.CUT) and min(1024, int(x.shape[-1]) // 4) <= int(device_threadgroup_cap()):
            residual, normed = residual_norm.add_rows(layer.post_attention_layernorm, x, projected, draft=True)
        else:
            residual, normed = residual_norm.stock(layer.post_attention_layernorm, x, projected)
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
            or any(norm.weight.ndim != 1 or norm.weight.size % 128 for norm in norms)
            or not 128 <= e.weight.size <= draft_input_norms.MAX_WIDTH
            or not 128 <= q.weight.size <= 4096
            or e.weight.shape != h.weight.shape or q.weight.shape != k.weight.shape or e.eps != h.eps or q.eps != k.eps):
        return None
    from mtplx.attention_split import _attention_has_gated_q_proj
    from mtplx.dense_mrope import DenseMRopeAdapter

    rope = attn.rope.inner if isinstance(attn.rope, DenseMRopeAdapter) else attn.rope
    if type(rope) is not nn.RoPE or not _attention_has_gated_q_proj(attn):
        return None
    return (dtype, e.weight.size, attn.num_key_value_heads, q.weight.size)


def cohort_forward(runtime):
    """The ordinary one-row draft algebra inside a multi-request recording."""
    text = getattr(runtime.model, "language_model", runtime.model)
    geometry = _geometry(text)
    if geometry is None:
        return None
    dtype = geometry[0]
    head = getattr(text, "_mtplx_draft_lm_head", None)
    if head is None:
        head = text.model.embed_tokens.as_linear if text.args.tie_word_embeddings else text.lm_head
    table = tables.gate(dtype, tables.EAGER)

    def forward(hidden, token, cache, extent, prepared):
        keys, values, offset = cache.cache
        logits, following, keys, values, _ = program(
            text, hidden, token, keys, values, offset, cache.rope_offset.reshape(()),
            extent=extent, order=runtime.contract.concat_order, variant=runtime.contract.hidden_variant,
            table=table, project=head, prepared_inputs=prepared,
        )
        cache.cache[:] = [keys, values, offset + 1]
        return logits, following

    # The cohort's compiled B1 trace is not the original proposal oracle.
    # Compare the raw logits and recursive hidden (even for one-hot draws)
    # against ordinary MTP on separately constructed short histories.
    from .expert_block import cohort
    from ..a3b_mtp_batch import A3BMTPBatchInstallError
    from .first_use import Mismatch

    def prove():
        from mlx_lm.models.cache import KVCache
        from ..attention_context import attention_phase
        from ..engine.site import compare_outputs
        from ..graphbank import TensorOffsetKVCache, _dense_lane_rows

        _, width, kv_heads, head_dim = geometry
        if not _room_for(dtype.size * (8 * KVCache.step * kv_heads * head_dim + 8 * text.args.vocab_size)):
            return None, Incomplete("memory admission for the private proposal history")
        for seed in (31, 61):
            length = 1 + seed // 2
            shape = (1, kv_heads, length, head_dim)
            k, v, h = mx.random.split(mx.random.key(seed), 3)
            prefix = [mx.random.normal(shape, key=key).astype(dtype) for key in (k, v)]
            stock = KVCache()
            stock.update_and_fetch(*prefix)
            bank = KVCache()
            bank.update_and_fetch(*prefix)
            row = TensorOffsetKVCache.from_kv_cache(bank, reserve_tokens=3)
            extent = min(row.keys.shape[2], _dense_lane_rows(length + 3, 1, row.step))

            def candidate(hidden, token, keys, values, offset):
                shadow = TensorOffsetKVCache(keys, values, offset)
                logits, following = forward(hidden, token, shadow, extent, None)
                return logits, following, *shadow.cache

            checked = mx.compile(candidate)
            hidden = mx.random.normal((1, 1, width), key=h).astype(dtype)
            with attention_phase("ar_decode"):
                for depth in range(1, 4):
                    token = mx.array([[(seed + depth) % text.args.vocab_size]], mx.int32)
                    expected = runtime.draft_mtp(hidden, token, mtp_cache=[stock], return_hidden=True,
                                                 mtp_hidden_variant=runtime.contract.hidden_variant, mtp_depth=depth)
                    logits, following, keys, values, offset = checked(hidden, token, *row.cache)
                    row.cache[:] = [keys, values, offset]
                    written = slice(stock.offset - 1, stock.offset)
                    want = [*expected, stock.keys[:, :, written], stock.values[:, :, written]]
                    got = [logits, following, keys[:, :, written], values[:, :, written]]
                    if diff := compare_outputs(got, want):
                        field = ("logits", "hidden", "keys", "values")[diff["output"]]
                        return None, Mismatch(f"ordinary draft {field} differ at depth {depth}: {diff}")
                    hidden = following
        return True, None

    proofs = getattr(runtime, "kernel_proofs", None)
    identity = ["ordinary_draft_rows", str(dtype), *geometry[1:], runtime.contract.concat_order,
                runtime.contract.hidden_variant, type(head).__name__,
                sorted(name for name in launch_cuts.CUTS if launch_cuts.requested(name))]
    ok, reason = prove() if proofs is None else proofs.decide(cohort.CUT, identity, prove)
    if not ok:
        raise A3BMTPBatchInstallError(f"concurrent draft did not match ordinary generation: {reason}")
    return forward


def _project_descriptor(project):
    """Return ``(quantized_module, out_rows, leaves)`` for supported draft heads."""
    if type(project) in (nn.QuantizedLinear, nn.QuantizedEmbedding):
        return (
            project,
            int(project.weight.shape[0]),
            (project.weight, project.scales, getattr(project, "biases", None)),
        )
    from .ranked_draft_read import _RankedDraftHead

    if (
        type(project) is _RankedDraftHead
        and type(project.projection) in (nn.QuantizedLinear, nn.QuantizedEmbedding)
    ):
        src = project.projection
        return (
            src,
            int(project.ids.size),
            (src.weight, src.scales, getattr(src, "biases", None), project.ids),
        )
    return None


def _projection(project):
    """The call that reads a draft row from ``project``: a tied pack's embedding is read as a head."""
    return project.as_linear if type(project) is nn.QuantizedEmbedding else project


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
        desc = _project_descriptor(project)
        proj_leaves = desc[2] if desc is not None else (project.weight, project.scales, project.biases)
        leaves = (head, *proj_leaves, getattr(head, "_ids", None))
        key = (cut, tuple(id(leaf) for leaf in leaves), contract, self.component_settings())
        if key not in self.head_checks:
            self.head_checks[key] = (leaves, {})
            if len(self.head_checks) > 32:
                self.head_checks.popitem(last=False)
        self.head_checks.move_to_end(key)
        return key, self.head_checks[key][1]

    def component_settings(self):
        layer = self.text.mtp.layers[0]
        bound = getattr(layer.self_attn, "_mtplx_history_writer", None)
        return (launch_cuts.requested(draft_input_norms.CUT),
                launch_cuts.requested(residual_norm.CUT),
                launch_cuts.requested(attention_verify.ROTARY),
                launch_cuts.requested(token_embedding.CUT),
                bool(bound and 1 in bound[3] and launch_cuts.requested(history_rows.CUT)),
                getattr(layer, "_mtplx_dense_mlp", None) is not None)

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
        desc = _project_descriptor(project)
        src = desc[0] if desc is not None else project
        out_rows = desc[1] if desc is not None else int(src.weight.shape[0])
        shape = [str(inputs[0].dtype), list(self.geometry[1:]), self.text.mtp.layers[0].self_attn.num_attention_heads,
                 category, order, variant, capture, self.component_settings(),
                 position_offset is not None, type(project).__name__,
                 [out_rows, *src.weight.shape[1:]],
                 src.bits, src.group_size, str(src.mode)]
        # exact_draft_step replaces eager Python dispatch with a single-CB
        # ReplaySite execution. Racing two single-CB recordings in gpu_minima
        # with a 5% GPU-only win margin falsely rejects exact native replay as
        # a "tie" whenever optional draft sub-cuts are off.
        return self.proofs.decide(CUT, shape, lambda: self._attention_class(inputs, entry.step, extent))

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

    def binding(self, rt, hidden, token, cache, position_offset, cut, *, dense_full=False):
        from mtplx import draft_program
        from mtplx.compact_vocab_guard import draft_head, full_head
        from mtplx.dense_mrope import DenseMRopeAdapter, dense_mrope_state

        def decline(why):
            launch_cuts.declined(cut, why)
            return None

        # The qualified dense loop already owns this step. Honour an explicit
        # cut selection even when the loop asks for its full projection.
        if not launch_cuts.requested(CUT) and (not dense_full or launch_cuts.ENV in os.environ):
            return None
        if not cache or len(cache) != 1 or type(cache[0]) is not _kv_cache_type() or rt.mtp_adapter_path is not None:
            return decline("draft cache or depth adapter needs its original forward")
        if draft_program.capacity_views(cache)[0] is not cache[0] or launch_cuts.call_context() == launch_cuts.COMPILED:
            return decline("another draft program owns this call")
        if not launch_cuts.requested("expert_block"):
            return decline("a component cut is switched off")
        entry = cache[0]
        dtype, width, heads, d = self.geometry
        if (hidden.shape != (1, 1, width) or hidden.dtype != dtype or token.shape != (1, 1)
                or token.dtype != mx.int32 or entry.keys is None or entry.values is None or entry.keys.ndim != 4
                or not isinstance(entry.offset, int) or not 0 <= entry.offset <= entry.keys.shape[2]
                or entry.keys.shape != (1, heads, entry.keys.shape[2], d) or entry.values.shape != entry.keys.shape
                or entry.keys.dtype != dtype or entry.values.dtype != dtype):
            return decline("draft inputs or element type")
        if not dense_full and entry.offset == entry.keys.shape[2]:
            return decline("draft history growth")
        if position_offset is not None and not isinstance(position_offset, int):
            return decline("draft position needs the caller's tensor origin")
        # KVCache normally updates the array object its caller holds. Rebind a
        # leaf only where the cache owns the sole Python reference. The native
        # executor separately checks MLX storage ownership before any write.
        if sys.getrefcount(entry.keys) > 2 or sys.getrefcount(entry.values) > 2:
            return decline("draft history arrays are borrowed")
        origin = entry.offset if position_offset is None else position_offset
        rope = self.text.mtp.layers[0].self_attn.rope
        state = dense_mrope_state()
        if state is not None and state.mtp_aligned and isinstance(rope, DenseMRopeAdapter):
            kind, origin = state.plan(origin, 1)
            if kind != "shift":
                return decline("image row uses separate rotary axes")
        if dense_full:
            from mtplx import draft_replay, round_program

            if draft_replay.recording():
                return decline("draft diagnostics need the original forward")
            head = getattr(self.text, "_mtplx_draft_lm_head", None)
            saved = getattr(self.text, "_mtplx_frspec_saved_head", None)
            rows = getattr(saved, "_mtplx_proposal_rows", None)
            tied = rows() if callable(rows) else None
            if (not getattr(rt, "dense_round_default", False) or not full_head()
                    or head is None or head is not getattr(self.text, "_mtplx_frspec_draft_head", None)
                    or type(tied) is not nn.QuantizedEmbedding or tied is not self.text.model.embed_tokens):
                return decline("full draft projection is not the guarded tied embedding")
            # A seeded full head can precede the first compact round. Match
            # its bank after checking ownership, keeping the serial read width.
            if not round_program._reserve_draft_history(entry, entry.offset + 1, dense=True):
                return decline("draft reserve memory")
            # Qualify and key the actual table, including its weight leaves.
            return entry, tied, tied, False, False, origin
        head = draft_head(self.text)
        tied = getattr(head, "_mtplx_proposal_rows", None)
        if callable(tied):  # the full head of a tied pack: its own embedding
            head = tied()
        compact = callable(getattr(head, "expand_logits", None))
        project = head.head if compact else head
        if _project_descriptor(project) is None:
            return decline("draft projection uses a separate head implementation")
        capture = bool(compact and head._prescatter_capture)
        return entry, head, project, compact, capture, origin

    def run(self, rt, hidden, token, cache, order, variant, position_offset, *, dense_full=False):
        from mtplx import draft_program

        def decline(why):
            launch_cuts.declined(CUT, why)
            return None

        bound = self.binding(rt, hidden, token, cache, position_offset, CUT, dense_full=dense_full)
        if bound is None:
            return None
        entry, head, project, compact, capture, origin = bound
        cap = entry.keys.shape[2]
        extent = _draft_extent(entry.offset + 1, cap)
        spec = (variant, order, extent)
        binding, checks = self.qualification(CUT, head, project, (order, variant, capture, position_offset is not None))
        key = (binding, cap, extent)
        inputs = [hidden, token, entry.keys, entry.values, mx.array(entry.offset, mx.int32), mx.array(origin, mx.int32)]
        if key not in self.plans:
            from mtplx.graphbank import dense_attention_class

            def fn(*arrays):
                return program(self.text, *arrays, extent=extent, order=order, variant=variant,
                               table=self.table, project=_projection(project))

            category = dense_attention_class(extent)
            if category not in checks and dense_attention_class(entry.offset + 1) != category:
                return decline(CROSSING)
            def qualify_class():
                desc = _project_descriptor(project)
                out_rows = desc[1] if desc is not None else int(project.weight.shape[0])
                if not _room_for(4 * (entry.keys.nbytes + entry.values.nbytes) + 4 * out_rows * hidden.dtype.size):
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
                                admit=_room_for, kin=(CUT, binding))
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


def bind_after_head_install(rt):
    """Bind exact_draft_step after the MTP / draft LM head attaches on hybrid runtimes."""
    if rt is None or not getattr(rt, "mtp_enabled", False):
        return False
    if getattr(rt, "_mtplx_exact_draft", None) is not None:
        return True
    if not launch_cuts.counts_hybrid(rt) or not launch_cuts.serves(CUT):
        return False
    from .first_use import ProofCache

    proofs = getattr(rt, "kernel_proofs", None)
    if proofs is None:
        proofs = ProofCache(None, None)
    install(rt, proofs)
    return getattr(rt, "_mtplx_exact_draft", None) is not None


def bind(hybrid):
    if not hybrid.runtime.mtp_enabled:
        return
    if getattr(hybrid.text, "mtp", None) is None:
        return
    install(hybrid.runtime, hybrid.proofs)


launch_cuts.register(CUT, "A", "replay a complete single-row draft projection, attention and expert layer",
                     lambda: None if mx.metal.is_available() else "no Metal device",
                     bind_hybrid=bind, replay_markers=("mtplx_draft_attention_gate_",))
