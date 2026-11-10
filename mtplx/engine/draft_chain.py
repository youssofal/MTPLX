"""The draft steps of one round as one pure function of arrays.

Today each draft depth is an eager graph: Python builds about a hundred
operations, MLX encodes them, and the GPU's 0.8 ms of work per depth hides
under that host time.  The head's cache is the reason the step is not a fixed
function: it grows through an offset held on the host.

Here the head's layer runs on the fixed-capacity QSA route the verify lane
uses (``TensorOffsetQSACache``), with the offset as an int32 array, over the
head cache's own buffers.  The whole chain

    (stream, token, uniforms[depth], K, V, offset, raw keys, pooled keys)
        -> (support, predicted token and stream of every depth, K, V, offset,
            raw keys, pooled keys)

is then one function of arrays: compiled once per capacity, and replayed by
the native executor through a ``ReplaySite`` when the engine is on.  Measured
on the synthetic real-geometry model, the step's logits and stream are the
same bits as the stock step's (agent A's receipts ``draft-pure-parity-*``).

The head's cache stays the stock object.  After the chain its arrays are put
back and its offset is advanced exactly as the stock steps leave them (K, V
and raw keys by assignment, the pooled keys by the stock indexer's own update
from the raw rows), so the host confirmation of each depth, a cut, the round's
rollback and the history replay after the commit run unchanged.

Off unless ``MTPLX_NATIVE_ENGINE_DRAFT_CHAIN=1``.  ``run`` returns None when it
declines a round (counted by reason); the caller then takes the stock loop.
"""

from __future__ import annotations

import os
import time
import weakref
from typing import Any

import mlx.core as mx

SWITCH_ENV = "MTPLX_NATIVE_ENGINE_DRAFT_CHAIN"
# QA: "1" runs every served round a second time the stock way, from the same
# cache state, and compares every array the round produces and everything it
# leaves in the head's cache, bit for bit.  The stock results are the ones
# used, so the generation is the stock generation; differences are counted.
CHECK_ENV = "MTPLX_NATIVE_ENGINE_DRAFT_CHAIN_CHECK"
SITE_NAME = "qwen4.draft_chain"
_ATTRIBUTE = "_mtplx_native_draft_chain"


def enabled() -> bool:
    return os.environ.get(SWITCH_ENV, "").strip() == "1"


def for_runtime(rt: Any) -> "DraftChain | None":
    """The runtime's chain, or None when the switch is off."""

    if not enabled():
        return None
    chain = getattr(rt, _ATTRIBUTE, None)
    if chain is None:
        chain = DraftChain(rt)
        try:
            setattr(rt, _ATTRIBUTE, chain)
        except Exception:
            pass
    return chain


def plan_key(plan: Any, hidden_variant: Any) -> tuple:
    """What of a request's sampling plan is folded into the traced function.

    The temperature is not: it reaches the function as an array (``support``).
    """

    return (
        id(plan.head),
        int(plan.rows),
        int(plan.vocab_rows),
        int(plan.top_k),
        float(plan.top_p),
        str(hidden_variant),
    )


def support(plan: Any, draft_logits: Any, scale: mx.array) -> tuple[Any, Any, Any]:
    """``device_support`` of mtplx/qwen4_draft_device_chain.py with the
    temperature's reciprocal as an array.

    The stock expression multiplies by the Python float ``1.0 / temperature``.
    Inside ``mx.compile`` a Python float becomes a literal in the fused
    kernel's source, printed with fewer digits than a float32 needs, so at any
    temperature whose reciprocal is not a short decimal every scaled value
    came out different from the eager graph's (measured: all 65,536 of 65,536
    at 0.7 and at 6.0, none at 1.0, 0.5, 2.0; agent A's probe
    ``compile_vs_eager_scale.py``).  An array input is used as it is.  The
    expressions below are otherwise the stock ones, line for line.
    """

    from ..qwen4_draft_device_chain import _compact_row

    row = _compact_row(plan, draft_logits)
    scaled = row.astype(mx.float32) * scale
    k = int(plan.top_k)
    cand_local = mx.argpartition(-scaled, kth=k - 1, axis=-1)[:k]
    cand_vals = mx.take(scaled, cand_local)
    log_total = mx.logsumexp(scaled, axis=-1, keepdims=True)
    cand_probs = mx.exp(cand_vals - log_total)
    return cand_local, cand_vals, cand_probs


def reachable_arrays(root: Any, *, limit: int = 400_000) -> list:
    """Every array held by ``root`` and what it holds (weights and tables)."""

    seen: set[int] = set()
    found: list = []
    stack = [root]
    while stack and len(seen) < limit:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, mx.array):
            found.append(obj)
            continue
        if isinstance(obj, (str, bytes, int, float, bool, type(None))):
            continue
        if isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple, set, frozenset)):
            stack.extend(obj)
        inner = getattr(obj, "__dict__", None)
        if isinstance(inner, dict) and type(obj).__module__.split(".")[0] in ("mtplx", "mlx"):
            stack.extend(inner.values())
    return found


class DraftChain:
    """One runtime's draft chain.  See the module text."""

    def __init__(self, rt: Any) -> None:
        self._rt = weakref.ref(rt)
        # The plan and hidden variant of the round being served (set by run).
        self.plan: Any = None
        self.hidden_variant: Any = None
        self._functions: dict[tuple, Any] = {}
        self._site: Any = None
        self._indexer: Any = None
        self.counters: dict[str, Any] = {"rounds": 0, "served": 0, "native": 0, "declined": {}}
        self._check = os.environ.get(CHECK_ENV, "").strip() == "1"

    # ------------------------------------------------------------ plumbing

    def _decline(self, reason: str) -> None:
        declined = self.counters["declined"]
        declined[reason] = declined.get(reason, 0) + 1
        return None

    def _head_indexer(self, rt: Any) -> Any:
        """The object whose ``_extend_pooled`` maintains the head's pooled keys."""

        if self._indexer is None:
            model = getattr(rt.model, "language_model", rt.model)
            layer = model.mtp.layers[0]
            attention = layer.self_attn
            for candidate in (attention, getattr(attention, "indexer", None)):
                if candidate is not None and hasattr(candidate, "_extend_pooled"):
                    self._indexer = candidate
                    break
        return self._indexer

    def site(self, rt: Any) -> Any:
        if self._site is None:
            from . import sites_qwen4
            from .site import ReplaySite

            site = ReplaySite(SITE_NAME)
            ref = weakref.ref(rt)

            def weights() -> list:
                live = ref()
                return reachable_arrays(live.model) if live is not None else []

            site.pin_from(weights)
            registry = getattr(sites_qwen4, "_SITES", None)
            if registry is not None:
                registry.add(site)
            self._site = site
        return self._site

    def _function(
        self, key: tuple, rt: Any, entry: Any, depth: int, rows_gather: bool, image: bool
    ) -> Any:
        fn = self._functions.get(key)
        if fn is not None:
            return fn

        from ..attention_context import attention_phase, current_attention_phase
        from ..compile_state import compiled_step_body
        from ..graphbank import TensorOffsetKVCache, TensorOffsetQSACache
        from ..qwen4_draft_device_chain import device_predict

        plan = self.plan
        hidden_variant = self.hidden_variant
        ratio = int(entry.ratio)
        kv_step = int(getattr(entry.kv, "step", 256))
        rows_gather_kv_m4 = entry.rows_gather_kv_m4
        indexer_budget = int(getattr(entry, "indexer_budget", 0) or 0)
        phase = current_attention_phase()
        runtime_ref = self._rt

        def chain(widened, token_ids, uniforms, scale, *state):
            # Python body: runs when the function is traced, never on a replay.
            live = runtime_ref()
            if image:
                # The rotary delta of an image request is an input, as on the
                # verify lane: closed over, it would be folded into the trace
                # and replayed, stale, for the next image request.
                rope_delta, keys, values, offset, raw_keys, pooled_keys = state
            else:
                rope_delta = None
                keys, values, offset, raw_keys, pooled_keys = state
            kv = TensorOffsetKVCache(keys, values, offset, step=kv_step)
            kv._granted = True
            bank = TensorOffsetQSACache(
                kv,
                raw_keys,
                pooled_keys,
                compress_ratio=ratio,
                rows_gather=rows_gather,
                rows_gather_kv_m4=rows_gather_kv_m4,
                rows_gather_enabled=rows_gather,
                rows_gather_min_context=0,
                dense_capacity=int(keys.shape[2]),
                indexer_budget=indexer_budget,
                rope_delta=rope_delta,
            )
            outputs: list = []
            stream, token = widened, token_ids
            with attention_phase(phase), compiled_step_body():
                for level in range(depth):
                    logits, stream_next = live.draft_mtp(
                        stream,
                        token,
                        mtp_cache=[bank],
                        return_hidden=True,
                        mtp_hidden_variant=hidden_variant,
                        mtp_depth=level + 1,
                        position_offset=None,
                    )
                    candidates = support(plan, logits, scale)
                    predicted = device_predict(plan, *candidates, uniforms[level])
                    stream = stream_next[:, -1:, :]
                    token = predicted.reshape(1, 1).astype(mx.int32)
                    outputs.extend([*candidates, predicted, stream])
            return (*outputs, *bank.state_leaves)

        fn = mx.compile(chain)
        self._functions[key] = fn
        return fn

    # ----------------------------------------------------------------- run

    def run(
        self,
        hidden: mx.array,
        token: int,
        uniforms: list[float],
        mtp_cache: Any,
        depth: int,
        plan: Any,
        hidden_variant: Any,
    ) -> dict[str, Any] | None:
        """All ``depth`` draft steps of the round, or None (stock loop)."""

        if plan is None:
            return None
        self.plan = plan
        self.hidden_variant = hidden_variant
        if not self._check:
            return self._run(hidden, token, uniforms, mtp_cache, depth)
        from .diagnose import copy_bits

        entry = mtp_cache[0] if mtp_cache else None
        if type(entry).__name__ != "QSACache" or entry.kv.keys is None or entry.pooled is None:
            return self._run(hidden, token, uniforms, mtp_cache, depth)
        # The cache as the round finds it, in buffers of its own.
        names = ("keys", "values", "raw_keys", "pooled", "pooled_f32_t")
        holders = (entry.kv, entry.kv, entry, entry, entry)
        before = {
            name: copy_bits(getattr(holder, name))
            for name, holder in zip(names, holders)
            if isinstance(getattr(holder, name), mx.array)
        }
        mx.eval(*before.values())
        offset, pooled_len = int(entry.kv.offset), int(entry.pooled_len)
        served = self._run(hidden, token, uniforms, mtp_cache, depth)
        if served is None:
            return None
        mx.eval(*[a for row in served["supports"] for a in row], *served["predicted"], *served["hiddens"])
        mine = self._round_bits(served, entry)
        # Back to the start, then the same round the stock way.
        for name, holder in zip(names, holders):
            setattr(holder, name, copy_bits(before[name]) if name in before else None)
        entry.kv.offset, entry.pooled_len = offset, pooled_len
        stock = self._stock_round(hidden, token, uniforms, mtp_cache, depth)
        theirs = self._round_bits(stock, entry)
        self.counters["checked"] = self.counters.get("checked", 0) + 1
        different = [name for name in theirs if mine.get(name) != theirs[name]]
        if different:
            self.counters["check_mismatches"] = self.counters.get("check_mismatches", 0) + 1
            self.counters.setdefault("first_mismatch", {"round": self.counters["rounds"],
                                                        "offset": offset, "different": different[:12]})
        return stock

    def _stock_round(self, hidden, token, uniforms, mtp_cache, depth) -> dict[str, Any]:
        """The round as the stock loop builds it (mtplx/generation.py)."""

        from ..qwen4_draft_device_chain import device_predict, device_support

        rt = self._rt()
        out: dict[str, Any] = {"supports": [], "predicted": [], "hiddens": [], "cache_offsets": []}
        stream, tok = hidden, mx.array([[int(token)]])
        for level in range(depth):
            out["cache_offsets"].append(int(mtp_cache[0].offset))
            logits, stream_next = rt.draft_mtp(
                stream,
                tok,
                mtp_cache=mtp_cache,
                return_hidden=True,
                mtp_hidden_variant=self.hidden_variant,
                mtp_depth=level + 1,
                position_offset=None,
            )
            support = device_support(self.plan, logits)
            predicted = device_predict(
                self.plan, *support, mx.array(float(uniforms[level]), dtype=mx.float32)
            )
            tok = predicted.reshape(1, 1).astype(mx.int32)
            stream = stream_next[:, -1:, :]
            out["supports"].append(tuple(support))
            out["predicted"].append(predicted)
            out["hiddens"].append(stream)
        mx.eval(*[a for row in out["supports"] for a in row], *out["predicted"], *out["hiddens"])
        return out

    @staticmethod
    def _round_bits(result: dict[str, Any], entry: Any) -> dict[str, Any]:
        """Everything a round produces and leaves behind, as bytes."""

        from .selftest import bits

        found: dict[str, Any] = {}
        for level, row in enumerate(result["supports"]):
            for index, array in enumerate(row):
                found[f"support[{level}][{index}]"] = bits(array)
        for level, array in enumerate(result["predicted"]):
            found[f"predicted[{level}]"] = bits(array)
        for level, array in enumerate(result["hiddens"]):
            found[f"stream[{level}]"] = bits(array)
        end, blocks = int(entry.kv.offset), int(entry.pooled_len)
        found["offset"] = end
        found["pooled_len"] = blocks
        found["cache_offsets"] = list(result["cache_offsets"])
        found["keys"] = bits(entry.kv.keys[:, :, :end, :])
        found["values"] = bits(entry.kv.values[:, :, :end, :])
        found["raw_keys"] = bits(entry.raw_keys[:, :end, :])
        found["pooled"] = bits(entry.pooled[:, :blocks, :])
        if isinstance(entry.pooled_f32_t, mx.array):
            found["pooled_f32_t"] = bits(entry.pooled_f32_t[..., :blocks])
        return found

    def _run(
        self,
        hidden: mx.array,
        token: int,
        uniforms: list[float],
        mtp_cache: Any,
        depth: int,
    ) -> dict[str, Any] | None:
        self.counters["rounds"] += 1
        rt = self._rt()
        if rt is None or depth <= 0 or not mtp_cache or len(mtp_cache) != 1:
            return self._decline("shape_of_the_call")
        entry = mtp_cache[0]
        if type(entry).__name__ != "QSACache" or getattr(entry, "fixed_capacity", False):
            return self._decline("cache_type")
        kv = entry.kv
        keys, values, raw, pooled = kv.keys, kv.values, entry.raw_keys, entry.pooled
        if keys is None or values is None or raw is None or pooled is None:
            return self._decline("cache_empty")
        start = int(entry.offset)
        ratio = int(entry.ratio)
        capacity = int(keys.shape[2])
        if start + depth > capacity or int(values.shape[2]) != capacity:
            return self._decline("kv_capacity")  # the stock step grows the buffers
        if int(raw.shape[1]) != capacity:
            return self._decline("raw_capacity")
        if int(entry.pooled_len) != start // ratio:
            return self._decline("pooled_frontier")
        indexer = self._head_indexer(rt)
        if indexer is None:
            return self._decline("indexer_not_found")

        from ..graphbank import TensorOffsetQSACache
        from ..models.qwen4_exp import _qsa_gather_enabled, _qsa_gather_min_context

        if _qsa_gather_enabled() and start + depth >= _qsa_gather_min_context():
            # The rows-gather lane of a one-row step is not proven against the
            # stock step yet.
            return self._decline("rows_gather_context")

        from ..attention_context import vision_rope_state

        started = time.perf_counter()
        vision = vision_rope_state()
        image = vision is not None
        key = (
            plan_key(self.plan, self.hidden_variant),
            depth,
            tuple(keys.shape),
            str(keys.dtype),
            int(pooled.shape[1]),
            ratio,
            image,
        )
        if self._functions.get(key, 0) is None:
            return self._decline("trace_failed_before")
        fn = self._function(key, rt, entry, depth, False, image)

        pooled_in = TensorOffsetQSACache._fixed_bank(pooled, capacity // ratio, 1)
        inputs = [
            hidden,
            mx.array([[int(token)]]),
            mx.array([float(u) for u in uniforms], dtype=mx.float32),
            mx.array(1.0 / float(self.plan.temperature), dtype=mx.float32),
        ]
        if image:
            inputs.append(mx.array(int(vision[1]), dtype=mx.int32))
        first_leaf = len(inputs)
        inputs += [keys, values, mx.array(start, dtype=mx.int32), raw, pooled_in]
        # The head's banks are handed over: nothing else may hold them, so
        # both paths write the new rows in place.
        kv.keys = None
        kv.values = None
        entry.raw_keys = None
        del keys, values, raw
        outputs = None
        ticket = None
        failure = ""
        try:
            from . import runtime as engine_runtime

            if engine_runtime.mode() != "0":
                ticket = self.site(rt).begin(key, inputs, extra_refs=0, started=started)
            if ticket is not None and ticket.kind == "native":
                outputs = list(ticket.outputs)
                self.counters["native"] += 1
            else:
                outputs = list(fn(*inputs))
        except Exception as exc:
            # Tracing the function failed (a kernel that does not take this
            # shape, for example).  Nothing was evaluated; this capacity goes
            # back to the stock loop for good, and the reason is counted.
            failure = f"trace:{type(exc).__name__}"
            self._functions[key] = None
            self.counters["last_trace_error"] = repr(exc)[:400]
        finally:
            if outputs is None:
                # Nothing ran: the cache gets its arrays back as they were.
                kv.keys, kv.values = inputs[first_leaf], inputs[first_leaf + 1]
                entry.raw_keys = inputs[first_leaf + 3]
        del inputs
        if outputs is None:
            return self._decline(failure or "no_outputs")
        leaves = outputs[-5:]
        kv.keys, kv.values = leaves[0], leaves[1]
        entry.raw_keys = leaves[3]
        if ticket is None or ticket.kind != "native":
            mx.async_eval(*outputs)
            if ticket is not None:
                ticket.finish(outputs)
        # The offset the stock steps would have left, and the pooled keys of
        # every block the chain completed, by the stock indexer's own update.
        kv.offset = start + depth
        indexer._extend_pooled(entry, start + depth)
        count = getattr(rt, "_count", None)
        if callable(count):
            for _ in range(depth):
                count("draft_mtp_calls")
        self.counters["served"] += 1
        per_depth = [outputs[5 * level: 5 * level + 5] for level in range(depth)]
        return {
            "supports": [tuple(row[:3]) for row in per_depth],
            "predicted": [row[3] for row in per_depth],
            "hiddens": [row[4] for row in per_depth],
            "cache_offsets": [start + level for level in range(depth)],
        }

    def report(self) -> dict[str, Any]:
        report = dict(self.counters)
        report["declined"] = dict(self.counters["declined"])
        report["functions"] = len(self._functions)
        return report
