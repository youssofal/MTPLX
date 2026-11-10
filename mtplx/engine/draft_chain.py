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

Two readers share the function: the sampled chain (support and device pick
from the uniforms the host hands in) and the greedy chain (argmax), each the
stock block's own expressions.  The attention of a step reads a fixed number
of rows chosen inside the class of key lengths the stock step would read
(``bank_rows``), which is what keeps the bits at every context length.

``MTPLX_NATIVE_ENGINE_DRAFT_CHAIN=1`` turns it on, ``=0`` off; unset, see
``DEFAULT`` below.  ``run`` returns None when it declines a round (counted by
reason); the caller then takes the stock loop.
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
# QA: a file the chain's counters are written to when the process ends (the
# site's block is in /health only while the executor is on).
REPORT_ENV = "MTPLX_NATIVE_ENGINE_DRAFT_CHAIN_REPORT"
# QA: "1" lets the compiled MLX form of the function serve every round the
# site does not take (the executor off, a geometry still warming, a refused
# program).  Off, such a round goes back to the stock loop: on the real pack
# the compiled form alone measured slower than the stock loop's pipeline
# (draft time 5.7 against 4.5 ms a round, lead's window `wa`, 10 Nov 08:07).
FUNCTION_ENV = "MTPLX_NATIVE_ENGINE_DRAFT_CHAIN_FUNCTION"
# QA: "1" lets the chain serve a head whose attention width is not 256 (the
# tiny test packs); its bits are then not promised at an attention class edge.
ANY_GEOMETRY_ENV = "MTPLX_NATIVE_ENGINE_DRAFT_CHAIN_ANY_GEOMETRY"
SITE_NAME = "qwen4.draft_chain"
_ATTRIBUTE = "_mtplx_native_draft_chain"


# What the switch means when it is unset: "off", or "engine" (on wherever the
# native executor is on).  Off until the lead has measured the chain on the
# real pack; the generation loop asks ``for_runtime`` every round, so this
# line is the whole default.
DEFAULT = "off"


def enabled() -> bool:
    raw = os.environ.get(SWITCH_ENV, "").strip().lower()
    if raw in {"1", "on", "true", "yes"}:
        return True
    if raw in {"0", "off", "false", "no"}:
        return False
    if DEFAULT == "engine":
        from . import runtime as engine_runtime

        return bool(engine_runtime.enabled())
    return False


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


def _class_edges() -> list[int]:
    """Key lengths at which MLX's small-query attention changes its arithmetic
    (first length of each class), from the verify lane's own table."""

    from .. import graphbank

    starts = {1}
    starts.update(int(v) for v in graphbank._DENSE_CLASS_FROM)
    starts.update(int(v) + 1 for v in graphbank._DENSE_CLASS_UP_TO)
    return sorted(starts)


# Below this many keys a whole attention class is one cell of the grid.
_SHORT_CONTEXT = 16_384


def _cell_rows(last: int, edges: list[int]) -> int:
    """Rows of the head's buffers for a round whose last key is ``last``."""

    if last < _SHORT_CONTEXT:
        above = [edge for edge in edges if edge > last]
        top = above[0] - 1 if above else last
        return ((top + 1023) // 1024) * 1024
    grid = 1024
    while grid * 16 <= last:
        grid *= 2
    return ((last + grid - 1) // grid) * grid


def bank_rows(start: int, depth: int, ratio: int, edges: list[int] | None = None) -> tuple[int, int | None]:
    """``(buffer rows, attention rows)`` for a round that starts at ``start``;
    the attention rows are None for a round the chain must leave to the stock
    loop.

    A stock draft step attends over exactly the keys written so far: lengths
    ``start + 1`` to ``start + depth`` over the round.  The chain attends over
    a fixed number of rows with the rest masked, and MLX's attention for a
    short query gives the same bits for two key lengths only when both lie in
    one class (it takes its kernel and its number of parallel key blocks from
    the length; a masked key adds an exact zero to its block).  So the
    attention rows are chosen inside the class of the stock lengths, and a
    round whose lengths cross a class edge is left to the stock loop.

    The buffers are kept on a coarse grid so that one traced function, and
    one program of the native executor, serves thousands of rounds.  Under
    16,384 keys a cell is a whole class (1,024, 4,096, 8,192 or 16,384 rows:
    four shapes for every short conversation of the process; reading a few
    thousand masked keys more costs microseconds there).  From 16,384 keys up
    a cell is between a sixteenth and an eighth of the context, so a step
    never reads more than an eighth beyond its keys.  Cells are whole pages,
    which keeps the stock path's own writes in place.
    """

    edges = _class_edges() if edges is None else edges
    first, last = start + 1, start + depth
    buffer_rows = _cell_rows(last, edges)
    low = max(edge for edge in edges if edge <= first)
    above = [edge for edge in edges if edge > first]
    high = above[0] - 1 if above else None
    if high is not None and last > high:
        return buffer_rows, None
    attention_rows = buffer_rows
    if high is not None and attention_rows > high:
        attention_rows = (high // ratio) * ratio
        if attention_rows < last or attention_rows < low:
            return buffer_rows, None
    return buffer_rows, attention_rows


def reachable_arrays(root: Any, *, skip: tuple = (), limit: int = 200_000) -> list:
    """Every array held by ``root`` and what it holds (weights and tables).

    For one small object (the draft head, a compact head): the objects in
    ``skip`` are not entered, so a pointer back to the runtime or the model
    does not turn this into a walk of everything.  Pinned arrays are held for
    the life of the process, so the root must hold nothing a request owns.
    """

    seen: set[int] = {id(obj) for obj in skip}
    found: list = []
    stack = [root]
    while stack and len(seen) < limit:
        obj = stack.pop()
        if isinstance(obj, (str, bytes, int, float, bool, type(None))):
            continue
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, mx.array):
            found.append(obj)
            continue
        if isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple, set, frozenset)):
            stack.extend(obj)
        inner = getattr(obj, "__dict__", None)
        if isinstance(inner, dict) and type(obj).__module__.split(".")[0] in ("mtplx", "mlx"):
            stack.extend(inner.values())
    return found


class _Sampled:
    """How the sampled chain reads a depth (the stock block in generation.py)."""

    name = "sampled"

    def __init__(self, plan: Any, uniforms: list[float]) -> None:
        self.plan = plan
        self.uniforms = uniforms

    def key(self, hidden_variant: Any) -> tuple:
        return ("sampled", *plan_key(self.plan, hidden_variant))

    def extras(self) -> list:
        return [
            mx.array([float(u) for u in self.uniforms], dtype=mx.float32),
            mx.array(1.0 / float(self.plan.temperature), dtype=mx.float32),
        ]

    def traced(self) -> Any:
        from ..qwen4_draft_device_chain import device_predict

        plan = self.plan  # only what ``key`` names is read from it

        def read(logits, level, extras):
            uniforms, scale = extras
            candidates = support(plan, logits, scale)
            predicted = device_predict(plan, *candidates, uniforms[level])
            return [*candidates, predicted], predicted

        return read

    def stock(self, logits: Any, level: int) -> tuple[list, Any]:
        from ..qwen4_draft_device_chain import device_predict, device_support

        candidates = device_support(self.plan, logits)
        predicted = device_predict(
            self.plan, *candidates, mx.array(float(self.uniforms[level]), dtype=mx.float32)
        )
        return [*candidates, predicted], predicted

    @staticmethod
    def result(levels: list[list], hiddens: list, offsets: list[int]) -> dict[str, Any]:
        return {
            "supports": [tuple(row[:3]) for row in levels],
            "predicted": [row[3] for row in levels],
            "hiddens": hiddens,
            "cache_offsets": offsets,
        }


class _Greedy:
    """How the greedy chain reads a depth (the stock block in generation.py)."""

    name = "greedy"

    def __init__(self, prescatter_plan: Any, want_confidence: bool) -> None:
        self.plan = prescatter_plan
        self.want_confidence = bool(want_confidence)

    def key(self, hidden_variant: Any) -> tuple:
        plan = self.plan
        compact = None if plan is None else (id(plan.head), int(plan.rows), int(plan.vocab_rows))
        return ("greedy", compact, self.want_confidence, str(hidden_variant))

    def extras(self) -> list:
        return []

    def traced(self) -> Any:
        plan, want_confidence = self.plan, self.want_confidence

        def read(logits, level, extras):
            del level, extras
            return _Greedy._read(plan, want_confidence, logits)

        return read

    def stock(self, logits: Any, level: int) -> tuple[list, Any]:
        del level
        return self._read(self.plan, self.want_confidence, logits)

    @staticmethod
    def _read(plan: Any, want_confidence: bool, logits: Any) -> tuple[list, Any]:
        # The stock block's two spellings, line for line.
        if plan is not None:
            from ..qwen4_draft_k20_prescatter import greedy_chain_step

            token, confidence = greedy_chain_step(plan, logits, want_confidence=want_confidence)
            return ([token] if confidence is None else [token, confidence]), token
        row = logits[:, -1, :][0]
        token = mx.argmax(row, axis=-1)
        if want_confidence:
            return [token, mx.exp(mx.max(row) - mx.logsumexp(row))], token
        return [token], token

    @staticmethod
    def result(levels: list[list], hiddens: list, offsets: list[int]) -> dict[str, Any]:
        return {
            "tokens": [row[0] for row in levels],
            "confidences": [row[1] for row in levels if len(row) > 1],
            "hiddens": hiddens,
            "cache_offsets": offsets,
        }


class DraftChain:
    """One runtime's draft chain.  See the module text."""

    def __init__(self, rt: Any) -> None:
        self._rt = weakref.ref(rt)
        self.hidden_variant: Any = None
        self._committed: int | None = None  # tokens of the answer so far (set by run)
        self._functions: dict[tuple, Any] = {}
        self._heads: dict[int, Any] = {}  # compact draft heads of the plans served, by id
        self._site: Any = None
        self._indexer: Any = None
        self.counters: dict[str, Any] = {"rounds": 0, "served": 0, "native": 0, "declined": {}}
        self._check = os.environ.get(CHECK_ENV, "").strip() == "1"
        # The check compares the function with the stock round, so it needs
        # the function to serve.
        self._function_serves = self._check or os.environ.get(FUNCTION_ENV, "").strip() == "1"
        self._edges = _class_edges()
        self._any_geometry = os.environ.get(ANY_GEOMETRY_ENV, "").strip() == "1"
        report_path = os.environ.get(REPORT_ENV, "").strip()
        if report_path:
            import atexit
            import json

            def write_report(path: str = report_path, chain_ref: Any = weakref.ref(self)) -> None:
                chain = chain_ref()
                if chain is not None:
                    try:
                        with open(path, "w") as handle:
                            json.dump(chain.report(), handle, indent=1, default=str)
                    except OSError:
                        pass

            atexit.register(write_report)

    # ------------------------------------------------------------ plumbing

    def _grow(self, entry: Any, rows: int) -> None:
        """Bring the head's four buffers to at least ``rows`` rows.

        The same bytes in every row written so far and zeros after them, which
        is what the stock growth leaves (it grows the keys and values one
        step of 256 rows at a time, copying them whole each time; here they
        grow to the grid of ``bank_rows``, far less often).  Nothing reads a
        capacity: the stock step, the history replay and the session state
        all go by the offset.
        """

        from ..graphbank import TensorOffsetQSACache

        kv = entry.kv
        ratio = int(entry.ratio)
        grown = []
        if int(kv.keys.shape[2]) < rows or int(kv.values.shape[2]) < rows:
            kv.keys = TensorOffsetQSACache._fixed_bank(kv.keys, max(rows, int(kv.keys.shape[2])), 2)
            kv.values = TensorOffsetQSACache._fixed_bank(kv.values, max(rows, int(kv.values.shape[2])), 2)
            grown += [kv.keys, kv.values]
        if int(entry.raw_keys.shape[1]) < rows:
            entry.raw_keys = TensorOffsetQSACache._fixed_bank(entry.raw_keys, rows, 1)
            grown.append(entry.raw_keys)
        if int(entry.pooled.shape[1]) < rows // ratio:
            entry.pooled = TensorOffsetQSACache._fixed_bank(entry.pooled, rows // ratio, 1)
            grown.append(entry.pooled)
        if grown:
            mx.eval(*grown)
            self.counters["grown"] = self.counters.get("grown", 0) + 1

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
            heads = self._heads

            def weights() -> list:
                # What a draft step reads and nothing writes: every parameter
                # of the model (as the verify site pins them), the private
                # tables of the draft head's own modules, and the compact
                # draft heads of the sampling plans served so far.  Not a walk
                # of the model object: on the real pack that walk ran out
                # before it reached the head's expert weights (every program
                # refused, `undeclared_external`, 10 Nov 08:07) and held
                # whatever else it met for the life of the process.
                live = ref()
                if live is None:
                    return []
                model = getattr(live.model, "language_model", live.model)
                found = list(sites_qwen4.model_arrays(live))
                found += reachable_arrays(getattr(model, "mtp", None), skip=(live, live.model, model))
                for head in list(heads.values()):
                    found += reachable_arrays(head, skip=(live, live.model, model))
                unique: dict[int, Any] = {id(array): array for array in found}
                return list(unique.values())

            # Asked again before every recording: the set of compact heads grows.
            if hasattr(site, "pin_before_each_recording"):
                site.pin_before_each_recording(weights)
            else:
                site.pin_from(weights)
            # The small persistent operands a trace reads from memory (the
            # block-score divisor): bound, not baked (agent B's finding).
            operands = getattr(sites_qwen4, "persistent_operands", None)
            if operands is not None and hasattr(site, "pin_before_each_recording"):
                site.pin_before_each_recording(operands)
            registry = getattr(sites_qwen4, "_SITES", None)
            if registry is not None:
                registry.add(site)
            self._site = site
        return self._site

    def _function(
        self, key: tuple, reader: Any, entry: Any, depth: int, attention_rows: int,
        extras: int, image: bool,
    ) -> Any:
        fn = self._functions.get(key)
        if fn is not None:
            return fn

        from ..attention_context import attention_phase, current_attention_phase
        from ..compile_state import compiled_step_body
        from ..graphbank import TensorOffsetKVCache, TensorOffsetQSACache

        read = reader.traced()
        hidden_variant = self.hidden_variant
        ratio = int(entry.ratio)
        kv_step = int(getattr(entry.kv, "step", 256))
        rows_gather_kv_m4 = entry.rows_gather_kv_m4
        indexer_budget = int(getattr(entry, "indexer_budget", 0) or 0)
        phase = current_attention_phase()
        runtime_ref = self._rt

        def chain(widened, token_ids, *rest):
            # Python body: runs when the function is traced, never on a replay.
            live = runtime_ref()
            read_inputs, state = rest[:extras], rest[extras:]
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
            # A one-row step never takes the rows-gather lane in the stock
            # path (it serves widths 2 to 8), at any context: the dense lane,
            # reading ``attention_rows`` keys (see ``bank_rows``).
            bank = TensorOffsetQSACache(
                kv,
                raw_keys,
                pooled_keys,
                compress_ratio=ratio,
                rows_gather=False,
                rows_gather_kv_m4=rows_gather_kv_m4,
                rows_gather_enabled=False,
                rows_gather_min_context=0,
                dense_capacity=attention_rows,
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
                    produced, predicted = read(logits, level, read_inputs)
                    stream = stream_next[:, -1:, :]
                    token = predicted.reshape(1, 1).astype(mx.int32)
                    outputs.extend([*produced, stream])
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
        *,
        committed: int | None = None,
    ) -> dict[str, Any] | None:
        """All ``depth`` sampled draft steps of the round, or None (stock loop).

        Returns ``supports``, ``predicted``, ``hiddens`` and ``cache_offsets``,
        one entry per depth, as the stock block builds them.
        """

        if plan is None:
            return None
        self._committed = committed
        self._heads.setdefault(id(plan.head), plan.head)
        return self._serve(_Sampled(plan, uniforms), hidden, token, mtp_cache, depth, hidden_variant)

    def run_greedy(
        self,
        hidden: mx.array,
        token: int,
        mtp_cache: Any,
        depth: int,
        prescatter_plan: Any,
        want_confidence: bool,
        hidden_variant: Any,
        *,
        committed: int | None = None,
    ) -> dict[str, Any] | None:
        """All ``depth`` greedy draft steps of the round, or None (stock loop).

        Returns ``tokens``, ``confidences`` (empty unless traced), ``hiddens``
        and ``cache_offsets``, one entry per depth, evaluated or on their way.
        """

        self._committed = committed
        if prescatter_plan is not None:
            self._heads.setdefault(id(prescatter_plan.head), prescatter_plan.head)
        return self._serve(
            _Greedy(prescatter_plan, want_confidence), hidden, token, mtp_cache, depth, hidden_variant
        )

    def _serve(self, reader, hidden, token, mtp_cache, depth, hidden_variant):
        self.hidden_variant = hidden_variant
        if not self._check:
            return self._run(reader, hidden, token, mtp_cache, depth)
        from .diagnose import copy_bits

        entry = mtp_cache[0] if mtp_cache else None
        if type(entry).__name__ != "QSACache" or entry.kv.keys is None or entry.pooled is None:
            return self._run(reader, hidden, token, mtp_cache, depth)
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
        served = self._run(reader, hidden, token, mtp_cache, depth)
        if served is None:
            return None
        mx.eval(*self._arrays(served))
        mine = self._round_bits(served, entry)
        # Back to the start, then the same round the stock way.
        for name, holder in zip(names, holders):
            setattr(holder, name, copy_bits(before[name]) if name in before else None)
        entry.kv.offset, entry.pooled_len = offset, pooled_len
        stock = self._stock_round(reader, hidden, token, mtp_cache, depth)
        theirs = self._round_bits(stock, entry)
        self.counters["checked"] = self.counters.get("checked", 0) + 1
        different = [name for name in theirs if mine.get(name) != theirs[name]]
        if different:
            self.counters["check_mismatches"] = self.counters.get("check_mismatches", 0) + 1
            found = {"round": self.counters["rounds"], "offset": offset, "different": different[:12]}
            self.counters.setdefault("first_mismatch", found)
            listed = self.counters.setdefault("mismatches", [])
            if len(listed) < 16:
                listed.append(found)
        return stock

    def _stock_round(self, reader, hidden, token, mtp_cache, depth) -> dict[str, Any]:
        """The round as the stock loop builds it (mtplx/generation.py)."""

        rt = self._rt()
        levels, hiddens, offsets = [], [], []
        stream, tok = hidden, mx.array([[int(token)]])
        for level in range(depth):
            offsets.append(int(mtp_cache[0].offset))
            logits, stream_next = rt.draft_mtp(
                stream,
                tok,
                mtp_cache=mtp_cache,
                return_hidden=True,
                mtp_hidden_variant=self.hidden_variant,
                mtp_depth=level + 1,
                position_offset=None,
            )
            produced, predicted = reader.stock(logits, level)
            tok = predicted.reshape(1, 1).astype(mx.int32)
            stream = stream_next[:, -1:, :]
            levels.append(list(produced))
            hiddens.append(stream)
        out = reader.result(levels, hiddens, offsets)
        mx.eval(*self._arrays(out))
        return out

    @staticmethod
    def _arrays(result: dict[str, Any]) -> list:
        found: list = []
        for name, value in result.items():
            if name == "cache_offsets":
                continue
            for item in value:
                found.extend(item if isinstance(item, (tuple, list)) else [item])
        return found

    @staticmethod
    def _round_bits(result: dict[str, Any], entry: Any) -> dict[str, Any]:
        """Everything a round produces and leaves behind, as bytes."""

        from .selftest import bits

        found: dict[str, Any] = {}
        for name, value in result.items():
            if name == "cache_offsets":
                found[name] = list(value)
                continue
            for level, item in enumerate(value):
                parts = item if isinstance(item, (tuple, list)) else [item]
                for index, array in enumerate(parts):
                    found[f"{name}[{level}][{index}]"] = bits(array)
        end, blocks = int(entry.kv.offset), int(entry.pooled_len)
        found["offset"] = end
        found["pooled_len"] = blocks
        found["keys"] = bits(entry.kv.keys[:, :, :end, :])
        found["values"] = bits(entry.kv.values[:, :, :end, :])
        found["raw_keys"] = bits(entry.raw_keys[:, :end, :])
        found["pooled"] = bits(entry.pooled[:, :blocks, :])
        if isinstance(entry.pooled_f32_t, mx.array):
            found["pooled_f32_t"] = bits(entry.pooled_f32_t[..., :blocks])
        return found

    def _run(self, reader, hidden, token, mtp_cache, depth) -> dict[str, Any] | None:
        self.counters["rounds"] += 1
        rt = self._rt()
        if rt is None or depth <= 0 or not mtp_cache or len(mtp_cache) != 1:
            return self._decline("shape_of_the_call")
        entry = mtp_cache[0]
        if type(entry).__name__ != "QSACache" or getattr(entry, "fixed_capacity", False):
            return self._decline("cache_type")
        kv = entry.kv
        if kv.keys is None or kv.values is None or entry.raw_keys is None or entry.pooled is None:
            return self._decline("cache_empty")
        start = int(entry.offset)
        ratio = int(entry.ratio)
        if int(entry.pooled_len) != start // ratio:
            return self._decline("pooled_frontier")
        indexer = self._head_indexer(rt)
        if indexer is None:
            return self._decline("indexer_not_found")
        if int(kv.keys.shape[3]) != 256 and not self._any_geometry:
            # The classes of ``bank_rows`` are those of the kernels MLX serves
            # a short query with at this head width, and the bits were
            # compared at this width (the Flash-Next head's).
            return self._decline("head_width")
        started = time.perf_counter()
        buffer_rows, attention_rows = bank_rows(start, depth, ratio, self._edges)
        # The buffers go to the grid before anything else, also for a round
        # the stock loop will serve: the stock steps then never grow them by
        # their own rule, and every session meets the same shapes (one
        # program a grid cell, not one per history of growth).
        self._grow(entry, buffer_rows)
        if attention_rows is None:
            # The round's key lengths cross an edge of MLX's attention
            # classes (or no whole-ratio width fits under it): at most a few
            # rounds at each of nine edges.
            return self._decline("attention_class_edge")

        from ..attention_context import vision_rope_state

        keys, values, raw, pooled = kv.keys, kv.values, entry.raw_keys, entry.pooled
        vision = vision_rope_state()
        image = vision is not None
        key = (
            reader.key(self.hidden_variant),
            depth,
            attention_rows,
            tuple(keys.shape),
            str(keys.dtype),
            int(raw.shape[1]),
            int(pooled.shape[1]),
            ratio,
            image,
        )
        if self._functions.get(key, 0) is None:
            return self._decline("trace_failed_before")
        from . import runtime as engine_runtime
        from .runtime import ReplayLost

        # Does the site take this round (a live program, or its turn to be
        # recorded or checked)?  If not, the stock loop serves it at the
        # stock loop's cost; the site has counted why.
        planned = False
        quiet = False
        site = None
        if engine_runtime.mode() != "0":
            from .site import quiet_start

            site = self.site(rt)
            quiet = self._committed is not None and quiet_start(self._committed)
            if hasattr(site, "plan"):
                planned = bool(site.plan(key, quiet=quiet))
                if not planned and not self._function_serves:
                    return self._decline("site_declines")
        elif not self._function_serves:
            return self._decline("executor_off")
        extras = reader.extras()
        fn = self._function(key, reader, entry, depth, attention_rows, len(extras), image)

        inputs = [hidden, mx.array([[int(token)]]), *extras]
        if image:
            inputs.append(mx.array(int(vision[1]), dtype=mx.int32))
        first_leaf = len(inputs)
        inputs += [keys, values, mx.array(start, dtype=mx.int32), raw, pooled]
        # The head's banks are handed over: nothing else may hold them, so
        # both paths write the new rows in place.  That goes for the pooled
        # keys too (held twice, every step would copy the whole array to
        # write one row): the rows the chain writes there are written again
        # below by the stock indexer, from the raw rows, as the stock steps
        # write them.
        kv.keys = None
        kv.values = None
        entry.raw_keys = None
        entry.pooled = None
        del keys, values, raw, pooled
        outputs = None
        ticket = None
        failure = ""
        try:
            if site is not None and (planned or not hasattr(site, "plan")):
                # A request's first rounds are served by a live program,
                # never spent on recording or checking one (the verify
                # site's rule: the first words of an answer).
                if planned:
                    ticket = site.begin(
                        key, inputs, extra_refs=0, started=started, quiet=quiet, planned=True
                    )
                else:
                    ticket = site.begin(key, inputs, extra_refs=0, started=started, quiet=quiet)
            if ticket is not None and ticket.kind == "native":
                outputs = list(ticket.outputs)
                self.counters["native"] += 1
            elif ticket is not None and ticket.kind == "fallback" and not self._function_serves:
                # The site took nothing after all (the banks have another
                # holder, say): nothing ran, the stock loop serves.
                failure = f"site:{ticket.reason}"[:64]
            else:
                outputs = list(fn(*inputs))
        except ReplayLost as lost:
            # A replay of the chain was committed and gave no outputs.  If it
            # ran on the head's own banks their content is unknown (and after
            # a timeout the GPU may still be writing them): the request fails
            # and its session's state is dropped, as for the verify site.
            self.counters["replay_lost"] = self.counters.get("replay_lost", 0) + 1
            if lost.wrote_inputs:
                raise
            failure = f"replay_lost:{lost.code}"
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
                entry.pooled = inputs[first_leaf + 4]
        del inputs
        if outputs is None:
            return self._decline(failure or "no_outputs")
        leaves = outputs[-5:]
        kv.keys, kv.values = leaves[0], leaves[1]
        entry.raw_keys = leaves[3]
        entry.pooled = leaves[4]
        if ticket is None or ticket.kind != "native":
            mx.async_eval(*outputs)
        if ticket is not None:
            # A recorded or checked round is completed here; a native round
            # closes its timing sample.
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
        self.counters[reader.name] = self.counters.get(reader.name, 0) + 1
        width = (len(outputs) - 5) // depth
        per_depth = [outputs[width * level: width * level + width] for level in range(depth)]
        return reader.result(
            [row[:-1] for row in per_depth],
            [row[-1] for row in per_depth],
            [start + level for level in range(depth)],
        )

    def report(self) -> dict[str, Any]:
        report = dict(self.counters)
        report["declined"] = dict(self.counters["declined"])
        report["functions"] = len(self._functions)
        return report
