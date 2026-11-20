"""One decode round of the 35B-A3B as one program (``MTPLX_ROUND_PROGRAM=1``; off by default).

A round of the capture-commit lane is four trips today, each closed by a host
wait: the draft chain (three eager draft steps and their read), the verify
replay, the host's acceptance read, then the target commit and the draft
history append. Here the whole round is one function of arrays: the draft
hidden row, the anchor token, the draft history banks and their offset, and
every state leaf of the target's verify bank. It returns the three drafts, the
accepted count, the next anchor, its hidden and logits rows, the next history
banks and the committed target leaves, plus the bank rows it overwrites in
place (so a round can be undone). The native engine records it like the
verify step (``ROUND_SITE``) and replays it as one command buffer; the host
reads the drafts, the count and the anchor once a round.

Exactness (class A; greedy rounds). Every piece is the stock round's own
arithmetic, in the stock order:

* the draft steps are the exact draft step (``kernels.draft_step.program``):
  the eager step's kernels, attending over the live history padded only inside
  its attention class (``draft_step.Step._attention_class`` proves padding
  there gives the stock reduction's bits; the extent here never leaves the
  class of the rows it covers, ``graphbank._dense_lane_rows``);
* the verify is the bank's own step for this bucket, routed and promoted by
  the bank exactly as its dispatch would (``CompiledVerifyBank.round_verify``)
  and traced under the request's exactness scope;
* acceptance and the next anchor are argmaxes of the same logits rows;
* the target commit keeps the verified prefix with the tape replay's own
  arithmetic, the kept row count read on the device (``_commit_kernel``);
* the history projects every possible kept prefix with its own row count (a
  one-row product and a three-row one are different kernels) and writes the
  one the count selects, as the stock append writes exactly the kept rows.

The engine's first-use check holds each recorded program to the MLX round bit
for bit, and the request's answer to the stock lane's
(``tests/engine/test_round_program.py``: same tokens, same final caches).

A round the program does not serve is left untouched for the stock round: a
sampled request (for now), a round of another depth, one near ``max_tokens``,
a steering guard, every bank condition ``round_verify`` names. A round whose
accepted drafts hold a stop token is undone from the rows the program saved
(the stock round ends a response at that token with its own bookkeeping) and
served by the stock round.
"""

from __future__ import annotations

import ast
import inspect
import os
import time
from collections import Counter
from functools import lru_cache
from typing import Any

import mlx.core as mx

SWITCH = "MTPLX_ROUND_PROGRAM"
ROUND_SITE = "qwen35.round"
_SITE_ATTRIBUTE = "_mtplx_native_qwen35_round_site"
DEPTH = 3
WIDTH = DEPTH + 1


def enabled() -> bool:
    return os.environ.get(SWITCH, "").strip() == "1"


# ---- the target commit at a device-chosen prefix -----------------------------


@lru_cache(maxsize=1)
def _commit_kernel():
    """``gdn_capture``'s tape replay with the kept row count read on the device.

    The source is the verified replay kernel's own, with two edits: the state
    starts from the verify's final state when every row is kept (no replay),
    and the replay runs ``keep`` steps instead of a host constant. It also
    copies the convolution tail of row ``keep - 1``, as the stock commit does.
    """

    from . import gdn_capture as gc

    definition = ast.parse(inspect.getsource(gc._make_linear_gated_delta_from_conv_tape_replay_kernel)).body[0]
    source = next(node.value.value for node in definition.body
                  if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant))
    start = "const device StT* state_ptr = state_in +"
    steps = "t < Steps"
    if source.count(start) != 1 or source.count(steps) != 1:
        raise RuntimeError("the tape replay kernel changed shape; the round commit needs its review")
    source = source.replace(start, "const device StT* state_ptr = (keep >= T ? final_state : state_in) +")
    source = source.replace(steps, "t < (keep >= T ? 0 : keep)")
    source += """
        const size_t index = (size_t(n)*Dv+dv_idx)*32+dk_idx;
        const size_t span = size_t(Hv)*Dv*32*B;
        for (size_t j=index; j<size_t(B)*ConvKeep*ConvDim; j+=span) {
            const size_t per_batch = size_t(ConvKeep)*ConvDim;
            const size_t ix = (j/per_batch*T+(keep-1))*per_batch+j%per_batch;
            next_conv[j] = all_conv[ix];
        }
    """
    return mx.fast.metal_kernel(
        name="mtplx_round_tape_commit",
        input_names=["tape", "conv_out", "g", "state_in", "T", "keep", "final_state", "all_conv"],
        output_names=["state_out", "next_conv"],
        source=source,
    )


def commit_recurrent(capture: dict, last_state: mx.array, keep: mx.array) -> tuple[mx.array, mx.array]:
    """(convolution tail, recurrent state) after the first ``keep`` verified rows."""

    from . import gdn_capture as gc

    tape, conv, decay, old, history = (capture[k] for k in ("tape", "conv_out", "g", "state_in", "conv_states"))
    b, rows, width = conv.shape
    meta = capture["gdn_meta"]
    dk, dv, hk, hv, kdim = (gc._gdn_meta_int(meta, k)
                            for k in ("head_k_dim", "head_v_dim", "num_k_heads", "num_v_heads", "key_dim"))
    tg = 8 if dv % 8 == 0 else 4
    state, next_conv = _commit_kernel()(
        inputs=[tape, conv, decay, old, rows, keep, last_state, history],
        template=[("InT", conv.dtype), ("StT", old.dtype), ("Dk", dk), ("Dv", dv), ("Hk", hk), ("Hv", hv),
                  ("KeyDim", kdim), ("ConvDim", width), ("ConvKeep", history.shape[2]), ("B", b)],
        grid=(32, dv, b * hv), threadgroup=(32, tg, 1),
        output_shapes=[old.shape, (b, history.shape[2], width)],
        output_dtypes=[old.dtype, history.dtype],
    )
    return next_conv, state


# ---- the draft history the projections write into ---------------------------


class _Projected:
    """A draft-history view for ``mtp_update_cache``: it keeps the projected
    key and value rows of the kept prefix (the authoritative rows) and hands
    the attention the bank under the live-row mask (whose result nothing
    reads)."""

    def __init__(self, keys, values, at, extent):
        self.keys, self.values = keys, values
        self.write_at = self.offset = at
        self.extent = extent
        self.appended_keys = self.appended_values = None

    def make_mask(self, n, **kwargs):
        return mx.arange(self.extent)[None, :] <= (self.write_at + mx.arange(n))[:, None]

    def update_and_fetch(self, keys, values):
        self.appended_keys, self.appended_values = keys, values
        return self.keys[..., : self.extent, :], self.values[..., : self.extent, :]


def _choose(options: list, which: mx.array):
    value = options[-1]
    for index in reversed(range(len(options) - 1)):
        value = mx.where(which == index, options[index], value)
    return value


def _rows(leaf: mx.array, start: mx.array, count: int, *, paged: bool) -> mx.array:
    """``count`` token rows of a key or value bank from ``start``: axis 2 of a
    dense bank ``[1, heads, capacity, dim]``; the flattened first two axes of a
    paged one ``[blocks, block_size, heads, dim]`` (rows are contiguous)."""

    if paged:
        flat = leaf.reshape(-1, *leaf.shape[2:])
        return mx.slice(flat, start.reshape(1), axes=(0,), slice_size=(count, *leaf.shape[2:]))
    return mx.slice(leaf, start.reshape(1), axes=(2,), slice_size=(*leaf.shape[:2], count, leaf.shape[3]))


def _put_rows(leaf: mx.array, rows: mx.array, start: mx.array, *, paged: bool) -> mx.array:
    if paged:
        flat = leaf.reshape(-1, *leaf.shape[2:])
        return mx.slice_update(flat, rows, start.reshape(1), axes=(0,)).reshape(leaf.shape)
    return mx.slice_update(leaf, rows, start.reshape(1), axes=(2,))


# ---- the site ------------------------------------------------------------------


def _output_name(index: int) -> str:
    names = ("drafts", "accepted", "next anchor", "next hidden", "next logits", "history keys", "history values")
    return names[index] if index < len(names) else f"output[{index}] (committed leaves, then saved rows)"


def round_site(rt: Any):
    """The runtime's round site (one per loaded model; its programs serve every request)."""

    import weakref

    from .draft_program import _pins
    from .engine import sites_qwen4
    from .engine.site import ReplaySite

    site = getattr(rt, _SITE_ATTRIBUTE, None)
    if site is None:
        ref = weakref.ref(rt)
        site = ReplaySite(ROUND_SITE, output_names=_output_name)
        site.pin_from(lambda: _pins(ref()))
        site.pin_before_each_recording(sites_qwen4.persistent_operands)
        object.__setattr__(rt, _SITE_ATTRIBUTE, site)
        sites_qwen4._SITES.add(site)
    return site


class RoundLane:
    """One request's whole-round programs (greedy, depth three)."""

    def __init__(self, rt: Any, bank: Any, *, hidden_variant: str, draft_variant: str, order: str) -> None:
        from .kernels import draft_step
        from .kernels.expert_block import tables

        self.rt, self.bank = rt, bank
        self.text = getattr(rt.model, "language_model", rt.model)
        self.head = getattr(self.text, "_mtplx_draft_lm_head", None)
        self.compact = callable(getattr(self.head, "expand_logits", None))
        self.project = self.head.head if self.compact else self.head
        self.attention = self.text.mtp.layers[0].self_attn
        self.geometry = draft_step._geometry(self.text)
        self.table = tables.gate(self.geometry[0], tables.EAGER)
        self.hidden_variant, self.draft_variant, self.order = hidden_variant, draft_variant, order
        self.site = round_site(rt)
        # This request's share of the site's counters and native timing.
        self._site_base = self.site.snapshot()
        self.programs: dict[tuple, Any] = {}
        self.classes: dict[tuple, Any] = {}
        self.stats: Counter = Counter()
        self.reasons: Counter = Counter()
        self.seconds = 0.0

    # -- request admission ---------------------------------------------------

    @classmethod
    def for_request(cls, rt: Any, bank: Any, *, why_not: dict, **settings) -> "RoundLane | None":
        def refuse(reason: str) -> None:
            why_not["round_program"] = reason
            return None

        from .engine import sites_qwen35
        from .kernels import draft_step, launch_cuts

        if bank is None:
            return refuse("no compiled verify bank")
        if getattr(bank, "capture_backend", None) != "linear_gdn_from_conv_tape":
            # The commit replays the conv tape (the serving default); another
            # capture layout keeps the stock commit.
            return refuse(f"capture backend {getattr(bank, 'capture_backend', None)}")
        if not sites_qwen35.serves(rt):
            return refuse("the verify site does not serve this model")
        text = getattr(rt.model, "language_model", rt.model)
        if draft_step._geometry(text) is None:
            return refuse("draft layer geometry")
        head = getattr(text, "_mtplx_draft_lm_head", None)
        project = head.head if callable(getattr(head, "expand_logits", None)) else head
        import mlx.nn as nn
        if type(project) is not nn.QuantizedLinear:
            return refuse("draft projection uses a separate head implementation")
        if getattr(rt, "mtp_adapter_path", None) is not None:
            return refuse("a depth adapter needs its own draft forward")
        if any(not launch_cuts.requested(name) for name in
               (draft_step.draft_input_norms.CUT, draft_step.attention_verify.CUT, draft_step.residual_norm.CUT, "expert_block")):
            return refuse("a draft component cut is switched off")
        return cls(rt, bank, **settings)

    # -- one round -----------------------------------------------------------

    def _extent(self, live: int, cap: int) -> int:
        from .graphbank import _dense_lane_rows

        bucket = 1024
        while bucket < live:
            bucket *= 2
        return min(cap, _dense_lane_rows(live, 1, bucket))

    def _class_proved(self, inputs: list, extent: int, step: int) -> str | None:
        """The exact draft step's padding proof for this extent's attention class."""

        from .graphbank import dense_attention_class

        category = dense_attention_class(extent)
        # The proof is of the loaded draft layer, so one per class serves every request.
        proved = getattr(self.rt, "_mtplx_round_classes", None)
        if proved is None:
            proved = {}
            object.__setattr__(self.rt, "_mtplx_round_classes", proved)
        self.classes = proved
        if category not in self.classes:
            step_owner = getattr(self.rt, "_mtplx_exact_draft", None)
            if step_owner is None:
                from .kernels import draft_step
                from .kernels.first_use import ProofCache

                step_owner = draft_step.Step(self.text, self.geometry, ProofCache(None, None))
            try:
                passed, why = step_owner._attention_class(inputs, step, extent)
            except Exception as exc:  # the class proof is a precondition, never fatal
                passed, why = None, f"{type(exc).__name__}: {exc}"
            self.classes[category] = None if passed else (why or "padding proof failed")
        return self.classes[category]

    def _function(self, key: tuple, spec: list, fn: Any, extent: int, paged: list[bool]):
        from .graphbank import VERIFY_SPEC_KIND_FULL_ATTN, VERIFY_SPEC_KIND_GDN
        from .kernels import draft_step, history_rows

        text, head, attention = self.text, self.head, self.attention
        bank = self.bank
        heads, width = self.geometry[2], self.geometry[3]
        variant, order = self.draft_variant, self.order

        def round_fn(h, anchor, k, v, offset, *leaves):
            token = anchor
            drafts = []
            for j in range(DEPTH):
                raw, h, k, v, post = draft_step.program(text, h, token, k, v, offset + j, offset + j, extent=extent,
                                                        order=order, variant=variant, table=self.table,
                                                        project=self.project)
                logits = head.expand_logits(raw, post, remember=False) if self.compact else raw
                token = mx.argmax(logits[0, -1, :]).reshape(1, 1).astype(mx.int32)
                drafts.append(token)
            tentative = mx.concatenate(drafts, axis=1)
            verify = fn(mx.concatenate([anchor, tentative], axis=1), *leaves)
            logits, hidden, captured, final = bank._unpack_outputs(verify)
            captures = bank._rebuild_captures(captured)
            read = mx.argmax(logits, axis=-1).astype(mx.int32)
            missed = mx.where(read[0, :DEPTH] != tentative[0], mx.arange(DEPTH, dtype=mx.int32), DEPTH)
            accepted = mx.min(missed)
            keep = accepted + 1
            committed = []
            position = 0
            for idx, kind, n in spec:
                full = final[position:position + n]
                position += n
                if kind == VERIFY_SPEC_KIND_FULL_ATTN:
                    committed.extend([*full[:2], full[2] - (WIDTH - keep)])
                    continue
                if kind != VERIFY_SPEC_KIND_GDN or n != 2:
                    raise ValueError(f"round program: unsupported state leaf kind {kind!r} x{n}")
                committed.extend(commit_recurrent(captures[idx], full[1], keep))
            begin = offset + 1
            # Rows past the kept prefix lie past the next history offset, which
            # no read reaches before the next round's draft writes them, so
            # they are written as zeros: reading the bank's old rows here would
            # give it a second reader, and MLX would copy it instead of
            # writing it in place.
            blank = mx.zeros((1, heads, DEPTH, width), dtype=k.dtype)
            possible_k, possible_v = [blank], [blank]
            for kept in range(1, WIDTH):
                part = _Projected(k, v, begin, extent)
                text.mtp_update_cache(hidden[:, :kept, :], tentative[:, :kept], mtp_cache=[part],
                                      concat_order=order, mtp_hidden_variant=variant)
                possible_k.append(mx.concatenate([part.appended_keys, blank[:, :, kept:]], axis=2))
                possible_v.append(mx.concatenate([part.appended_values, blank[:, :, kept:]], axis=2))
            k_patch, v_patch = _choose(possible_k, accepted), _choose(possible_v, accepted)
            write = history_rows.writer(attention, k, v, k_patch, v_patch, begin)
            if write is None:
                next_k = mx.slice_update(k, k_patch, begin.reshape(1), axes=(2,))
                next_v = mx.slice_update(v, v_patch, begin.reshape(1), axes=(2,))
            else:
                next_k, next_v = write(k, k_patch, begin), write(v, v_patch, begin)
            at = accepted.reshape(1)
            return [tentative, accepted, mx.take(read[0], accepted), mx.take(hidden, at, axis=1),
                    mx.take(logits, at, axis=1), next_k, next_v, *committed]

        return round_fn

    def round(self, cache: Any, mtp_cache: Any, hidden: mx.array, primary: int, *,
              committed_count: int, stop: Any, exact: bool) -> dict | None:
        """Serve this round, or return None with nothing changed (the stock round serves it)."""

        from mlx_lm.models.cache import KVCache

        from .attention_context import exact_verify
        from .graphbank import VERIFY_SPEC_KIND_FULL_ATTN

        started = time.perf_counter()

        def decline(reason: str) -> None:
            self.reasons[reason] += 1
            return None

        if not mtp_cache or len(mtp_cache) != 1 or type(mtp_cache[0]) is not KVCache:
            return decline("draft history container")
        entry = mtp_cache[0]
        if entry.keys is None or entry.values is None or not isinstance(entry.offset, int):
            return decline("draft history is empty")
        dtype, width, heads, d = self.geometry
        if (hidden.shape != (1, 1, width) or hidden.dtype != dtype or entry.keys.dtype != dtype
                or entry.keys.shape[:2] != (1, heads) or entry.keys.shape[3] != d):
            return decline("draft inputs")
        offset = int(entry.offset)
        live = offset + WIDTH
        with exact_verify(exact):
            routed = self.bank.round_verify(cache, WIDTH, self.hidden_variant)
            if isinstance(routed, str):
                return decline(f"bank:{routed}")
            key, fn, leaves, bucket = routed
            del routed  # the leaves' only holders must be their cache entries and the inputs
            spec = list(self.bank._spec or [])
            paged = [hasattr(cache[idx], "num_blocks") for idx, kind, _n in spec if kind == VERIFY_SPEC_KIND_FULL_ATTN]
            # (The paged layout keys the program: its leaves have another shape.)
            banks: set[int] = set()
            position = 0
            for _idx, kind, n in spec:
                if kind == VERIFY_SPEC_KIND_FULL_ATTN:
                    banks.update((position, position + 1))
                position += n
            if entry.keys.shape[2] < live:
                # Room for this round's rows: whole zero rows appended, as the
                # stock cache grows; the bank then keeps its capacity for a while.
                cap = max(2 * int(entry.keys.shape[2]), live + 1024)
                zeros = mx.zeros((1, heads, cap - int(entry.keys.shape[2]), d), dtype=dtype)
                entry.keys = mx.concatenate([entry.keys, zeros], axis=2)
                entry.values = mx.concatenate([entry.values, zeros], axis=2)
                mx.eval(entry.keys, entry.values)
                del zeros
            cap = int(entry.keys.shape[2])
            extent = self._extent(live, cap)
            offset_array = mx.array(offset, mx.int32)
            anchor = mx.array([[int(primary)]], mx.int32)
            why = self._class_proved([hidden, anchor, entry.keys, entry.values, offset_array, offset_array], extent, 256)
            if why is not None:
                return decline(f"draft attention class: {why}")
            identity = (self.bank._traced_graph_identity(key), cap, extent, tuple(paged))
            family = ("round", self.hidden_variant, self.draft_variant, self.order)
            site = self.site
            quiet = site.quiet_start(int(committed_count), family)
            if not site.plan(identity, quiet=quiet, family=family):
                # No live program and not this geometry's turn to be recorded:
                # the stock round (with its own native verify) serves it.
                return decline(f"site:{site.last_decline}")
            program = self.programs.get(identity)
            if program is None:
                program = self.programs[identity] = self._function(key, spec, fn, extent, paged)
            # What an undone round starts from again: every leaf the program
            # does not write in place (recurrent state, convolution tails and
            # offsets), held so none of them is written in place either.
            originals = {i: leaf for i, leaf in enumerate(leaves) if i not in banks}
            inputs = [hidden, anchor, entry.keys, entry.values, offset_array, *leaves]
            del leaves
            ticket = site.begin(identity, inputs, planned=True, extra_refs=1, quiet=quiet)
            try:
                outputs = ticket.outputs if ticket.native else program(*inputs)
            except Exception as exc:
                if not ticket.native:
                    ticket.abandon(f"exception:{type(exc).__name__}", repr(exc)[:200])
                raise
            committed = outputs[7:]
            # Commit first: every container holds the round's outputs before
            # anything is evaluated, so the inputs' last holder is the graph
            # and MLX writes the banks in place.
            entry.keys, entry.values = outputs[5], outputs[6]
            self.bank.round_commit(cache, committed, bucket)
            del inputs
            mx.eval(outputs)
            ticket.finish(outputs)
        native = ticket.native
        drafts = [int(t) for t in outputs[0].reshape(-1).tolist()]
        accepted = int(outputs[1].item())
        anchor_next = int(outputs[2].item())
        if self._must_undo(drafts, accepted, stop):
            # The stock round ends the answer at that token with its own
            # bookkeeping: put back what this round wrote and let it serve.
            self._undo(cache, committed, originals)
            self.stats["undone"] += 1
            self.seconds += time.perf_counter() - started
            return decline("accepted stop token")
        entry.offset = offset + 1 + accepted
        self.stats["rounds"] += 1
        self.stats["native" if native else "mlx"] += 1
        if not native:
            self.reasons[f"mlx:{ticket.reason or ticket.kind}"] += 1
        elapsed = time.perf_counter() - started
        self.seconds += elapsed
        return dict(drafts=drafts, accepted=accepted, anchor=anchor_next, hidden=outputs[3],
                    logits=outputs[4].reshape(1, -1), native=native, seconds=elapsed)

    @staticmethod
    def _must_undo(drafts: list[int], accepted: int, stop: Any) -> bool:
        """A kept draft that ends the answer: the stock round has its own bookkeeping for it."""

        return any(stop(t) for t in drafts[:accepted])

    def _undo(self, cache, committed, originals) -> None:
        """Back to the state the round started from.

        Every row the round wrote into a key or value bank (the verify's four
        at each attention layer's offset, the draft's at the history offset)
        lies at or past the committed length, which masks keep out of every
        read and the next write replaces; the banks stay as they are. The
        offsets, convolution tails and recurrent states were held, so none of
        them was written in place: they go back as they were. The draft
        history's offset is the host's and has not moved.
        """

        restored = [originals.get(i, leaf) for i, leaf in enumerate(committed)]
        self.bank.round_restore(cache, restored)

    def report(self) -> dict:
        try:
            native = self.site.report(since=self._site_base)
        except Exception as exc:  # a report never fails the request
            native = {"error": f"{type(exc).__name__}: {exc}"}
        rounds = int(self.stats["rounds"])
        return dict(rounds=rounds, native=int(self.stats["native"]), mlx=int(self.stats["mlx"]),
                    undone=int(self.stats["undone"]), seconds=round(self.seconds, 4),
                    ms_per_round=round(1000.0 * self.seconds / rounds, 3) if rounds else None,
                    declined=dict(self.reasons), programs=len(self.programs),
                    classes={str(k): v for k, v in self.classes.items()}, native_engine=native)
