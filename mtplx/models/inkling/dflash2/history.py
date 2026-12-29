"""Keep the projected draft window with the target checkpoint that produced it."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from contextlib import contextmanager
from pathlib import Path
import secrets

import mlx.core as mx

from mtplx.checkpoint_anchors import record_nbytes
from mtplx.engine.site import private_copy
from mtplx.session_bank import SavedDraftRows, SessionBank, token_prefix_hash
from ..attention import attention_route_counts
from ..fast import prompt_experts
from ..fast.routes import capture_counts


_LOG = logging.getLogger(__name__)
MIN_DFLASH2_RESTORED_CTX = 64
_RING_KEY = "block_draft_ring"  # The bank's generation-final ring envelope.


#: Why a prompt kernel leaves a piece to the library by its own rule: too few rows for it, a chip or a type it was not
#: made for, a product whose last bits would differ, a form that is off. Any other reason is a fallback.
_BY_RULE = frozenset((
    "rows", "short_prompt", "single_matrix", "single_pass", "no_merge", "keep", "dtype", "stream_dtype",
    "no_tensor_units", "differs", "disabled", "forced_stock",
))
_LEFT = re.compile(r"\.(?:mlx|stock|library)\.(.+)")


def _prompt_kernels() -> tuple[int, int]:
    """In this process so far: pieces of prompt steps our kernels served, and pieces that fell back to the library."""
    ours = fallbacks = 0
    for name, n in (*attention_route_counts().items(), *prompt_experts.counts().items()):
        left = _LEFT.search(name)
        if left is None:
            ours += n
        elif left[1] not in _BY_RULE:
            fallbacks += n
    return ours, fallbacks


@contextmanager
def measure_prefill(ctx, callback):
    """Observe cold span boundaries and actual warm chunk callbacks, including the final row.

    A step counts as native as the other models' do: our kernels served it and no piece fell back. The final row is a
    recorded program and counts when the engine replayed it."""
    from mtplx.generation import _PREFILL_BOUNDARY_HOOK, prefill_boundary_hook

    previous = _PREFILL_BOUNDARY_HOOK.get()
    steps = []
    seen = 0
    before = _prompt_kernels()

    def record(width):
        ours, fallbacks = (now - then for now, then in zip(_prompt_kernels(), before))
        replay = calls.get("engine.native.w1") == calls.get("decode.w1") == 1
        steps.append((width, (replay and width == 1) or (ours > 0 and not fallbacks)))

    def start():  # Peer work during a yield belongs to the other stream.
        nonlocal before
        calls.clear()
        before = _prompt_kernels()

    def cold_boundary():
        nonlocal seen
        end = ctx.logical_len if ctx is not None else seen
        record(end - seen if end > seen else None)
        seen = end
        if previous is not None:
            previous()
        start()

    def progress(event):
        if event.get("phase") == "chunk" and event.get("chunk_size"):
            record(int(event["chunk_size"]))
        elif event.get("phase") == "completed" and not event.get("cache_hit") and event.get("new_prefill_tokens"):
            record(1)  # Cold _prefill reads its final logit row separately.
        try:
            if callback is not None:
                callback(event)
        finally:
            start()

    with capture_counts() as calls, prefill_boundary_hook(cold_boundary):
        yield progress, steps


def record_prefill(stats, steps):
    """Report the prompt's steps apart from the rounds that write the answer."""
    from mtplx.generation import _record_process_prefill_steps

    if not steps:
        return
    rows, native = zip(*steps)
    total, hits = len(steps), sum(native)
    stats.prefill_forwards = {"native": list(native)}
    if None not in rows:
        stats.prefill_forwards["rows"] = list(rows)
    stats.prefill_total_steps = total
    stats.prefill_native_steps = hits
    stats.prefill_native_pct = round(100 * hits / total, 4)
    _record_process_prefill_steps(hits, total)
    if hits < total:
        declines = stats.decline_counters
        declines["inkling_prefill_non_native"] = total - hits
        stats.top_decline_reason = max(declines, key=declines.get)
        _LOG.warning("Inkling's prompt kernels served %d of %d steps", hits, total)
    stats.v3_runtime_receipt.update(
        prefill_total_steps=total, prefill_native_steps=hits, prefill_native_pct=stats.prefill_native_pct,
        decline_counters=dict(stats.decline_counters), top_decline_reason=stats.top_decline_reason,
    )


def producer_identity(rt) -> str:
    """Bind persisted rows to this target recipe, draft shards and projection geometry."""
    bridge = rt.dflash2
    status = getattr(rt, "dflash2_status", {})
    pack = getattr(getattr(rt, "kernel_proofs", None), "identity", None)
    source = status.get("source_dir")
    if source and pack:
        try:
            root = Path(source).resolve()
            shards = []
            for path in sorted(root.glob("*.safetensors")):
                st = path.stat()
                shards.append((path.name, st.st_ino, st.st_size, st.st_ctime_ns))
            if shards:
                recipe = rt.model.proof_pack(str(mx.default_device()))[1]
                fields = [pack, recipe, str(root), shards, status.get("quant_bits"),
                          bridge.capture_ids, str(bridge.drafter.cfg)]
                plan = getattr(getattr(rt, "model", None), "_mtplx_decensor_plan", None) or getattr(
                    rt, "decensor_plan", None
                )
                digest = str(getattr(plan, "digest", "") or "") if plan is not None and getattr(plan, "active", False) else ""
                if digest:
                    fields.append({"decensor": digest})
                return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
        except OSError:
            _LOG.warning("Inkling draft weights unavailable for checkpoint identity")
    # Memory-only or synthetic loads cannot establish identity across a restart.
    return secrets.token_hex(32)


def _is_saved_ring(ring) -> bool:
    return (isinstance(ring, dict)
            and isinstance(ring.get("keys"), SavedDraftRows)
            and isinstance(ring.get("values"), SavedDraftRows))


def _share_ring(ring):
    """Return a shallow dict copy with fresh immutable array views sharing storage."""
    return {**ring, "keys": SavedDraftRows.view(ring["keys"]), "values": SavedDraftRows.view(ring["values"])}


def _ring_nbytes(ring) -> int:
    return sum(int(a.nbytes) for a in (*ring["keys"], *ring["values"]))


def _slice_ring(keys, values, stored, window, write_idx, rows):
    """Extract the first ``rows`` logical rows, preserving physical layout when full."""
    if rows == stored:
        if isinstance(keys, SavedDraftRows) and isinstance(values, SavedDraftRows):
            return SavedDraftRows.view(keys), SavedDraftRows.view(values), write_idx
        out_k = SavedDraftRows(private_copy(k[:, :, :rows]) for k in keys)
        out_v = SavedDraftRows(private_copy(v[:, :, :rows]) for v in values)
        mx.async_eval(*out_k, *out_v)
        return out_k, out_v, write_idx
    first = write_idx if stored == window else 0
    stop = first + rows
    if stop <= window:
        out_k = SavedDraftRows(private_copy(k[:, :, first:stop]) for k in keys)
        out_v = SavedDraftRows(private_copy(v[:, :, first:stop]) for v in values)
    else:
        tail = stop - window
        out_k = SavedDraftRows(mx.concatenate([k[:, :, first:], k[:, :, :tail]], axis=2) for k in keys)
        out_v = SavedDraftRows(mx.concatenate([v[:, :, first:], v[:, :, :tail]], axis=2) for v in values)
    mx.async_eval(*out_k, *out_v)
    return out_k, out_v, rows


def _snapshot(ctx, producer, *, end=None):
    """Preserve physical row order when full, or chronological rows up to ``end``."""
    rows = ctx.stored if end is None else end - ctx.base_pos
    if not 0 < rows <= ctx.stored:
        return None
    keys, values, write_idx = _slice_ring(
        ctx._keys, ctx._values, ctx.stored, ctx.window, ctx.write_idx, rows,
    )
    return {
        "version": 1, "family": "inkling_dflash2", "producer_identity": producer,
        "start": ctx.base_pos, "end": ctx.base_pos + rows, "window": ctx.window,
        "write_idx": write_idx, "keys": keys, "values": values,
    }


def _shorten_ring(ring, end):
    """Build a shorter chronological prefix ring from an already-frozen prompt ring."""
    start, stored, window = ring["start"], ring["end"] - ring["start"], ring["window"]
    rows = end - start
    if not 0 < rows <= stored:
        return None
    keys, values, write_idx = _slice_ring(
        ring["keys"], ring["values"], stored, window, ring["write_idx"], rows,
    )
    out = {**ring, "end": start + rows, "write_idx": write_idx, "keys": keys, "values": values}
    if rows < stored:
        out.pop("token_hash", None)
    return out


def _validate_payload(ctx, producer, entry, pos: int, *, through: int | None = None):
    """Validate a stored ring payload against the target entry and draft geometry."""
    if entry.snapshot_epoch != entry.prefix_len:
        return None, "epoch_mismatch"
    aux = entry.boundary_aux_state.get(pos)
    payload = aux.get(_RING_KEY) if isinstance(aux, dict) else None
    if not isinstance(payload, dict):
        return None, "missing_snapshot"
    if (payload.get("version") != 1 or payload.get("family") != "inkling_dflash2"
            or payload.get("producer_identity") != producer):
        return None, "producer_mismatch"
    if pos > entry.prefix_len:
        return None, "position_mismatch"
    start = payload.get("start")
    if (payload.get("window") != ctx.window or payload.get("end") != pos
            or type(start) is not int or not max(0, pos - ctx.window) <= start < pos):
        return None, "position_mismatch"
    if through is not None and not start < through < pos:
        return None, "missing_snapshot"
    write_idx = payload.get("write_idx")
    if (type(write_idx) is not int or not 0 <= write_idx < ctx.window
            or (pos - start < ctx.window and write_idx != pos - start)):
        return None, "cursor_mismatch"
    expected = entry.token_hash if pos == entry.prefix_len else token_prefix_hash(entry.token_ids[:pos])
    if payload.get("token_hash") != expected:
        return None, "prefix_mismatch"
    keys, values = payload.get("keys"), payload.get("values")
    shape = (1, ctx.num_kv_heads, pos - start, ctx.head_dim)
    for arrays in (keys, values):
        if not isinstance(arrays, (tuple, list)) or len(arrays) != ctx.num_layers:
            return None, "layer_mismatch"
        if any(not isinstance(a, mx.array) or a.shape != shape or a.dtype != ctx.dtype for a in arrays):
            return None, "layout_mismatch"
    return payload, None


def _restore(ctx, producer, entry, pos: int, *, through: int | None = None):
    """The target bank has already checked the request, including image keys and scope."""
    payload, err = _validate_payload(ctx, producer, entry, pos, through=through)
    if err is not None:
        return err, None
    start, write_idx = payload["start"], payload["write_idx"]
    keys, values = payload["keys"], payload["values"]
    ctx.advance_empty(start)
    pairs = list(zip(keys, values))
    if through is not None:
        # A shorter prefix must start at slot zero. Read the saved ring in
        # chronological order, stopping before any unshared reply rows.
        first = write_idx if pos - start == ctx.window else 0
        stop = first + (through - start)
        for lo, hi in ((first, min(stop, ctx.window)), (0, stop - ctx.window)):
            if hi > lo:
                ctx.append([(k[:, :, lo:hi], v[:, :, lo:hi]) for k, v in pairs], record_undo=False)
    else:
        # A full append replaces the private buffers. Keep its original physical order.
        if pos - start == ctx.window:
            pairs = [(private_copy(k), private_copy(v)) for k, v in pairs]
        ctx.append(pairs, record_undo=False)
        ctx.write_idx = write_idx
    mx.async_eval(*ctx._keys, *ctx._values)
    return "restored", payload


class DraftPromptBank:
    """Request-local view of the bank. Observe only the *successful* restore, before
    the first suffix forward, and supply the ring to the existing RAM/SSD byte budget.
    No second prefix lookup, global hooks, or side cache of unaccounted buffers.
    """

    def __init__(self, bank, ctx, producer, length, receipt):
        self.bank, self.ctx, self.producer = bank, ctx, producer
        self.length, self.receipt = length, receipt
        self.frozen = None
        self.prompt_anchor = None
        self.inherited_anchors = {}
        self.saved_prompt_boundaries = None
        self._reply_boundaries = None
        self._deferred_anchor_end = None

    @property
    def prompt_planning_bank(self):
        return self.bank

    def __getattr__(self, name):
        return getattr(self.bank, name)

    def _min_rows(self, pos: int) -> int:
        return min(pos, self.ctx.window, MIN_DFLASH2_RESTORED_CTX)

    def _ctx_ready(self, end=None) -> bool:
        if (self.receipt.get("decline") or self.ctx.logical_len != self.length
                or self.ctx.stored < self._min_rows(self.length)):
            return False
        rows = self.ctx.stored if end is None else end - self.ctx.base_pos
        return 0 < rows <= self.ctx.stored

    def _usable_frozen(self) -> bool:
        ring = self.frozen
        return (
            not self.receipt.get("decline")
            and _is_saved_ring(ring)
            and ring.get("producer_identity") == self.producer
            and ring.get("window") == self.ctx.window
            and ring.get("end") == self.length
            and ring["end"] - ring["start"] >= self._min_rows(self.length)
        )

    def _resume(self, entry, pos):
        self.frozen = None
        self.inherited_anchors.clear()
        if self.ctx.logical_len:
            self.ctx.reset()  # A previous near candidate could not supply its final logits.
        checked = None
        if self.length - pos >= self.ctx.window:
            reason = "suffix_covers_window"
        else:
            checked = pos
            reason, payload = _restore(self.ctx, self.producer, entry, pos)
            if reason == "missing_snapshot" and pos < entry.prefix_len:
                # Short chats can bank just the reply. Its causal rows belong
                # to this same validated entry, up to the actual target cursor.
                reason, _ = _restore(self.ctx, self.producer, entry, entry.prefix_len, through=pos)
            elif reason == "restored" and _is_saved_ring(payload) and self.ctx.stored >= self._min_rows(pos):
                if pos == self.length:
                    self.frozen = _share_ring(payload)
                elif 0 < pos < self.length:
                    self.inherited_anchors[pos] = _share_ring(payload)
        # Carry validated earlier prompt-prefix rings from this same donor without copying.
        for p in getattr(entry, "boundary_aux_state", None) or ():
            if type(p) is not int or not 0 < p < self.length or p > pos or p == checked:
                continue
            payload, err = _validate_payload(self.ctx, self.producer, entry, p)
            if err is None and _is_saved_ring(payload) and payload["end"] - payload["start"] >= self._min_rows(p):
                self.inherited_anchors[p] = _share_ring(payload)
        self.receipt.update(restore=reason, restored_rows=self.ctx.stored, restored_at=pos,
                            restored_bytes=self.ctx.nbytes * self.ctx.stored // self.ctx.window)

    def restore(self, *args, require_mtp_history=None, **kwargs):
        result = self.bank.restore(*args, require_mtp_history=require_mtp_history, **kwargs)
        if result is not None:
            self._resume(result.entry, result.entry.prefix_len)
        return result

    def restore_entry_prefix_cache(self, rt, entry, matched, *, session_id=None, served_out=None, **kwargs):
        served = {} if served_out is None else served_out
        result = self.bank.restore_entry_prefix_cache(
            rt, entry, matched, session_id=session_id, served_out=served, **kwargs
        )
        if result is not None:
            self._resume(entry, served["cache_offset"])
        return result

    def freeze(self):
        """A deferred batch lease can be published after several rounds or cancellation."""
        if self.frozen is None and self._ctx_ready():
            self.frozen = _snapshot(self.ctx, self.producer)

    def put(self, **kwargs):
        ids = kwargs["token_ids"]
        wrote_prompt_ring = False
        if len(ids) == self.length:
            self.freeze()
            aux = dict(kwargs.get("boundary_aux_state") or {})
            changed = False
            if self._usable_frozen():
                digest = token_prefix_hash(ids)
                if self.frozen.setdefault("token_hash", digest) == digest:
                    aux[self.length] = {**aux.get(self.length, {}), _RING_KEY: self.frozen}
                    wrote_prompt_ring = changed = True
            if self.inherited_anchors:
                positions = {int(r[0]) for r in (kwargs.get("gdn_boundaries") or ())}
                for p, ring in self.inherited_anchors.items():
                    if (p in positions and _RING_KEY not in aux.get(p, {})
                            and ring.get("token_hash") == token_prefix_hash(ids[:p])):
                        aux[p] = {**aux.get(p, {}), _RING_KEY: _share_ring(ring)}
                        changed = True
            if changed:
                kwargs["boundary_aux_state"] = aux
        entry = self.bank.put(**kwargs)
        self.receipt["saved"] = bool(
            wrote_prompt_ring and entry and _RING_KEY in entry.boundary_aux_state.get(self.length, {})
        )
        if (entry is not None and len(ids) == self.length and self.receipt["saved"]
                and any(int(r[0]) == self.length for r in (entry.gdn_boundaries or ()))):
            self.saved_prompt_boundaries = tuple(entry.gdn_boundaries)
        return entry

    def reply_prompt_boundaries(self, boundaries):
        return self.saved_prompt_boundaries if self.saved_prompt_boundaries is not None else tuple(boundaries or ())

    def _reply_needs_anchor(self, reply_len):
        if reply_len is None:
            return True
        # On a repeat, the final ring plus the new suffix supply at most window - reply_len rows.
        return self.ctx.window - reply_len < min(self.length, MIN_DFLASH2_RESTORED_CTX)

    def capture_reply_anchor(self, boundaries, max_tokens, *, allow_copy=True):
        """Pair the prompt's surviving target checkpoint with its projected draft rows."""
        if not self._ctx_ready():
            return
        effective = self.reply_prompt_boundaries(boundaries)
        self._reply_boundaries = effective
        if not effective or not self._reply_needs_anchor(max_tokens):
            return
        end = max(int(r[0]) for r in effective)
        if not (self.length - MIN_DFLASH2_RESTORED_CTX < end <= self.length and self._ctx_ready(end=end)):
            return  # The suffix alone would supply enough rows.
        existing = (
            self.frozen if end == self.length and self._usable_frozen()
            else self.inherited_anchors.get(end)
        )
        budget = self.bank.checkpoint_budget_bytes
        if budget is not None:
            # Never displace an existing target checkpoint to add its draft rows.
            extra = (
                _ring_nbytes(existing) if existing is not None
                else self.ctx.nbytes * (end - self.ctx.base_pos) // self.ctx.window
            )
            if sum(map(record_nbytes, effective)) + extra > budget:
                return
        if existing is not None:
            self.prompt_anchor = _share_ring(existing)
        elif not allow_copy:
            return
        elif self._usable_frozen() and self.saved_prompt_boundaries is None:
            # Deferred prompt commit already froze self.length; avoid a second copy until flush decides.
            self._deferred_anchor_end = end
        else:
            self.prompt_anchor = _snapshot(self.ctx, self.producer, end=end)

    def _populate_reply_anchors(self, snap, reply_len, *, ids=None):
        if self._reply_boundaries is None:
            return
        boundaries = self.saved_prompt_boundaries if self.saved_prompt_boundaries is not None else self._reply_boundaries
        old_primary = snap.pop("prompt_anchor", None)
        snap.pop("prompt_anchors", None)
        if not boundaries:
            return
        positions = {int(r[0]) for r in boundaries}
        budget = self.bank.checkpoint_budget_bytes
        rem = None if budget is None else budget - sum(map(record_nbytes, boundaries))
        primary = None

        def _try_primary(cand):
            nonlocal primary, rem
            if not _is_saved_ring(cand):
                return
            end = cand.get("end")
            if end not in positions:
                return
            size = _ring_nbytes(cand)
            if rem is not None and size > rem:
                return
            digest = token_prefix_hash(ids[:end]) if ids is not None else cand.get("token_hash")
            if digest is None or cand.get("token_hash", digest) != digest:
                return
            primary = {**_share_ring(cand), "token_hash": digest}
            if rem is not None:
                rem -= size

        if self._reply_needs_anchor(reply_len):
            # Prioritize the verified frozen full prompt whenever saved target boundaries include it.
            if self.length in positions and self._usable_frozen():
                _try_primary(self.frozen)
            if primary is None:
                cand = self.prompt_anchor
                if cand is None and ids is None and isinstance(old_primary, dict):
                    cand = old_primary
                elif cand is None and self._deferred_anchor_end in positions and self._usable_frozen():
                    full_rows = self.frozen["end"] - self.frozen["start"]
                    rows = self._deferred_anchor_end - self.frozen["start"]
                    if 0 < rows <= full_rows and (rem is None or _ring_nbytes(self.frozen) * rows // full_rows <= rem):
                        cand = _shorten_ring(self.frozen, self._deferred_anchor_end)
                elif cand is not None and ids is None and "token_hash" not in cand:
                    cand = old_primary if isinstance(old_primary, dict) and old_primary.get("end") == cand.get("end") else None
                _try_primary(cand)
            if primary is not None:
                snap["prompt_anchor"] = primary

        if self.inherited_anchors:
            primary_end = primary["end"] if primary is not None else None
            base = snap["start"]
            extras = []
            for p in sorted(self.inherited_anchors, reverse=True):
                if p == primary_end or p not in positions:
                    continue
                if p - base >= self._min_rows(p):
                    continue
                inherited = self.inherited_anchors[p]
                digest = token_prefix_hash(ids[:p]) if ids is not None else inherited.get("token_hash")
                if digest is None or inherited.get("token_hash") != digest:
                    continue
                size = _ring_nbytes(inherited)
                if rem is not None and size > rem:
                    continue
                if rem is not None:
                    rem -= size
                extras.append(_share_ring(inherited))
            if extras:
                snap["prompt_anchors"] = extras

    def refresh_reply_anchor(self, snap, reply_len):
        """Align an already-built reply ring after a deferred prompt commit publishes self.length."""
        if isinstance(snap, dict) and self.saved_prompt_boundaries is not None:
            self._populate_reply_anchors(snap, reply_len)

    def final_snapshot(self, prompt_ids, vision_splice, tokens):
        end = self.length + len(tokens)
        if (self.receipt.get("decline") or self.ctx.logical_len != end
                or self.ctx.stored < self._min_rows(end)):
            return None
        ids = prompt_ids
        if vision_splice is not None:
            from mtplx.vision.splice import vision_bank_key_ids

            ids = vision_bank_key_ids(prompt_ids, vision_splice)
            if ids is None:
                return None
        snap = _snapshot(self.ctx, self.producer)
        if snap is not None:
            snap["token_hash"] = token_prefix_hash([*ids, *tokens])
            self._populate_reply_anchors(snap, len(tokens), ids=ids)
            self.receipt["reply_rows"] = self.ctx.stored
        return snap


def prompt_bank(rt, bank, ctx, length, receipt):
    if ctx is None or not isinstance(bank, SessionBank):
        return bank
    bridge = rt.dflash2
    if not hasattr(bridge, "history_identity"):
        bridge.history_identity = producer_identity(rt)
    return DraftPromptBank(bank, ctx, bridge.history_identity, length, receipt)


def finish_prefill(rt, ctx, hidden, length, restored, suffix, receipt):
    """One guard for the stream hub, blocking generation and independent batch slots."""
    if ctx is None:
        return None
    total = max(length, restored + suffix)
    projected = bool(ctx.stored)
    if not projected and hidden is not None and hidden.ndim >= 2:
        n_taps = len(rt.dflash2.capture_ids)
        width = int(rt.model.config["hidden_size"])
        if int(hidden.shape[-1]) == n_taps * width:
            h = hidden.reshape(1, -1, n_taps * width)[:, -length:]
            start = total - int(h.shape[1])
            if start >= ctx.logical_len:
                ctx.advance_empty(start)
                rt.dflash2.observe_committed(mx.split(h, n_taps, axis=-1), ctx,
                                             first_pos=start, record_undo=False)
    minimum = min(total, ctx.window, MIN_DFLASH2_RESTORED_CTX)
    missing = int(getattr(ctx, "missing_window_rows", 0))
    # A cached final hidden row can seed a short legacy hit. A projected
    # snapshot must cover the required rows even on a short exact restore.
    check_minimum = missing > 0 or (
        restored > 0 and (projected or suffix > 0 or total >= MIN_DFLASH2_RESTORED_CTX)
    )
    decline = None
    if not ctx.stored:
        decline = "missing_taps"
    elif ctx.logical_len != total:
        decline = "offset_mismatch"
    elif check_minimum and ctx.stored < minimum:
        decline = "insufficient_rows"
    if not restored:
        receipt.update(restore="cold", restored_rows=0, restored_at=0)
    receipt.setdefault("restore", "missing_snapshot")
    receipt.setdefault("restored_rows", 0)
    missing = max(0, min(total, ctx.window) - ctx.stored)
    receipt.update(required=minimum, stored=ctx.stored, offset=ctx.logical_len,
                   missing=missing, first_missing=max(0, total - ctx.window) if missing else None,
                   window=ctx.window, requested="dflash2")
    if decline and rt.drafter is not None:
        receipt.update(actual="dspark", decline=decline)
        _LOG.warning("Inkling DFlash2 prefill declined: %s", receipt)
        return None
    if decline == "offset_mismatch":
        ctx.reset()
    if not ctx.stored:
        ctx.advance_empty(total)
    receipt["actual"] = "dflash2"
    return ctx
