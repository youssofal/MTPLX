"""Keep the projected draft window with the target checkpoint that produced it."""

from __future__ import annotations

import hashlib
import json
import logging
from contextlib import contextmanager
from pathlib import Path
import secrets

import mlx.core as mx

from mtplx.checkpoint_anchors import record_nbytes
from mtplx.engine.site import private_copy
from mtplx.session_bank import SavedDraftRows, SessionBank, token_prefix_hash
from ..fast.routes import capture_counts


_LOG = logging.getLogger(__name__)
MIN_DFLASH2_RESTORED_CTX = 64
_RING_KEY = "block_draft_ring"  # The bank's generation-final ring envelope.


@contextmanager
def measure_prefill(ctx, callback):
    """Observe cold span boundaries and actual warm chunk callbacks, including the final row."""
    from mtplx.generation import _PREFILL_BOUNDARY_HOOK, prefill_boundary_hook

    previous = _PREFILL_BOUNDARY_HOOK.get()
    steps = []
    seen = 0

    def record(width):
        # Only FastDecoder.forward_one can currently replay a whole Inkling prompt forward.
        replay = calls.get("engine.native.w1") == calls.get("decode.w1") == 1
        steps.append((width, replay and width == 1))

    def cold_boundary():
        nonlocal seen
        end = ctx.logical_len if ctx is not None else seen
        record(end - seen if end > seen else None)
        seen = end
        if previous is not None:
            previous()
        calls.clear()  # Peer work during a yield belongs to the other stream.

    def progress(event):
        if event.get("phase") == "chunk" and event.get("chunk_size"):
            record(int(event["chunk_size"]))
        elif event.get("phase") == "completed" and not event.get("cache_hit") and event.get("new_prefill_tokens"):
            record(1)  # Cold _prefill reads its final logit row separately.
        try:
            if callback is not None:
                callback(event)
        finally:
            calls.clear()

    with capture_counts() as calls, prefill_boundary_hook(cold_boundary):
        yield progress, steps


def record_prefill(stats, steps):
    """Report actual prompt replay independently of verified decode and individual Metal operations."""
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
        _LOG.warning("Inkling prefill replay served %d of %d forwards", hits, total)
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
                return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
        except OSError:
            _LOG.warning("Inkling draft weights unavailable for checkpoint identity")
    # Memory-only or synthetic loads cannot establish identity across a restart.
    return secrets.token_hex(32)


def _snapshot(ctx, producer, *, end=None):
    """Preserve physical row order so an exact hit does not change the attention reduction."""
    rows = ctx.stored if end is None else end - ctx.base_pos
    # Only an unwrapped prompt can be shortened by taking its first physical slots.
    if not 0 < rows <= ctx.stored or (ctx.stored == ctx.window and rows < ctx.stored):
        return None
    keys = SavedDraftRows(private_copy(k[:, :, :rows]) for k in ctx._keys)
    values = SavedDraftRows(private_copy(v[:, :, :rows]) for v in ctx._values)
    mx.async_eval(*keys, *values)
    return {
        "version": 1, "family": "inkling_dflash2", "producer_identity": producer,
        "start": ctx.base_pos, "end": ctx.base_pos + rows, "window": ctx.window,
        "write_idx": ctx.write_idx if rows == ctx.stored else rows, "keys": keys, "values": values,
    }


def _restore(ctx, producer, entry, pos: int, *, through: int | None = None) -> str:
    """The target bank has already checked the request, including image keys and scope."""
    if entry.snapshot_epoch != entry.prefix_len:
        return "epoch_mismatch"
    aux = entry.boundary_aux_state.get(pos)
    payload = aux.get(_RING_KEY) if isinstance(aux, dict) else None
    if not isinstance(payload, dict):
        return "missing_snapshot"
    if (payload.get("version") != 1 or payload.get("family") != "inkling_dflash2"
            or payload.get("producer_identity") != producer):
        return "producer_mismatch"
    start = payload.get("start")
    if (payload.get("window") != ctx.window or payload.get("end") != pos
            or type(start) is not int or not max(0, pos - ctx.window) <= start < pos):
        return "position_mismatch"
    if through is not None and not start < through < pos:
        return "missing_snapshot"
    write_idx = payload.get("write_idx")
    if (type(write_idx) is not int or not 0 <= write_idx < ctx.window
            or (pos - start < ctx.window and write_idx != pos - start)):
        return "cursor_mismatch"
    expected = entry.token_hash if pos == entry.prefix_len else token_prefix_hash(entry.token_ids[:pos])
    if payload.get("token_hash") != expected:
        return "prefix_mismatch"
    keys, values = payload.get("keys"), payload.get("values")
    shape = (1, ctx.num_kv_heads, pos - start, ctx.head_dim)
    for arrays in (keys, values):
        if not isinstance(arrays, (tuple, list)) or len(arrays) != ctx.num_layers:
            return "layer_mismatch"
        if any(not isinstance(a, mx.array) or a.shape != shape or a.dtype != ctx.dtype for a in arrays):
            return "layout_mismatch"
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
    return "restored"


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

    @property
    def prompt_planning_bank(self):
        return self.bank

    def __getattr__(self, name):
        return getattr(self.bank, name)

    def _resume(self, entry, pos):
        self.frozen = None
        if self.ctx.logical_len:
            self.ctx.reset()  # A previous near candidate could not supply its final logits.
        if self.length - pos >= self.ctx.window:
            reason = "suffix_covers_window"
        else:
            reason = _restore(self.ctx, self.producer, entry, pos)
            if reason == "missing_snapshot" and pos < entry.prefix_len:
                # Short chats can bank just the reply. Its causal rows belong
                # to this same validated entry, up to the actual target cursor.
                reason = _restore(self.ctx, self.producer, entry, entry.prefix_len, through=pos)
            elif reason == "restored" and pos == self.length:
                self.frozen = dict(entry.boundary_aux_state[pos][_RING_KEY])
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
        if self.frozen is None and self.ctx.logical_len == self.length:
            self.frozen = _snapshot(self.ctx, self.producer)

    def put(self, **kwargs):
        ids = kwargs["token_ids"]
        if len(ids) == self.length:
            self.freeze()
        if self.frozen is not None and len(ids) == self.length:
            digest = token_prefix_hash(ids)
            if self.frozen.setdefault("token_hash", digest) == digest:
                aux = dict(kwargs.get("boundary_aux_state") or {})
                aux[self.length] = {**aux.get(self.length, {}), _RING_KEY: self.frozen}
                kwargs["boundary_aux_state"] = aux
        entry = self.bank.put(**kwargs)
        self.receipt["saved"] = bool(
            entry and _RING_KEY in entry.boundary_aux_state.get(self.length, {})
        )
        return entry

    def _reply_needs_anchor(self, reply_len):
        # On a repeat, the final ring plus the new suffix supply at most window - reply_len rows.
        return self.ctx.window - reply_len < min(self.length, MIN_DFLASH2_RESTORED_CTX)

    def capture_reply_anchor(self, boundaries, max_tokens):
        """Plain chat below 512 tokens skips the lease. Pair its last existing target checkpoint."""
        if (not boundaries or self.receipt.get("saved") or self.length >= min(512, self.ctx.window)
                or self.ctx.logical_len != self.length or not self._reply_needs_anchor(max_tokens)):
            return
        end = max(int(r[0]) for r in boundaries)
        if not self.length - MIN_DFLASH2_RESTORED_CTX < end <= self.length:
            return  # The suffix alone would supply enough rows.
        budget = self.bank.checkpoint_budget_bytes
        if budget is not None:
            # Never displace an existing target checkpoint to add its draft rows.
            extra = self.ctx.nbytes * (end - self.ctx.base_pos) // self.ctx.window
            if sum(map(record_nbytes, boundaries)) + extra > budget:
                return
        self.prompt_anchor = _snapshot(self.ctx, self.producer, end=end)

    def final_snapshot(self, prompt_ids, vision_splice, tokens):
        if self.ctx.logical_len != self.length + len(tokens):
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
            anchor = self.prompt_anchor
            if anchor is not None and self._reply_needs_anchor(len(tokens)):
                digest = token_prefix_hash(ids[:anchor["end"]])
                snap["prompt_anchor"] = {**anchor, "token_hash": digest}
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
