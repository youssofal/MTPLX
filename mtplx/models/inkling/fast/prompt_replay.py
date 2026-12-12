"""Whole target prompt forwards with dynamic history and the prompt's original math.

Record on read-only inputs. Even recording calls serve the original forward. At
verification the engine compares the replay with that same forward, including
every physical cache row and convolution tail. Only live tickets install state.
The two draft observers consume the resulting taps once, outside this site.
"""

from __future__ import annotations

from functools import lru_cache
import os
import weakref

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, KVCache

from mtplx.engine import sites
from ..attention import stock_attention
from ..cache import WindowCache
from ..head import fits_route
from ..launch_limits import GroupRefused
from . import engine_site, prompt_flash, prompt_route
from .routes import count
from .state import BANK_STEP

# Short restored appends and terminal spans. Wider prompts keep their visit
# handovers. Bound both the programs and the extra out-of-place global banks.
MIN_ROWS = 16
MAX_ROWS = 160
MAX_BANK = 2 * BANK_STEP


def _site(rt):
    site = getattr(rt, "_inkling_prompt_site", None)
    if site is None:
        site = sites.site_for(
            rt, "_inkling_prompt_site", "inkling.prompt", weights=engine_site._weights,
            pin_operands=True, fence_strided=False, split=256,
            program_limit=8, program_bytes=128 << 20,
        )
        site.pin_before_each_recording(engine_site.weight_tables)
        owner = weakref.ref(rt)
        site.pin_before_each_recording(lambda: [layer._rel_basis_t for layer in owner().model.layers])
    return site


def _bank_attention(query, keys, values, profiles, sink, offset):
    """Short prompts use stock SDPA. Keep the sink at its original column.
    Even a masked NaN in unused storage can poison the value product.
    """
    rows, capacity = query.shape[2], keys.shape[2]
    columns = mx.arange(capacity + 1, dtype=mx.int32)
    end = offset + rows
    valid = (columns < end)[None, None, :, None]

    def padded(bank):
        tail = mx.zeros((*bank.shape[:2], 1, bank.shape[-1]), bank.dtype)
        return mx.where(valid, mx.concatenate([bank, tail], axis=2), mx.array(0, bank.dtype))

    distance = offset + mx.arange(rows, dtype=mx.int32)[:, None] - columns
    extent = profiles.shape[-1]
    bias = mx.take_along_axis(profiles.transpose(0, 2, 1, 3),
                              mx.clip(distance, 0, extent - 1)[None, None], axis=-1)
    bias = mx.where(distance >= extent, mx.array(0, profiles.dtype), bias)
    bias = mx.where(distance < 0, mx.array(-float("inf"), profiles.dtype), bias)
    bias = mx.where(columns == end, sink.transpose(0, 2, 1)[..., None], bias)
    return mx.fast.scaled_dot_product_attention(
        query, padded(keys), padded(values), scale=query.shape[-1] ** -0.5, mask=bias
    )


@lru_cache(maxsize=34)
def _padding_proven(rows, dtype):
    """Some SDPA reductions depend on key count. Bind exact lengths unless both
    aligned and partial final tiles match on this device, before the full model check.
    """
    if mx.default_device() != mx.gpu:
        return False
    seeds = iter(mx.random.split(mx.random.key(2718), 5))

    def sample(*shape):
        return mx.random.normal(shape, key=next(seeds)).astype(dtype)

    q = sample(1, 24, rows, 128)
    k, v = sample(1, 8, BANK_STEP, 128), sample(1, 8, BANK_STEP, 128)
    profiles, sink = sample(1, rows, 24, 1024), sample(1, rows, 24)
    for end in (1024 + rows, 2047, 2048, 3091, BANK_STEP - 1):
        ref = stock_attention(q, k[:, :, :end], v[:, :, :end], profiles, sink, 0)
        got = _bank_attention(q, k, v, profiles, sink, mx.array(end - rows, mx.int32))
        if not mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item():
            return False
    return True


class _PromptKV:
    """A private visit. The input banks remain owned by the live cache."""

    def __init__(self, kv, pos, order, sizes, fixed_end):
        self.keys, self.values = kv.keys, kv.values
        self.offset, self.order, self.sizes = pos, order, sizes
        self.fixed_end = fixed_end

    def prompt_attention(self, layer, q, k, v, rel, sink, gate):
        window = layer.cfg["sliding_window_size"] if layer.sliding else 0
        if window:
            self.keys = mx.concatenate([mx.take(self.keys, self.order, axis=2), k], axis=2)
            self.values = mx.concatenate([mx.take(self.values, self.order, axis=2), v], axis=2)
        else:
            start = self.offset.reshape(1)
            self.keys = mx.slice_update(self.keys, k, start, axes=(2,))
            self.values = mx.slice_update(self.values, v, start, axes=(2,))
        if q.shape[2] > 32:
            # Reuse the exact single-pass kernel, including its fused gate.
            if prompt_flash.decline_mpp_stage(q, k, v, rel, layer._rel_basis_t, sink, window, gate=gate):
                raise ValueError("Unsupported prompt attention geometry")
            return None, prompt_flash.flash_attention_mpp(
                q, self.keys, self.values, rel, layer._rel_basis_t, sink, window,
                gate=gate, sizes=None if window else self.sizes,
            )
        profiles = rel @ layer.rel_basis.astype(rel.dtype)
        if window or self.fixed_end:
            end = None if window else self.fixed_end
            return stock_attention(q, self.keys[:, :, :end], self.values[:, :, :end], profiles, sink, window), None
        return _bank_attention(q, self.keys, self.values, profiles, sink, self.offset), None


def _state(cache):
    return [a for kv, conv in zip(cache[::2], cache[1::2], strict=True)
            for a in (kv.keys, kv.values, *conv.cache)]


def outputs(logits, features, cache):
    return ([] if logits is None else [logits]) + list(features) + _state(cache)


def _layout(model, cache, rows):
    """Require one full shared window cursor and already-sized, aligned banks."""
    if len(cache) != 2 * len(model.visit_order) or not cache:
        return None
    window = model.config["sliding_window_size"]
    dtype = model.embed_tokens.weight.dtype
    heads, dim = model.config["num_key_value_heads"], model.config["head_dim"]
    position = cache[0].offset
    if not isinstance(position, int) or position < window:
        return None
    ring = capacity = None
    for visit, index in enumerate(model.visit_order):
        kv, conv = cache[2 * visit:2 * visit + 2]
        sliding = model.layers[index].sliding
        if (type(kv) is not (WindowCache if sliding else KVCache) or kv.offset != position
                or kv.keys is None or kv.values is None or kv.keys.shape != kv.values.shape
                or kv.keys.ndim != 4 or kv.keys.shape[:2] != (1, heads) or kv.keys.shape[3] != dim
                or kv.keys.dtype != dtype or kv.values.dtype != dtype
                or not isinstance(conv, ArraysCache) or getattr(conv, "lengths", None) is not None
                or len(conv.cache) != 4 or any(t is None for t in conv.cache)):
            return None
        held = kv.keys.shape[2]
        if sliding:
            if (kv.keep or kv.max_size != window or not window <= held <= position or not 1 <= kv._idx <= held
                    or (held > window and kv._idx != held)
                    or (ring is not None and ring != (held, kv._idx))):
                return None
            ring = held, kv._idx
        else:
            if (not position + rows <= held <= MAX_BANK or held % BANK_STEP
                    or (capacity is not None and capacity != held)):
                return None
            capacity = held
    if ring is None or capacity is None or (rows <= 32 and capacity > BANK_STEP):
        return None
    return position, ring, capacity


def _record(model, ids, cache, embeddings, captures, emit_logits, pos, order, sizes, fixed_end):
    private = []
    for kv, conv in zip(cache[::2], cache[1::2], strict=True):
        tails = ArraysCache(4)
        tails.cache = list(conv.cache)
        private.extend((_PromptKV(kv, pos, order, sizes, fixed_end), tails))
    hidden, features = model.forward(ids, private, embeddings, captures)
    return outputs(model.head(hidden[:, -1:]) if emit_logits else None, features, private)


def install(outputs, cache, rows, captures, emit_logits):
    n_logits = int(emit_logits)
    start = n_logits + len(captures)
    if len(outputs) != start + 3 * len(cache):
        raise ValueError("Incomplete Inkling prompt replay")
    features = outputs[n_logits:start]
    for kv, conv in zip(cache[::2], cache[1::2], strict=True):
        kv.keys, kv.values, *conv.cache = outputs[start:start + 6]
        kv.offset += rows
        if isinstance(kv, WindowCache):
            kv._idx = kv.keys.shape[2]
        start += 6
    return (outputs[0] if emit_logits else None), features


def begin(rt, ids, cache, embeddings, captures, emit_logits):
    """Return a live or checking ticket. Recordings never supply served outputs."""
    rows = ids.shape[1]
    dtype = rt.model.embed_tokens.weight.dtype
    cfg = rt.model.config
    if (dtype not in (mx.bfloat16, mx.float16) or not prompt_flash.mpp_available()
            or (cfg["num_key_value_heads"], cfg["head_dim"], cfg["sliding_window_size"]) != (8, 128, 1024)
            or any(layer.q_scale.shape != (24, 128) or layer.rel_basis.shape[-1] != 1024
                   for layer in rt.model.layers)
            or os.environ.get("MTPLX_INKLING_ATTENTION", "stock") != "stock"
            or not fits_route(2 * prompt_route.forward_bytes(rows, MAX_BANK, flash=rows > 32))
            or (embeddings is not None and (
                embeddings.dtype != dtype or embeddings.shape != (1, rows, rt.model.config["hidden_size"])))):
        return None
    layout = _layout(rt.model, cache, rows)
    if layout is None:
        return None
    position, (held, cursor), capacity = layout
    if rows > 32 and (not prompt_flash.runs_here() or prompt_flash.mpp_outer_pass_keys()
                      or prompt_flash.short_prompt(position + rows)
                      or any(layer._rel_basis_t is None or layer._rel_basis_src is not layer.rel_basis
                             for layer in rt.model.layers)):
        return None
    return _begin(_site(rt), rt.model, ids, cache, embeddings, captures, emit_logits,
                  position, held, cursor, capacity)


def _begin(site, model, ids, cache, embeddings, captures, emit_logits, position, held, cursor, capacity):
    rows = ids.shape[1]
    fixed_end = None
    if rows <= 32 and not _padding_proven(rows, model.embed_tokens.weight.dtype):
        fixed_end = position + rows
    geometry = (rows, embeddings is not None, tuple(captures), emit_logits, held, capacity, fixed_end)
    if not site.plan(geometry, family=geometry[:4]):
        count(f"prefill.mlx.{site.last_decline}")
        return None
    keep = model.config["sliding_window_size"] - 1
    pos = mx.array(position, mx.int32)
    order = (mx.arange(keep, dtype=mx.int32) + (held + cursor - keep)) % held
    sizes = mx.array([rows, position + rows], mx.int32)
    source = ids if embeddings is None else embeddings
    inputs = [source, pos, order, sizes, *_state(cache)]
    ticket = site.begin(geometry, inputs, planned=True, root_nonbanks=True)
    if ticket.native:
        return ticket
    count(f"prefill.mlx.{ticket.reason or ticket.kind}")
    if ticket.kind == "record":
        try:
            outputs = _record(model, ids, cache, embeddings, captures, emit_logits, pos, order, sizes, fixed_end)
        except BaseException as exc:
            ticket.abandon("prompt_record", repr(exc))
            if isinstance(exc, (GroupRefused, ValueError)):
                count("prefill.mlx.record_declined")
                return None
            raise
        ticket.finish(outputs)
    return ticket if ticket.kind in ("verify", "shadow") else None
