"""Fixed-shape Qwen4 MTP graphs. Python runs here only when tracing a new shape."""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache

from ..attention_context import attention_phase
from ..compile_state import compile_trace, compiled_step_body
from ..engine.site import RowOffsets
from ..kernels import gdn_batched_commit as gdn_commit
from ..kernels import qsa_pooled_row
from ..kernels.launch_cuts import traced_body
from ..models import qwen4_exp as q4


class _GraphCache(q4.BatchedQSACache):
    """Bank capacities are static. Positions and image shifts are graph inputs."""

    def __init__(self, arrays, offsets, delta, blocks, ratio, *, arange=None):
        self.keys, self.values, self.raw_keys, self.pooled = arrays
        self.batch_size = offsets.size
        self.ratio = ratio
        self.compiled_offsets = mx.contiguous(offsets)
        self.rope_delta = delta
        self.compiled_blocks = blocks
        # MLX emits a launch for each arange. Share only the short integer
        # ranges within this trace. Live offsets and image shifts stay per row.
        self.arange = arange or lru_cache(None)(mx.arange)
        self.rows = self.arange(offsets.size)

    def write_raw_batched(self, raw):
        col = self.compiled_offsets[:, None] + self.arange(raw.shape[1])
        self.raw_keys[self.rows[:, None], col] = raw

    def compiled_pool(self, indexer, width):
        # width <= ratio: at most one block per row is completed, including
        # when a rejected suffix has left invalid bytes beyond the frontier.
        r = self.ratio
        block = self.compiled_offsets // r
        shifted = self.rope_delta is not None and indexer._mrope_axes is not None and q4.vision_qsa_enabled()
        if (
            mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and int(width) <= r
            and qsa_pooled_row.serves_batched(indexer, self.pooled, self.raw_keys)
        ):
            pooled_row = qsa_pooled_row.pooled_row_batched(
                self.raw_keys,
                block,
                self.rope_delta if shifted else None,
                indexer.k_layernorm.weight,
                indexer._inv_freq,
                ratio=r,
                eps=float(indexer.k_layernorm.eps),
                amplitude=float(indexer._rope_attention_scaling),
            )
            qsa_pooled_row.note_engaged("batched fixed bank")
            self.pooled[self.rows, block] = pooled_row
            return self.pooled
        start = block * r
        raw = self.raw_keys[self.rows[:, None], start[:, None] + self.arange(r)]
        avg = raw.astype(mx.float32).mean(axis=1, keepdims=True).astype(raw.dtype)
        pos = start + self.rope_delta if shifted else start
        pooled = q4._apply_partial_rope_batched(
            indexer.k_layernorm(avg), pos[:, None], indexer._inv_freq,
            indexer._rope_attention_scaling,
        )
        # The destination is always just past the valid prefix. An incomplete
        # block is masked by logical length and overwritten before its first read.
        self.pooled[self.rows, block] = pooled[:, 0, :]
        return self.pooled

    def update_kv_batched(self, k, v):
        width = k.shape[2]
        col = self.compiled_offsets[:, None, None] + self.arange(width)
        idx = self.rows[:, None, None], self.arange(k.shape[1])[None, :, None], col
        self.keys[idx] = k
        self.values[idx] = v
        self.compiled_offsets = self.compiled_offsets + width
        return self.keys, self.values

    def leaves(self):
        return self.keys, self.values, self.raw_keys, self.pooled


def _tail(before, rows, keeps):
    """Last history-length rows through the per-slot kept prefix."""
    idx = keeps[:, None] + mx.arange(before.shape[1])
    stream = mx.concatenate([before, rows], axis=1)
    return mx.contiguous(stream[mx.arange(keeps.size)[:, None], idx])


def _commit_recurrent(layer, pre, cache, keeps, ids):
    qkv, q, k, v, a, b = cache._mtplx_verify_rows
    gdn = layer.linear_attn
    n = gdn.conv_kernel_size - 1
    if q4._gdn_batched_commit_enabled() and gdn_commit.gdn_batched_commit_supported(
        k, v, a, b, qkv, ssm_dtype=cache[1].dtype, n_keep=n
    ):
        conv, state = gdn_commit.gdn_batched_commit(
            k, v, a, b, gdn.A_log, gdn.dt_bias, qkv, pre[0], pre[1], keeps,
            conv_post=cache[0], ssm_post=cache[1], n_keep=n,
        )
    else:
        # Portable masked recurrence, with the same pre-state and captured rows.
        from mlx_lm.models.gated_delta import gated_delta_update

        conv = _tail(pre[0], qkv, keeps)
        mask = mx.arange(ids.shape[1])[None, :] < keeps[:, None]
        _, state = gated_delta_update(q, k, v, a, b, gdn.A_log, gdn.dt_bias, pre[1], mask)
        state = mx.where((keeps == ids.shape[1])[:, None, None, None], cache[1], state)
    if len(pre) == 2:
        return conv, state
    # PLE's convolution stores the last nine inputs, so the entire verified
    # window is available without recomputing an embedding or reading the SSD.
    ple = _tail(pre[2], cache[2][:, -ids.shape[1]:], keeps)
    history = _tail(pre[3], ids.astype(pre[3].dtype), keeps)
    return conv, state, ple, history


def _decide(ids, raw, final, meta):
    """Apply each slot's stop and budget in emission order, before cache commit."""
    width = ids.shape[1]
    col = mx.arange(width, dtype=mx.int32)
    prior = meta[:, 1]
    shifted = mx.where(col[None, :] < raw[:, None],
                       mx.concatenate([ids[:, 1:], final[:, None]], axis=1), final[:, None])
    tokens = mx.where(prior[:, None] != 0, shifted, ids)
    eos = mx.any(tokens[:, :, None] == meta[:, None, 2:], axis=-1)
    limit = mx.minimum(meta[:, 0], raw + 1)
    active = (col[None, :] < limit[:, None]) & ~eos
    count = mx.sum(mx.cumprod(active.astype(mx.int32), axis=1), axis=1).astype(mx.int32)
    keep = 1 + mx.minimum(raw, mx.maximum(count + prior - 1, 0))
    reason = mx.where(count < limit, 1, mx.where(count == meta[:, 0], 2, 0))
    header = mx.stack([raw, keep, count, reason, final], axis=1)
    emitted = mx.where(col[None, :] < count[:, None], tokens, -1)
    return keep, mx.contiguous(mx.concatenate([header, emitted], axis=1))


@lru_cache(maxsize=1)
def _packet_kernel():
    # One lane per stream. The speculative window is at most four tokens.
    return mx.fast.metal_kernel(
        name="mtplx_qwen4_batch_packet",
        input_names=["cursor", "ids", "accepted", "sampled", "meta"],
        output_names=["keeps", "packet", "positions"],
        source=r"""
            const int b = thread_position_in_grid.x;
            const int p = b * (W + 5);
            const int budget = meta[b * COLS], prior = meta[b * COLS + 1];
            const int raw = accepted[b], limit = min(budget, raw + 1);
            int count = 0;
            for (int j = 0; j < W; ++j) {
                int token = -1;
                if (j == count && j < limit) {
                    token = prior && j == raw ? sampled[b] : ids[b * W + j + prior];
                    for (int i = 2; i < COLS; ++i)
                        if (token == meta[b * COLS + i]) token = -1;
                    if (token >= 0) ++count;
                }
                packet[p + 5 + j] = token;
            }
            const int keep = 1 + min(raw, max(0, count + prior - 1));
            keeps[b] = keep;
            packet[p] = raw;
            packet[p + 1] = keep;
            packet[p + 2] = count;
            packet[p + 3] = count < limit ? 1 : (count == budget ? 2 : 0);
            packet[p + 4] = sampled[b];
            positions[4 * b] = sampled[b];
            positions[4 * b + 1] = cursor[4 * b + 1] + keep;
            positions[4 * b + 2] = cursor[4 * b + 2] + keep;
            positions[4 * b + 3] = cursor[4 * b + 3];
        """,
    )


def _commit_packet(cursor, ids, raw, final, meta):
    if mx.default_device() == mx.gpu and mx.metal.is_available():
        n, width = ids.shape
        return _packet_kernel()(
            inputs=[cursor, ids, raw, final, meta],
            template=[("W", width), ("COLS", meta.shape[1])],
            grid=(n, 1, 1), threadgroup=(min(n, 32), 1, 1),
            output_shapes=[(n,), (n, width + 5), (n, 4)],
            output_dtypes=[mx.int32] * 3,
        )
    keep, packet = _decide(ids, raw, final, meta)
    positions = mx.concatenate([final[:, None], cursor[:, 1:3] + keep[:, None], cursor[:, 3:]], axis=1)
    return keep, packet, positions


class RoundGraph:
    """One model, width, sampler grouping and attention bucket. No live slots captured."""

    def __init__(self, lm, depth, samplers, target_blocks, draft_blocks):
        from ..server.openai import _qwen4_sampler_key

        self.lm = lm
        self.depth = depth
        self.samplers = samplers
        self.blocks = target_blocks
        self.draft_blocks = draft_blocks
        self.ratio = lm.model.args.indexer_compress_ratio
        # Split graphs hand only the sampled support, never full draft logits,
        # through the SSD boundary. The target reuses the server's exact laws.
        self.keys = tuple(_qwen4_sampler_key(s) for s in samplers)
        self.groups = tuple(
            (key, 2 if 0 < key[2] <= 256 and key[2] < lm.args.vocab_size else 1)
            for key in dict.fromkeys(self.keys) if not key[0]
        )

    def draft(self, cursor, hidden, draws, *banks):
        from ..server.openai import _gpu_batched_sample_tokens

        cache = _GraphCache(banks, cursor[:, 2], None, self.draft_blocks, self.ratio)
        ids, supports = [cursor[:, 0]], []
        with attention_phase("decode"):
            for i in range(self.depth):
                embed = self.lm.model.embed_tokens(ids[-1][:, None])
                hidden = self.lm.mtp.fuse_and_run(hidden, embed, [cache])
                logits = self.lm._head_logits(self.lm.mtp.hyper_connection_mixer(hidden))[:, 0, :]
                token, _, distributions = _gpu_batched_sample_tokens(
                    logits, self.samplers, draws[:, 0, i], return_dists=True,
                )
                ids.append(token)
                for key, _ in self.groups:
                    supports.extend(distributions[key][2:])
        return mx.stack(ids, axis=1), *supports, *cache.leaves()

    def _history(self, cache, hidden, ids):
        # The one-layer MTP head only needs the KV/index writes for history.
        # Rows come from target hidden states. Logical lengths hide unused rows.
        mtp = self.lm.mtp
        layer = mtp.layers[0]
        h = mtp._prepare_inputs_eager(hidden, self.lm.model.embed_tokens(ids))
        mixed, _, _ = layer.attn_hyper_connection(h)
        token = q4._QSA_HISTORY_ONLY.set(True)
        try:
            with attention_phase("decode"):
                layer.self_attn(mixed, cache)
        finally:
            q4._QSA_HISTORY_ONLY.reset(token)

    def _copy_supports(self, ids):
        # Dense verification already has the proposed ids. A point mass
        # needs no [batch, depth, vocabulary] probability array.
        for key, n in self.groups:
            if n == 1:
                yield key, ("point",)
                continue
            rows = [i for i, k in enumerate(self.keys) if k == key]
            tok = ids if len(rows) == len(self.keys) else ids[mx.array(rows)]
            yield key, ("sparse", None, tok, mx.ones(tok.shape, dtype=mx.float32))

    def verify(self, cursor, meta, draws, ids, *rest, aux=None, prior=None):
        from ..server.openai import _gpu_batched_speculative_verify

        flat = iter(rest)
        proposals = []
        for j in range(self.depth):
            if prior is not None:
                proposals.append(dict(self._copy_supports(ids[:, j + 1:j + 2])))
            else:
                step = {}
                for key, n in self.groups:
                    step[key] = ("sparse" if n == 2 else "dense", None, *(next(flat) for _ in range(n)))
                proposals.append(step)
        draft = _GraphCache(tuple(next(flat) for _ in range(4)), cursor[:, 2] + int(prior is None),
                            None, self.draft_blocks, self.ratio)
        target, before = [], []
        for layer in self.lm.model.layers:
            if layer.is_linear:
                state = tuple(next(flat) for _ in range(4 if "ple" in layer else 2))
                entry = ArraysCache(size=len(state))
                entry.cache = list(state)
                before.append(state)
            else:
                entry = _GraphCache(tuple(next(flat) for _ in range(4)), cursor[:, 1],
                                    cursor[:, 3], self.blocks, self.ratio, arange=draft.arange)
                before.append(None)
            target.append(entry)
        with attention_phase("decode_verify"), q4.verify_capture_scope(), q4.compiled_verify_ple_scope(aux):
            try:
                logits, wide = self.lm(ids, cache=target, return_hidden=True)
            finally:
                self.lm.model._last_widened = None

        raw, final = _gpu_batched_speculative_verify(
            logits, ids[:, 1:], proposals, self.samplers, draws[:, 1, :-1], draws[:, 2, :],
        )
        keep, packet, positions = _commit_packet(cursor, ids, raw, final, meta)
        rows = draft.arange(ids.shape[0])
        nxt = mx.contiguous(wide[rows, keep - 1][:, None, :])
        # A copy skips the entire drafter, including its first cache write.
        if prior is None:
            self._history(draft, wide[:, :-1, :], ids[:, 1:])
        else:
            self._history(draft, mx.concatenate([prior, wide[:, :-1, :]], axis=1), ids)
        out = [packet, positions, nxt, logits, *draft.leaves()]
        for layer, pre, cache in zip(self.lm.model.layers, before, target):
            out.extend(cache.leaves() if pre is None else _commit_recurrent(layer, pre, cache, keep, ids))
        return tuple(out)

    def _windows(self, stage):
        """Exact KV, raw and pooled write ranges in the flattened graph ABI."""
        supports = 1 + self.depth * sum(n for _, n in self.groups)
        src = {"draft": 3, "verify": 4 + supports, "round": 4, "copy": 5, "copy_ssd": 6}[stage]
        dst = supports if stage == "draft" else 4
        windows = []

        def bank(column, shift, rows, pool_rows):
            start = RowOffsets(0, column, shift)
            pooled = RowOffsets(0, column, shift, self.ratio)
            for i, axis in enumerate((2, 2, 1)):
                windows.append((src + i, axis, start, rows, dst + i))
            windows.append((src + 3, 1, pooled, pool_rows, dst + 3))

        # Draft writes at d, d+1, ... and the repair writes at d+1 in
        # one pass. A skipped draft instead repairs from d, anchor included.
        if stage == "draft":
            bank(2, 0, self.depth, self.depth)
            return windows
        shift = int(stage == "verify")
        bank(2, shift, self.depth + 1 - shift, max(2, self.depth) if stage == "round" else 1)
        src += 4
        dst += 4
        for layer in self.lm.model.layers:
            if not layer.is_linear:
                bank(1, 0, self.depth + 1, 1)
            leaves = 2 if layer.is_linear and "ple" not in layer else 4
            src += leaves
            dst += leaves
        return windows

    def compile(self, stage):
        # The SSD variant splits at the existing n-gram gather. A resident
        # table needs no CPU lookup and runs draft through commit in one graph.
        def trace(cursor, x, draws, *args):
            with compile_trace(), compiled_step_body(), traced_body():
                if stage == "draft":
                    return self.draft(cursor, x, draws, *args)
                if stage == "verify":
                    return self.verify(cursor, x, draws, *args[1:], aux=args[0])
                if stage == "copy":
                    return self.verify(cursor, x, draws, args[0], *args[2:], prior=args[1])
                if stage == "copy_ssd":
                    return self.verify(cursor, x, draws, args[0], *args[3:], prior=args[1], aux=args[2])
                proposals = self.draft(cursor, args[0], draws, *args[1:5])
                return self.verify(cursor, x, draws, *proposals, *args[5:])

        return mx.compile(trace), self._windows(stage)
