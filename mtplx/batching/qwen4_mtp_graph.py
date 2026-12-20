"""Fixed-shape Qwen4 MTP graphs. Python runs here only when tracing a new shape."""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache

from ..attention_context import attention_phase
from ..compile_state import compile_trace, compiled_step_body
from ..engine.site import PagedPageOffsets, RowOffsets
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


class _PagedGraphCache(q4.BatchedQSACache):
    """Compiled graph view over a ``PagedBatchedQSACache`` pool.

    Scatters newly written K/V/raw/pooled tokens strictly into host-verified
    private writable tail pages ``(write_pid_0, write_pid_1)`` while keeping
    immutable COW prefix pages read-only. Reads go through the existing batched
    Metal ``paged_pooled_block_scores`` and ``paged_batched_attention`` kernels.
    """

    is_paged = True

    def __init__(
        self,
        arrays,
        offsets,
        delta,
        blocks,
        ratio,
        *,
        page_size,
        page_table=None,
        write_pid_0=None,
        write_pid_1=None,
        dense_cap=None,
        arange=None,
    ):
        self.k_pages, self.v_pages, self.raw_pages, self.pooled_pages = arrays
        self.batch_size = offsets.size
        self.ratio = int(ratio)
        self.page_size = int(page_size)
        self.bpp = self.page_size // self.ratio
        self.compiled_offsets = mx.contiguous(offsets)
        self.rope_delta = delta
        self.compiled_blocks = blocks
        self.page_table = page_table
        self.write_pid_0 = write_pid_0
        self.write_pid_1 = write_pid_1
        self.compiled_kv_cap = int(dense_cap) if dense_cap is not None else None
        self.arange = arange or lru_cache(None)(mx.arange)
        self.rows = self.arange(offsets.size)

    def bind_paged_inputs(self, page_table, write_pid_0, write_pid_1=None):
        self.page_table = page_table
        self.write_pid_0 = write_pid_0
        self.write_pid_1 = write_pid_1
        if self.compiled_kv_cap is None:
            self.compiled_kv_cap = int(page_table.shape[1]) * self.page_size

    def page_table_array(self):
        return self.page_table

    def _write_locs(self, width):
        pg = self.page_size
        col = self.compiled_offsets[:, None] + self.arange(width)[None, :]
        lp = col // pg
        ip = col - lp * pg
        if width == 1 or self.write_pid_1 is None:
            return self.write_pid_0[:, None], ip
        base_lp = self.compiled_offsets // pg
        pids = mx.where(lp == base_lp[:, None], self.write_pid_0[:, None], self.write_pid_1[:, None])
        return pids, ip

    def write_raw_batched(self, raw):
        pids, ip = self._write_locs(int(raw.shape[1]))
        self.raw_pages[pids, ip, :] = raw

    def compiled_pool(self, indexer, width):
        del width
        r = self.ratio
        bpp = self.bpp
        block = self.compiled_offsets // r
        bp = block - (block // bpp) * bpp
        start_in_page = bp * r
        raw = self.raw_pages[
            self.write_pid_0[:, None],
            start_in_page[:, None] + self.arange(r)[None, :],
            :,
        ]
        avg = raw.astype(mx.float32).mean(axis=1, keepdims=True).astype(raw.dtype)
        start = block * r
        shifted = (
            self.rope_delta is not None
            and indexer._mrope_axes is not None
            and q4.vision_qsa_enabled()
        )
        pos = start + self.rope_delta if shifted else start
        pooled = q4._apply_partial_rope_batched(
            indexer.k_layernorm(avg),
            pos[:, None],
            indexer._inv_freq,
            indexer._rope_attention_scaling,
        )
        self.pooled_pages[self.write_pid_0, bp, :] = pooled[:, 0, :]
        return self.pooled_pages

    def update_kv_batched(self, k, v):
        width = int(k.shape[2])
        pids, ip = self._write_locs(width)
        h_idx = self.arange(int(k.shape[1]))[None, :, None]
        self.k_pages[pids[:, None, :], h_idx, ip[:, None, :], :] = k
        self.v_pages[pids[:, None, :], h_idx, ip[:, None, :], :] = v
        self.compiled_offsets = self.compiled_offsets + width
        return self.k_pages, self.v_pages

    def materialize_dense_kv(self, t_max):
        t_n = max(1, int(t_max))
        t_arr = self.arange(t_n)
        lp = t_arr // self.page_size
        ip = t_arr - lp * self.page_size
        pids = self.page_table[:, lp]
        h_idx = self.arange(int(self.k_pages.shape[1]))[None, :, None]
        return (
            self.k_pages[pids[:, None, :], h_idx, ip[None, None, :], :],
            self.v_pages[pids[:, None, :], h_idx, ip[None, None, :], :],
        )

    def materialize_pooled_cpu(self, max_nb):
        nb = max(1, int(max_nb))
        blk = self.arange(nb)
        lp = blk // self.bpp
        bp = blk - lp * self.bpp
        pids = self.page_table[:, lp]
        return self.pooled_pages[pids, bp[None, :], :]

    def leaves(self):
        return self.k_pages, self.v_pages, self.raw_pages, self.pooled_pages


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
    budget = meta[:, 0]
    active_lane = budget > 0
    prior = meta[:, 1]
    shifted = mx.where(col[None, :] < raw[:, None],
                       mx.concatenate([ids[:, 1:], final[:, None]], axis=1), final[:, None])
    tokens = mx.where(prior[:, None] != 0, shifted, ids)
    eos = mx.any(tokens[:, :, None] == meta[:, None, 2:], axis=-1)
    limit = mx.minimum(mx.maximum(budget, 0), raw + 1)
    active = (col[None, :] < limit[:, None]) & ~eos
    count = mx.sum(mx.cumprod(active.astype(mx.int32), axis=1), axis=1).astype(mx.int32)
    keep = 1 + mx.minimum(raw, mx.maximum(count + prior - 1, 0))
    reason = mx.where(count < limit, 1, mx.where(count == budget, 2, 0))
    # Inactive padded lanes (budget <= 0): offset_delta=0, emitted=0, status=-1.
    zero = mx.array(0, dtype=mx.int32)
    neg1 = mx.array(-1, dtype=mx.int32)
    raw_out = mx.where(active_lane, raw, zero)
    keep_out = mx.where(active_lane, keep, zero)
    count_out = mx.where(active_lane, count, zero)
    reason_out = mx.where(active_lane, reason, neg1)
    final_out = mx.where(active_lane, final, neg1)
    header = mx.stack([raw_out, keep_out, count_out, reason_out, final_out], axis=1)
    emitted = mx.where(active_lane[:, None] & (col[None, :] < count_out[:, None]), tokens, -1)
    return keep_out, mx.contiguous(mx.concatenate([header, emitted], axis=1))


@lru_cache(maxsize=1)
def _packet_kernel():
    # One lane per stream (up to 64 lanes). Guard b >= N for non-multiple-of-32 grids.
    return mx.fast.metal_kernel(
        name="mtplx_qwen4_batch_packet",
        input_names=["cursor", "ids", "accepted", "sampled", "meta"],
        output_names=["keeps", "packet", "positions"],
        source=r"""
            const int b = int(thread_position_in_grid.x);
            if (b >= N) return;
            const int p = b * (W + 5);
            const int budget = meta[b * COLS], prior = meta[b * COLS + 1];
            if (budget <= 0) {
                keeps[b] = 0;
                packet[p] = 0;
                packet[p + 1] = 0;
                packet[p + 2] = 0;
                packet[p + 3] = -1;
                packet[p + 4] = -1;
                for (int j = 0; j < W; ++j) packet[p + 5 + j] = -1;
                positions[4 * b] = 0;
                positions[4 * b + 1] = cursor[4 * b + 1];
                positions[4 * b + 2] = cursor[4 * b + 2];
                positions[4 * b + 3] = cursor[4 * b + 3];
                return;
            }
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
            positions[4 * b + 2] = cursor[4 * b + 2] + (W == 1 ? 0 : keep);
            positions[4 * b + 3] = cursor[4 * b + 3];
        """,
    )


def _commit_packet(cursor, ids, raw, final, meta):
    if mx.default_device() == mx.gpu and mx.metal.is_available():
        n, width = ids.shape
        return _packet_kernel()(
            inputs=[cursor, ids, raw, final, meta],
            template=[("N", n), ("W", width), ("COLS", meta.shape[1])],
            grid=(n, 1, 1), threadgroup=(min(n, 32), 1, 1),
            output_shapes=[(n,), (n, width + 5), (n, 4)],
            output_dtypes=[mx.int32] * 3,
        )
    keep, packet = _decide(ids, raw, final, meta)
    active_lane = meta[:, 0] > 0
    next_tok = mx.where(active_lane, final, mx.array(0, dtype=mx.int32))
    draft_keep = mx.zeros_like(keep) if ids.shape[1] == 1 else keep
    positions = mx.concatenate(
        [
            next_tok[:, None],
            (cursor[:, 1] + keep)[:, None],
            (cursor[:, 2] + draft_keep)[:, None],
            cursor[:, 3:],
        ],
        axis=1,
    )
    return keep, packet, positions


class RoundGraph:
    """One model, width, sampler grouping and attention bucket. No live slots captured."""

    def __init__(
        self,
        lm,
        depth,
        samplers,
        target_blocks,
        draft_blocks,
        *,
        paged_page_size=None,
        paged_dense_cap=None,
    ):
        from ..server.openai import _qwen4_sampler_key

        self.lm = lm
        self.depth = depth
        self.samplers = samplers
        self.blocks = target_blocks
        self.draft_blocks = draft_blocks
        self.ratio = lm.model.args.indexer_compress_ratio
        self.paged_page_size = int(paged_page_size) if paged_page_size is not None else None
        self.paged_dense_cap = int(paged_dense_cap) if paged_dense_cap is not None else None
        # Split graphs hand only the sampled support, never full draft logits,
        # through the SSD boundary. The target reuses the server's exact laws.
        self.keys = tuple(_qwen4_sampler_key(s) for s in samplers)
        self.groups = tuple(
            (key, 2 if 0 < key[2] <= 256 and key[2] < lm.args.vocab_size else 1)
            for key in dict.fromkeys(self.keys) if not key[0]
        )

    def _unpack_target(self, flat, cursor, arange, *, include_before, write_pid_count):
        target, before, qsa_entries = [], [], []
        for layer in self.lm.model.layers:
            if layer.is_linear:
                state = tuple(next(flat) for _ in range(4 if "ple" in layer else 2))
                entry = ArraysCache(size=len(state))
                entry.cache = list(state)
                if include_before:
                    before.append(state)
            else:
                leaves = tuple(next(flat) for _ in range(4))
                if self.paged_page_size is not None:
                    entry = _PagedGraphCache(
                        leaves,
                        cursor[:, 1],
                        cursor[:, 3],
                        self.blocks,
                        self.ratio,
                        page_size=self.paged_page_size,
                        dense_cap=self.paged_dense_cap,
                        arange=arange,
                    )
                    qsa_entries.append(entry)
                else:
                    entry = _GraphCache(
                        leaves,
                        cursor[:, 1],
                        cursor[:, 3],
                        self.blocks,
                        self.ratio,
                        arange=arange,
                    )
                if include_before:
                    before.append(None)
            target.append(entry)
        if self.paged_page_size is not None:
            for entry in qsa_entries:
                pt = next(flat)
                w0 = next(flat)
                w1 = next(flat) if write_pid_count > 1 else None
                entry.bind_paged_inputs(pt, w0, w1)
        return target, before

    def ar(self, cursor, meta, draws, *rest, aux=None):
        """Native compiled AR step (W=1, depth=0): skips draft, history, and GDN rollback."""
        from ..server.openai import _gpu_batched_sample_tokens

        arange = lru_cache(None)(mx.arange)
        flat = iter(rest)
        target, _ = self._unpack_target(flat, cursor, arange, include_before=False, write_pid_count=1)
        ids = mx.contiguous(cursor[:, :1])
        with attention_phase("decode"), q4.compiled_verify_ple_scope(aux):
            try:
                logits, wide = self.lm(ids, cache=target, return_hidden=True)
            finally:
                self.lm.model._last_widened = None
        final, _, _ = _gpu_batched_sample_tokens(logits[:, 0, :], self.samplers, draws[:, 2, 0])
        raw = mx.zeros((ids.shape[0],), dtype=mx.int32)
        _, packet, positions = _commit_packet(cursor, ids, raw, final, meta)
        nxt = mx.contiguous(wide[:, :1, :])
        out = [packet, positions, nxt, logits]
        for layer, cache in zip(self.lm.model.layers, target):
            if layer.is_linear:
                out.extend(mx.contiguous(leaf) for leaf in cache.cache)
            else:
                out.extend(cache.leaves())
        return tuple(out)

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
        target, before = self._unpack_target(
            flat, cursor, draft.arange, include_before=True, write_pid_count=2
        )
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
        src = {
            "draft": 3,
            "verify": 4 + supports,
            "round": 4,
            "copy": 5,
            "copy_ssd": 6,
            "ar": 3,
            "ar_ssd": 4,
        }[stage]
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
        if stage not in ("ar", "ar_ssd"):
            shift = int(stage == "verify")
            bank(2, shift, self.depth + 1 - shift, max(2, self.depth) if stage == "round" else 1)
            src += 4
            dst += 4
        paged_qsa: list[tuple[int, int]] = []
        for layer in self.lm.model.layers:
            if not layer.is_linear:
                if self.paged_page_size is not None:
                    paged_qsa.append((src, dst))
                else:
                    bank(1, 0, self.depth + 1, 1)
            leaves = 2 if layer.is_linear and "ple" not in layer else 4
            src += leaves
            dst += leaves
        if self.paged_page_size is not None:
            extra_start = src
            is_ar = stage in ("ar", "ar_ssd")
            stride_p = 2 if is_ar else 3
            for q_idx, (q_src, q_dst) in enumerate(paged_qsa):
                w0_idx = extra_start + q_idx * stride_p + 1
                kv_pids = PagedPageOffsets((w0_idx,) if is_ar else (w0_idx, w0_idx + 1))
                pool_pids = PagedPageOffsets((w0_idx,))
                for i in range(3):
                    windows.append((q_src + i, 0, kv_pids, 1, q_dst + i))
                windows.append((q_src + 3, 0, pool_pids, 1, q_dst + 3))
        return windows

    def compile(self, stage):
        # The SSD variant splits at the existing n-gram gather. A resident
        # table needs no CPU lookup and runs draft through commit in one graph.
        def trace(cursor, x, draws, *args):
            with compile_trace(), compiled_step_body(), traced_body():
                if stage == "ar":
                    return self.ar(cursor, x, draws, *args)
                if stage == "ar_ssd":
                    return self.ar(cursor, x, draws, *args[1:], aux=args[0])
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
