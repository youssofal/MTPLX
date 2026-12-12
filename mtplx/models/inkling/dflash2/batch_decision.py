"""Shared unfiltered decisions. Keep each stream's exact FP64 rejection walk and MLX key."""

from __future__ import annotations

from functools import partial

import mlx.core as mx
import numpy as np

from .. import launch_limits
from .kernels import _batch_exit_kernel, _gpu_ready
from .tree import (
    TreeVerificationResult,
    _apply_stop_and_budget,
    _build_node_support,
    _run_node_rejection_loop,
    _sample_categorical,
)


def _preview(tree, rng):
    """Every possible exit has a known draw index, independent of the logits.

    To reach child j we must have tried j siblings, including that child. A
    rejected parent flips one more coin before drawing outside its support.
    Use NumPy itself for the bounded integer, including any buffered half-word.
    """
    offsets = [0] * tree.width
    for row, children in enumerate(tree.children_of):
        for rank, child in enumerate(children, 1):
            offsets[child] = offsets[row] + rank
        if children:
            offsets[row] += len(children) + 1
    state = rng.bit_generator.state
    seeds = {}
    try:
        coins = rng.random(tree.width)
        for count in set(offsets):
            rng.bit_generator.state = state
            rng.random(count)
            seeds[count] = int(rng.integers(0, (1 << 31) - 1))
    finally:
        rng.bit_generator.state = state
    return coins, [seeds[n] for n in offsets]


def _predict_exits(trees, nodes, weights, totals, coins):
    """Route one full-vocabulary draw per slot, before the grouped host read."""
    roots, descriptors, edges = [], [], []
    proposals = np.zeros(weights.shape, np.float32)
    for tree in trees:
        base = len(descriptors)
        roots.append(base)
        for row, children in enumerate(tree.children_of):
            node = nodes[base + row]
            descriptors.append((len(edges), len(children), len(node[0]) if node else 0))
            if node:
                _, lookup, stochastic, q, _ = node
                proposals[base + row, :len(q)] = q
                for c in children:
                    sampled = stochastic and tree.is_stochastic and not tree.node_is_copy[c]
                    edges.append((base + c, lookup[int(tree.tokens[c])], int(sampled)))
    (exits,) = _batch_exit_kernel()(
        inputs=[weights, totals, mx.array(proposals), mx.array(descriptors, mx.int32),
                mx.array(edges, mx.int32), mx.array(roots, mx.int32), mx.array(coins, mx.float32)],
        grid=(len(roots), 1, 1), threadgroup=(1, 1, 1),
        output_shapes=[(len(roots),)], output_dtypes=[mx.int32],
    )
    return exits


_draw_rows = mx.vmap(lambda row, key: mx.random.categorical(row, key=key))


@partial(mx.compile, shapeless=True)
def _normalizers(rows, peaks):
    # Fuse conversion, centering and exponentiation before the stock MLX reduction.
    return mx.sum(mx.exp(rows.astype(mx.float32) - peaks), axis=-1)


def _parent_totals(rows, peaks, nodes):
    """Leaves need no probability calculation. Bound each FP32 mass tile to 8 MiB."""
    # On CPU the small reference panel is cheaper than a gather and scatter.
    # Even a single Metal slot should only expand the parents it will test.
    if rows.size <= 2 * 1024**2 and mx.default_device() == mx.cpu:
        return mx.sum(mx.exp(rows.astype(mx.float32) - peaks), axis=-1)
    parents = [i for i, node in enumerate(nodes) if node]
    step = max(1, (2 * 1024**2) // rows.shape[-1])
    parts = []
    for start in range(0, len(parents), step):
        idx = mx.array(parents[start:start + step])
        parts.append(_normalizers(rows[idx], peaks[idx]))
    return mx.put_along_axis(mx.ones((len(nodes),)), mx.array(parents), mx.concatenate(parts), axis=0)


def _read_rows(logits, indices, trees, nodes, coins, seeds, also_eval):
    """Read only compact support masses, normalizers, exit rows and sampled IDs."""
    vocab = logits.shape[-1]
    n = len(indices)
    source = logits.reshape(-1, vocab)
    rows = source if indices == list(range(source.shape[0])) else source[mx.array(indices)]
    finite = mx.all(mx.isfinite(rows))
    peaks = mx.max(rows, axis=-1, keepdims=True).astype(mx.float32)
    size = max((len(node[0]) for node in nodes if node), default=0)
    # mx.random.key stores the high then low uint32. These seeds are 31-bit.
    keys = mx.array([[0, seed] for seed in seeds], dtype=mx.uint32)
    exits = None
    if size:
        ids = np.zeros((n, size), np.int32)
        for i, node in enumerate(nodes):
            if node:
                ids[i].fill(node[0][0])
                ids[i, :len(node[0])] = node[0]
        columns = mx.array(ids)
        terms = mx.take_along_axis(rows, columns, axis=-1).astype(mx.float32) - peaks
        weights = mx.exp(terms)
        totals = _parent_totals(rows, peaks, nodes)
        mask = mx.array([node is not None for node in nodes])[:, None]
        if _gpu_ready(True):
            exits = _predict_exits(trees, nodes, weights, totals, coins)
            rows, peaks, keys = rows[exits], peaks[exits], keys[exits]
            columns, terms, mask = columns[exits], terms[exits], mask[exits]
        # Repeated columns only write the same value. Leaves exclude no tokens.
        shifted = mx.put_along_axis(
            rows.astype(mx.float32) - peaks, columns, mx.where(mask, -mx.inf, terms), axis=-1,
        )
    else:
        shifted = rows.astype(mx.float32) - peaks
        weights, totals = mx.zeros((n, 0)), mx.ones((n,))
    draws = _draw_rows(shifted, keys).astype(mx.int32)
    valid = mx.isfinite(mx.take_along_axis(shifted, draws[:, None], axis=-1))
    draws = mx.where(valid[:, 0], draws, -1)
    if exits is not None:
        also_eval = (*also_eval, exits)
    mx.eval(finite, weights, totals, draws, *also_eval)
    if not finite.item():
        return None
    winners = dict(zip(range(n) if exits is None else exits.tolist(), draws.tolist()))
    return np.asarray(weights, dtype=np.float64) / np.asarray(totals, dtype=np.float64)[:, None], winners


def verify_unfiltered_batch(trees, logits, *, rngs, stop_token_ids, remainings, slots=None, also_eval=()):
    """T=1, p=1, k=0. One grouped read, including ragged trees and partial cohorts.

    All metadata follows cohort order. Optional slots map those trees into the
    original batch. Pass any greedy sibling reductions in also_eval to share
    the same read. A refusal leaves every generator untouched for the caller.
    """
    batch, width, vocab = logits.shape
    slots = range(batch) if slots is None else slots
    if not (len(trees) == len(slots) == len(rngs) == len(stop_token_ids) == len(remainings)):
        raise ValueError("Expected one sampler and one slot per Inkling tree")
    # At most 32 MiB per FP32 panel. Production uses <=32 rows x 201024.
    if not trees or not vocab or vocab > 2 * 1024**2 or sum(t.width for t in trees) * vocab > 8 * 1024**2:
        return None
    indices, nodes, coins, seeds = [], [], [], []
    for b, tree, rng in zip(slots, trees, rngs):
        if not (0 <= b < batch and 1 <= tree.width <= min(width, 32)):
            raise ValueError("Invalid Inkling tree or slot")
        uniforms, keys = _preview(tree, rng)
        coins.extend(uniforms)
        seeds.extend(keys)
        for row, children in enumerate(tree.children_of):
            indices.append(b * width + row)
            node = _build_node_support(tree, row, vocab) if children else None
            if node and not 0 < len(node[0]) <= 64:
                return None
            nodes.append(node)
    try:
        panel = _read_rows(logits, indices, trees, nodes, coins, seeds, also_eval)
    except launch_limits.GroupRefused:
        return None
    if panel is None:
        return None
    probs, winners = panel
    snapshots = [rng.bit_generator.state for rng in rngs]
    results = []
    base = 0
    for b, (tree, rng) in enumerate(zip(trees, rngs)):
        path, emitted, outcomes = [0], [], []
        for _ in range(tree.width):
            row = path[-1]
            index = base + row
            node = nodes[index]
            if node:
                ids, lookup, stochastic, q, _ = node
                inside = probs[index, :len(ids)]
                outside = max(0., 1. - float(inside.sum()))
                child, inside, outside = _run_node_rejection_loop(
                    tree, row, lookup, stochastic, q, inside, outside, rng, outcomes,
                )
                if child is not None:
                    path.append(child)
                    emitted.append(int(tree.tokens[child]))
                    continue
                mass = float(inside.sum())
                if float(rng.random()) * (mass + outside) < mass or outside <= 0.:
                    emitted.append(int(ids[_sample_categorical(inside, rng)]))
                    break
            # An FP32 boundary may have routed another exit. Never borrow its
            # draw or leave an earlier slot advanced when the caller retries.
            if index not in winners:
                for g, state in zip(rngs, snapshots):
                    g.bit_generator.state = state
                return None
            rng.integers(0, (1 << 31) - 1)
            if node and winners[index] < 0:
                emitted.append(int(ids[_sample_categorical(inside, rng)]))
            else:
                emitted.append(winners[index])
            break
        kept, final, stopped, accepted = _apply_stop_and_budget(
            path, emitted, stop_token_ids=stop_token_ids[b], remaining=remainings[b],
        )
        results.append(TreeVerificationResult(accepted, kept, final, stopped, len(kept), outcomes))
        base += tree.width
    return results
