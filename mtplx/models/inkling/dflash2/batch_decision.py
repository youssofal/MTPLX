"""Shared device reads for the unfiltered sampler. Each slot keeps its own draw order."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from .tree import (
    TreeVerificationResult,
    _apply_stop_and_budget,
    _build_node_support,
    _device_draw,
    _run_node_rejection_loop,
    _sample_categorical,
)


def _target_masses(trees, logits):
    """Read only the normalizer and mass at each possible proposal, once for all trees."""
    batch, width, vocab = logits.shape
    nodes = {}
    longest = 1
    for b, tree in enumerate(trees):
        for row, children in enumerate(tree.children_of):
            if children:
                support = _build_node_support(tree, row, vocab)
                nodes[b, row] = support
                longest = max(longest, len(support[0]))
    ids = np.zeros((batch, width, longest), dtype=np.int32)
    for index, (tokens, *_) in nodes.items():
        ids[index][:len(tokens)] = tokens
    raw = logits.astype(mx.float32)
    finite = mx.all(mx.isfinite(raw))
    shifted = raw - mx.max(raw, axis=-1, keepdims=True)
    mass = mx.exp(shifted)
    normalizers = mx.sum(mass, axis=-1)
    proposals = mx.take_along_axis(mass, mx.array(ids), axis=-1)
    mx.eval(finite, normalizers, proposals)
    if not finite.item():
        # No draw has happened. The existing per-slot path isolates invalid rows.
        return None
    probs = np.asarray(proposals, dtype=np.float64) / np.asarray(normalizers, dtype=np.float64)[..., None]
    return shifted, nodes, probs


def verify_unfiltered_batch(trees, logits, *, rngs, stop_token_ids, remainings):
    """Temperature 1, no cuts. At most two device waits, independent of tree depth.

    Use the same FP64 residual and the same per-request RNG as verify_tree_sampled.
    Only the last draw can need the full vocabulary. Submit those draws together.
    """
    prepared = _target_masses(trees, logits)
    if prepared is None:
        return None
    shifted, nodes, probs = prepared
    pending = {}
    walks = []
    for b, (tree, rng) in enumerate(zip(trees, rngs)):
        path, emitted, outcomes = [0], [], []
        walks.append((path, emitted, outcomes))
        for _ in range(tree.width):
            row = path[-1]
            log_weights = shifted[b, row]
            support = nodes.get((b, row))
            fallback = None
            if support is not None:
                ids, index, stochastic, q, _ = support
                inside = probs[b, row, :len(ids)]
                outside = max(0., 1. - float(inside.sum()))
                child, inside, outside = _run_node_rejection_loop(
                    tree, row, index, stochastic, q, inside, outside, rng, outcomes,
                )
                if child is not None:
                    path.append(child)
                    emitted.append(int(tree.tokens[child]))
                    continue
                mass = float(inside.sum())
                total = mass + outside
                if total > 1e-15:
                    if float(rng.random()) * total < mass or outside <= 0.:
                        emitted.append(int(ids[_sample_categorical(inside, rng)]))
                        break
                    # Rejected all children and drew from the vocabulary outside their support.
                    log_weights = mx.where(
                        mx.zeros(log_weights.shape, dtype=mx.int32).at[mx.array(ids)].add(1) > 0,
                        -mx.inf, log_weights,
                    )
                    fallback = ids, inside
            token, valid = _device_draw(log_weights, rng)
            pending[b] = token, valid, fallback
            break
    if pending:
        mx.eval(*(a for token, valid, _ in pending.values() for a in (token, valid)))
        for b, (token, valid, fallback) in pending.items():
            if fallback is None or valid.item():
                drawn = int(token.item())
            else:
                ids, inside = fallback
                drawn = int(ids[_sample_categorical(inside, rngs[b])])
            walks[b][1].append(drawn)
    results = []
    for b, (path, emitted, outcomes) in enumerate(walks):
        kept, final, stopped, accepted = _apply_stop_and_budget(
            path, emitted, stop_token_ids=stop_token_ids[b], remaining=remainings[b],
        )
        results.append(TreeVerificationResult(accepted, kept, final, stopped, len(kept), outcomes))
    return results
