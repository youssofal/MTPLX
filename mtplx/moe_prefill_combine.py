"""The prefill MoE tail of the Qwen 3.5 and 3.6 MoE models in one kernel.

Adapted from pull request #558 by Jeroen van Menen (@jvmenen), re-wired from
its opt-in batch-invariant lane onto the stock expert-sorted path.

After the routed experts, mlx-lm's ``Qwen3NextSparseMoeBlock`` (the MoE block of
the 35B-A3B) materializes three ``[rows, top_k, hidden]`` BF16 tensors before
adding the shared expert: the unsorted expert outputs, their product with the
routing scores, and the column sum's input. At a 2,048-row chunk with top 8 of
2,048 that is about 0.2 GB of memory traffic per layer for an 8 MB result, in
each of the forty layers of every chunk.

Whenever the experts run expert-sorted (mlx-lm sorts from 64 routed rows, so
every prefill forward of 8 tokens or more), this block takes the sorted expert
output and the permutation that unsorts it (``moe_sorted_gather.switch_glu_sorted``,
the stock calls without the unsort) and hands both, with the scores and the
gated shared expert, to ``kernels/qwen4_moe_prefill_combine.py``, which reads
each expert row once through the permutation and rounds exactly as the stock
tail does (generic in top_k and hidden). The routing, the experts and the shared
expert are the stock calls; only the tail changes.

Class A: bit-identical to the stock block. The first combined forward of each
geometry also runs the stock block on the same input and compares every bit; a
difference, or a kernel that fails to build or launch, turns the route off for
the process (counted in :func:`stats`, demotion ``moe_prefill_combine_check_failed``)
and the stock block serves. Prefill-phase forwards only: decode, verify, the
final prompt token and anything narrower than the sorted threshold keep the
stock block, bit for bit. ``MTPLX_MOE_PREFILL_COMBINE=0`` is the A/B arm.
"""

from __future__ import annotations

import os
import sys
from typing import Any

import mlx.core as mx

ENV = "MTPLX_MOE_PREFILL_COMBINE"

_STATS: dict[str, int] = {
    "combined_forwards": 0,
    "checks": 0,
    "check_failures": 0,
    "stock_forwards": 0,
}
_CHECKED: dict[tuple[int, int], bool] = {}
#: Set by :func:`install`: the MoE blocks on the combined tail, and those
#: another lane's class already owned.
_INSTALL: dict[str, int] = {"blocks": 0, "owned_elsewhere": 0}


def switched_on() -> bool:
    raw = (os.environ.get(ENV) or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def stats() -> dict[str, int]:
    """Prefill MoE blocks combined in one kernel, first-use checks, failures,
    prefill-phase blocks the stock tail served (narrow widths, a failed check),
    and, from the install, the blocks on the combined tail and the blocks
    another lane's class owns."""

    return {**_STATS, **_INSTALL}


def _prefill_phase() -> bool:
    from mtplx.attention_context import current_attention_phase

    return current_attention_phase() == "prefill"


def _routing(block: Any, x: mx.array) -> tuple[mx.array, mx.array]:
    """``(expert ids, scores)`` exactly as the stock block computes them."""

    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    k = block.top_k
    inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if block.norm_topk_prob:
        scores = scores / scores.sum(axis=-1, keepdims=True)
    return inds, scores


def _shared(block: Any, x: mx.array) -> mx.array:
    return mx.sigmoid(block.shared_expert_gate(x)) * block.shared_expert(x)


def _same_bits(a: mx.array, b: mx.array) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype in (mx.bfloat16, mx.float16):
        return bool(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item())
    return bool(mx.array_equal(a, b).item())


def _fail(key: tuple[int, int], reason: str) -> None:
    _CHECKED[key] = False
    _STATS["check_failures"] += 1
    print(
        f"[moe-prefill-combine] off for top_k={key[0]} hidden={key[1]}: {reason}; the stock tail serves",
        file=sys.stderr,
        flush=True,
    )
    from mtplx import demotions

    demotions.note("moe_prefill_combine_check_failed", reason)


def _combined_tail(block: Any, x: mx.array, inds: mx.array, scores: mx.array, sorted_out) -> mx.array | None:
    from mtplx.kernels import qwen4_moe_prefill_combine as kernel

    y_sorted, inv_order = sorted_out
    hidden = int(x.shape[-1])
    top_k = int(block.top_k)
    rows = int(inds.size) // top_k
    y_sorted = y_sorted.reshape(rows * top_k, hidden)
    scores = scores.reshape(rows, top_k)
    shared = _shared(block, x).reshape(rows, hidden)
    if not kernel.combine_eligible(y_sorted, inv_order, scores, shared):
        return None
    return kernel._launch(y_sorted, inv_order, scores, shared).reshape(x.shape)


def _base_call(block: Any) -> Any:
    from mlx_lm.models.qwen3_next import Qwen3NextSparseMoeBlock

    return Qwen3NextSparseMoeBlock.__call__


class CombinedPrefillSparseMoeBlock:
    """Mixed into the stock MoE block by :func:`install`: its prefill tail is one
    combine kernel; every other call is the stock block's."""

    def __call__(self, x: mx.array) -> mx.array:
        stock = _base_call(self)
        if getattr(self, "sharding_group", None) is not None or not switched_on() or not _prefill_phase():
            return stock(self, x)
        from mtplx.moe_sorted_gather import switch_glu_sorted

        inds, scores = _routing(self, x)
        key = (int(self.top_k), int(x.shape[-1]))
        sorted_out = None if _CHECKED.get(key) is False else switch_glu_sorted(self.switch_mlp, x, inds)
        if sorted_out is None:
            # The stock tail on the routing already computed: what the stock
            # block does at this width, without routing twice.
            _STATS["stock_forwards"] += 1
            y = self.switch_mlp(x, inds)
            return (y * scores[..., None]).sum(axis=-2) + _shared(self, x)
        if key not in _CHECKED:
            _STATS["checks"] += 1
            try:
                ours = _combined_tail(self, x, inds, scores, sorted_out)
                reference = stock(self, x)
                if ours is None:
                    _fail(key, "the combine kernel does not cover this layout")
                    return reference
                mx.eval(ours, reference)
                if not _same_bits(ours, reference):
                    _fail(key, "first combined forward differs from the stock block")
                    return reference
            except Exception as exc:  # noqa: BLE001 - a build or launch failure
                _fail(key, f"{type(exc).__name__}: {exc}")
                return stock(self, x)
            _CHECKED[key] = True
            _STATS["combined_forwards"] += 1
            print(
                f"[moe-prefill-combine] on for top_k={key[0]} hidden={key[1]}: first forward "
                f"({int(inds.size) // key[0]} rows) bit-identical to the stock block",
                file=sys.stderr,
                flush=True,
            )
            return ours
        out = _combined_tail(self, x, inds, scores, sorted_out)
        if out is None:
            _STATS["stock_forwards"] += 1
            y = self.switch_mlp(x, inds)
            return (y * scores[..., None]).sum(axis=-2) + _shared(self, x)
        _STATS["combined_forwards"] += 1
        return out


_INSTALLED_CLASS: type | None = None


def _combined_class() -> type:
    global _INSTALLED_CLASS
    if _INSTALLED_CLASS is None:
        from mlx_lm.models.qwen3_next import Qwen3NextSparseMoeBlock

        _INSTALLED_CLASS = type(
            "CombinedPrefillSparseMoeBlock",
            (CombinedPrefillSparseMoeBlock, Qwen3NextSparseMoeBlock),
            {"__doc__": CombinedPrefillSparseMoeBlock.__doc__, "__module__": __name__},
        )
    return _INSTALLED_CLASS


def install(model: Any) -> dict[str, Any]:
    """Give every stock ``Qwen3NextSparseMoeBlock`` of ``model`` (trunk and
    draft head) the combined prefill tail. A class swap only: the parameter
    tree stays as loaded. Idempotent: a block already on the combined tail, or
    on a later lane's class built on it, counts as ``already``.

    A block another lane already owns (a subclass of the stock block without
    this tail) keeps that lane's class, and never silently: the report names
    the classes (``owned_elsewhere``), :func:`stats` counts them on every
    request row, a line goes to stderr, and the demotion ledger records it.
    (A lane installed before this one once took all 40 trunk blocks, and
    every prefill chunk would have run the stock tail with nothing showing it.)
    An object without a module tree has nothing to swap."""

    try:
        from mlx_lm.models.qwen3_next import Qwen3NextSparseMoeBlock
    except ImportError:
        return {"installed": 0, "reason": "mlx_lm_without_qwen3_next"}
    if not switched_on():
        return {"installed": 0, "reason": "switched_off"}
    walk = getattr(model, "named_modules", None)
    if not callable(walk):
        return {"installed": 0, "reason": "no_module_tree"}
    combined = _combined_class()
    swapped = already = 0
    elsewhere: dict[str, int] = {}
    for _name, module in walk():
        cls = type(module)
        if cls is Qwen3NextSparseMoeBlock:
            module.__class__ = combined
            swapped += 1
        elif isinstance(module, CombinedPrefillSparseMoeBlock):
            already += 1
        elif isinstance(module, Qwen3NextSparseMoeBlock):
            where = f"{cls.__module__}.{cls.__qualname__}"
            elsewhere[where] = elsewhere.get(where, 0) + 1
    _INSTALL["blocks"] = swapped + already
    _INSTALL["owned_elsewhere"] = sum(elsewhere.values())
    report: dict[str, Any] = {"installed": swapped, "already": already}
    if elsewhere:
        report["owned_elsewhere"] = dict(elsewhere)
        detail = ", ".join(f"{count} by {where}" for where, count in sorted(elsewhere.items()))
        print(
            f"[moe-prefill-combine] not on for {_INSTALL['owned_elsewhere']} MoE blocks another lane's "
            f"class already owns ({detail}): their prefill runs that class's tail",
            file=sys.stderr,
            flush=True,
        )
        from mtplx import demotions

        demotions.note("moe_prefill_combine_blocks_owned_elsewhere", detail, count=_INSTALL["owned_elsewhere"])
    return report


__all__ = ["ENV", "CombinedPrefillSparseMoeBlock", "install", "stats", "switched_on"]
