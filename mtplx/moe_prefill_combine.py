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
shape class (element types, top_k, width; not the row count, see
:func:`_shape_class`) also runs the stock block on the same input and compares
every bit, once per Mac when a proof cache is bound; a difference, or a kernel
that fails to build or launch, turns the route off for that class (counted in
:func:`stats`, demotion ``moe_prefill_combine_check_failed``) and the stock
block serves. Prefill-phase forwards only: decode, verify, the
final prompt token and anything narrower than the sorted threshold keep the
stock block, bit for bit. ``MTPLX_MOE_PREFILL_COMBINE=0`` is the A/B arm.
"""

from __future__ import annotations

import os
import sys
from typing import Any

import mlx.core as mx
from mtplx.kernels import launch_cuts

ENV = "MTPLX_MOE_PREFILL_COMBINE"
CUT = "moe_prefill_combine"

_STATS: dict[str, int] = {
    "combined_forwards": 0,
    "checks": 0,
    "check_failures": 0,
    "stock_forwards": 0,
}
_CHECKED: dict[tuple, bool] = {}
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


#: Past this many elements MLX sums the stock tail's columns with 64-bit
#: offsets (``col_reduce_small_large``), another kernel of the stock chain.
_INT32_MAX = 2**31 - 1


def _shape_class(block: Any, x: mx.array, scores: mx.array, rows: int) -> tuple:
    """What the combined tail's bits, and the stock tail's, depend on.

    Both sums run per output element in an order fixed by top_k and the width:
    the kernel adds each element's top_k products into ``min(8, top_k)``
    partials, one thread an element, at any row count; the stock
    ``(y * scores[..., None]).sum(axis=-2)`` is MLX's ``col_reduce_small`` at
    every prefill width (a column top_k deep, under 32), whose threadgroup
    shape follows top_k and the width alone. So the row count enters neither
    sum, and one check per class (element types, top_k, width, MLX's index
    width) covers every prefill length. Its verdict is kept with the other
    first-use proofs, so a Mac checks a class once, not once a prompt length.
    """

    top_k, hidden = int(block.top_k), int(x.shape[-1])
    index = "int64" if rows * top_k * hidden > _INT32_MAX else "int32"
    return (top_k, hidden, str(x.dtype), str(scores.dtype), index)


def _fail(key: tuple, reason: str, checked) -> None:
    checked[key] = False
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
        if (getattr(self, "sharding_group", None) is not None or not _prefill_phase()
                or not switched_on() or not launch_cuts.requested(CUT)):
            return stock(self, x)
        from mtplx.moe_sorted_gather import switch_glu_sorted

        inds, scores = _routing(self, x)
        key = _shape_class(self, x, scores, int(inds.size) // int(self.top_k))
        proofs, checked = getattr(self, "_mtplx_prefill_combine_policy", (None, _CHECKED))
        sorted_out = None if checked.get(key) is False else switch_glu_sorted(self.switch_mlp, x, inds)
        if sorted_out is None:
            # The stock tail on the routing already computed: what the stock
            # block does at this width, without routing twice.
            _STATS["stock_forwards"] += 1
            launch_cuts.declined(CUT, "first-use decline" if checked.get(key) is False else "unsorted expert rows")
            y = self.switch_mlp(x, inds)
            return (y * scores[..., None]).sum(axis=-2) + _shared(self, x)
        out = reference = None
        if key not in checked:
            def check():
                nonlocal out, reference
                _STATS["checks"] += 1
                out = _combined_tail(self, x, inds, scores, sorted_out)
                if out is None:
                    return None, "the combine kernel does not cover this layout"
                reference = stock(self, x)
                mx.eval(out, reference)
                return (True, None) if _same_bits(out, reference) else (None, "first combined forward differs from the stock block")

            try:
                _, why = proofs.decide(CUT, key, check) if proofs is not None else check()
            except Exception as exc:  # a standalone call without a proof cache
                why = f"{type(exc).__name__}: {exc}"
            launch_cuts.model_verdict(CUT, why)
            if why:
                _fail(key, why, checked)
                return reference if reference is not None else stock(self, x)
            checked[key] = True
            print(f"[moe-prefill-combine] on for {key}: stock bits verified", file=sys.stderr, flush=True)
        if out is None:
            out = _combined_tail(self, x, inds, scores, sorted_out)
        if out is None:
            _STATS["stock_forwards"] += 1
            launch_cuts.declined(CUT, "sorted operand layout")
            y = self.switch_mlp(x, inds)
            return (y * scores[..., None]).sum(axis=-2) + _shared(self, x)
        _STATS["combined_forwards"] += 1
        launch_cuts.engaged(CUT)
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


def install(model: Any, *, proofs=None) -> dict[str, Any]:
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
    if not switched_on() or not launch_cuts.requested(CUT):
        return {"installed": 0, "reason": "switched_off"}
    walk = getattr(model, "named_modules", None)
    if not callable(walk):
        return {"installed": 0, "reason": "no_module_tree"}
    combined = _combined_class()
    policy = (proofs, {})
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
        if proofs is not None and isinstance(module, CombinedPrefillSparseMoeBlock):
            object.__setattr__(module, "_mtplx_prefill_combine_policy", policy)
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
