"""Width- and context-specific first-use checks for independent verify operations."""

from collections import Counter
from dataclasses import dataclass
from functools import partial
import logging
import time

import mlx.core as mx

from . import launch_cuts
from .expert_block.products import same
from .first_use import Mismatch


@dataclass
class HybridModel:
    runtime: object
    model: object
    config: dict
    text: object
    layers: tuple
    attentions: tuple
    proofs: object


def install_hybrid(runtime, config, path, *, proofs=None):
    """Run the registered model-bound checks once on a loaded hybrid trunk."""
    from mtplx.backends import signature
    from mtplx.attention_split import _full_attention_layers
    from .first_use import ProofCache

    installers = launch_cuts.hybrid_installers()
    if not installers:
        return None
    family = signature.family(config)
    reason = None
    if family == signature.QWEN3_5:
        if getattr(runtime, "dense_verify_default", False):
            # Only the dense stream's verified defaults apply. Other hybrid cuts
            # can be qualified explicitly without changing the served defaults.
            admitted = {
                "recurrent_projections",
                "dense_recurrent_rows",
                "exact_draft_step",
                "exact_proposal_chain",
            }
            installers = {name: fn for name, fn in installers.items()
                          if name != "recurrent_rows" and (name in admitted or launch_cuts.named(name))}
        else:
            reason = "dense geometry or tensor packing is outside the proven verify scope"
    else:
        installers.pop("dense_recurrent_rows", None)
    if not launch_cuts.on_gpu():
        reason = "the hybrid Metal kernels require a GPU"
    elif family not in (signature.QWEN3_5, signature.QWEN3_5_MOE):
        reason = "the loaded trunk has a different attention and recurrence contract"
    log = logging.getLogger(__name__)
    if reason:
        for name in installers:
            launch_cuts.declined(name, reason)
        log.info("Hybrid cuts %s declined for %s (%s)", ", ".join(installers), family, reason)
        return None
    started = time.perf_counter()
    proofs = proofs if proofs is not None else ProofCache.for_pack(path)
    model = runtime.model
    text = getattr(model, "language_model", model)
    layers = tuple(getattr(getattr(text, "model", text), "layers", ()))
    target = HybridModel(runtime, model, config, text, layers, tuple(_full_attention_layers(model)), proofs)
    before = launch_cuts.report()
    for install in dict.fromkeys(installers.values()):
        install(target)
    after = launch_cuts.report()
    declines = {name: count for name in installers if (
        count := sum(after[name]["declined"].values()) - sum(before[name]["declined"].values()))}
    races = {name: dict(Counter(r["decision"] for r in records)) for name in installers
             if (records := proofs.race_report(name))}
    log.info(
        "Hybrid kernel proof %.3f s, %d checked, %d cached, cuts %s, declined %s, GPU races %s",
        time.perf_counter() - started, proofs.checks, proofs.hits, ", ".join(installers), declines, races,
    )
    return proofs


def proven_widths(name, shape, modules, stock, candidate, inputs, proofs, *, widths=launch_cuts.DECODE_WIDTHS):
    """Admit structurally fewer norm launches after comparing both endpoint layers."""
    allowed = set()
    endpoints = [modules[0]] if len(modules) == 1 else [modules[0], modules[-1]]
    for rows in widths:
        for context in (launch_cuts.COMPILED, launch_cuts.EAGER_VERIFY):
            def arm(fn, module):
                bound = partial(fn, module)
                return mx.compile(bound) if context == launch_cuts.COMPILED else bound

            def prove():
                cases = inputs(modules[0], rows)
                for endpoint, module in enumerate(endpoints):
                    before, after = arm(stock, module), arm(candidate, module)
                    for case, values in enumerate(cases):
                        expected, actual = before(*values), after(*values)
                        if actual is None or len(expected) != len(actual):
                            return None, "the normalization did not return the stock output layout"
                        mx.eval(expected, actual)
                        for index, (a, b) in enumerate(zip(expected, actual)):
                            if not same(a, b):
                                return None, Mismatch(f"endpoint {endpoint}, case {case}, output {index} differs")
                return True, None

            plan, reason = proofs.decide(name, [1, *shape, rows, context], prove)
            if plan:
                allowed.add((rows, context))
            else:
                launch_cuts.declined(name, f"install, {rows} rows, {context}: {reason}")
    return frozenset(allowed)


def applies(name, widths, x, *, streams=1, count=True):
    if widths is None or not launch_cuts.requested(name):
        return False
    context = launch_cuts.call_context()
    if context not in (launch_cuts.COMPILED, launch_cuts.EAGER_VERIFY):
        return False
    if x.ndim != 3 or x.shape[0] != streams:
        if count:
            launch_cuts.declined(name, f"verify requires {streams} independent streams")
        return False
    if (x.shape[1], context) not in widths:
        if count:
            launch_cuts.declined(name, f"{x.shape[1]} rows, {context}: width did not pass its first-use check")
        return False
    return True
