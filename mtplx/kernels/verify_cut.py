"""Width- and context-specific first-use checks for independent verify operations."""

from functools import partial

import mlx.core as mx

from . import launch_cuts
from .expert_block.products import same
from .first_use import gpu_minima


def proven_widths(name, shape, modules, stock, candidate, inputs, proofs, *, weights):
    """Check the actual norm weights at both ends of this geometry and race the proven operation."""
    allowed = set()
    endpoints = [modules[0]] if len(modules) == 1 else [modules[0], modules[-1]]
    for rows in launch_cuts.DECODE_WIDTHS:
        for context in (launch_cuts.COMPILED, launch_cuts.EAGER_VERIFY):
            def arm(fn, module):
                bound = partial(fn, module)
                return mx.compile(bound) if context == launch_cuts.COMPILED else bound

            def prove():
                cases = inputs(modules[0], rows)
                for module in endpoints:
                    before, after = arm(stock, module), arm(candidate, module)
                    for values in cases:
                        expected, actual = before(*values), after(*values)
                        mx.eval(expected, actual)
                        if len(expected) != len(actual) or not all(same(a, b) for a, b in zip(expected, actual)):
                            return None, "output bits differ"
                return True, None

            def race(_):
                module = endpoints[0]
                return gpu_minima(arm(stock, module), arm(candidate, module), list(inputs(module, rows)[0]),
                                  pinned=weights(module))

            plan, reason = proofs.decide(name, [1, *shape, rows, context], prove, race=race)
            if plan:
                allowed.add((rows, context))
            else:
                launch_cuts.declined(name, f"install, {rows} rows, {context}: {reason}")
    return frozenset(allowed)


def applies(name, widths, x):
    if widths is None or not launch_cuts.requested(name):
        return False
    context = launch_cuts.call_context()
    if context not in (launch_cuts.COMPILED, launch_cuts.EAGER_VERIFY):
        return False
    if x.ndim != 3 or x.shape[0] != 1:
        launch_cuts.declined(name, "verify requires a single batch of rows")
        return False
    if (x.shape[1], context) not in widths:
        launch_cuts.declined(name, f"{x.shape[1]} rows, {context}: width did not pass its first-use check")
        return False
    return True
