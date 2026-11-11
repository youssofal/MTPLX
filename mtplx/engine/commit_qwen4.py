"""The commit of a rejected verify window, replayed by the native executor.

A Flash-Next (qwen4_exp) round that rejects a draft commits the kept rows:
each recurrent layer replays its gated-delta update over them from the state
before the verify and the rows the verify captured, and keeps the tail of its
convolution input (``Qwen4ExpTextModel.commit_verified_window``). The model
builds that as a lazy MLX graph, about six launches a layer, which the next
verify call then has to evaluate before it can start: Python to build it, MLX
to encode it, and a wait.

Those replays are a fixed-shape function of arrays that are all evaluated when
the commit is made, one function for each number of kept rows. So they are a
replay site like the verify step: recorded from the model's own statements,
checked bit for bit on first use, and from then on run as one command buffer
where the commit is made. The model's statements stay the reference and the
fallback: whenever the site does not serve (the switch is off, the module is
missing, a key is warming, being recorded or refused), the model builds its
graph exactly as before.

The n-gram injection of the one layer that carries it is not part of it: it
stages rows on the host inside the call, which a recording would freeze into
the program. It stays the model's (that layer's recurrent state is committed
here with the others).

OFF unless ``MTPLX_NATIVE_ENGINE_COMMIT=1``. Measured on the real pack on 11
November 2026 (window n3i1, 859 rounds): it replayed 567 of 633 commits, bit
for bit, and a round got 0.3 to 0.6 ms SLOWER. A replay is waited for where
the commit is made (0.93 ms: 0.48 on the GPU, 0.35 starting and waking, 0.10
encoding), while MLX runs the same launches under the draft steps and the
next verify call's own wait, where they cost that call 0.1 to 0.2 ms. It goes
on when a row shows it flat or better; until then the lazy graph serves.
"""

from __future__ import annotations

import weakref
from typing import Any, Callable

import os

from .site import ReplaySite, quiet_start

COMMIT = "qwen4.commit"
SWITCH_ENV = "MTPLX_NATIVE_ENGINE_COMMIT"
_ATTRIBUTE = "_mtplx_native_commit_site"


def enabled() -> bool:
    """``MTPLX_NATIVE_ENGINE_COMMIT=1`` (see the module's last paragraph)."""

    return os.environ.get(SWITCH_ENV, "").strip() == "1"


def _output_name(index: int) -> str:
    return f"layer[{index // 2}] {'state' if index % 2 else 'conv tail'}"


def commit_site(model: Any) -> ReplaySite:
    """The site of ``model``'s recurrent commit (one per loaded model)."""

    site = getattr(model, _ATTRIBUTE, None)
    if site is None:
        from .sites_qwen4 import _SITES

        # The captured rows arrive as views of the buffers the verify step
        # wrote them into; the replays only read them.
        # The layers' replays do not depend on one another: the form MLX
        # itself encodes (one concurrent pass, its barriers) lets them overlap
        # on the GPU, where the verify step's serial passes would queue them.
        site = ReplaySite(
            COMMIT,
            output_names=_output_name,
            fence_strided=False,
            dispatch=("concurrent", "recorded"),
        )
        ref = weakref.ref(model)
        site.pin_from(lambda: _parameters(ref()))
        object.__setattr__(model, _ATTRIBUTE, site)
        _SITES.add(site)
    return site


def site_of_runtime(runtime: Any) -> ReplaySite | None:
    """The commit site of a loaded runtime's text model, or None when the
    site is not asked for or the model has no recurrent commit (another
    family)."""

    if not enabled():
        return None
    model = getattr(runtime, "model", None)
    text = getattr(getattr(model, "language_model", None), "model", None)
    if text is None or not callable(getattr(text, "commit_verified_window", None)):
        return None
    return commit_site(text)


def _parameters(model: Any) -> list:
    """The model's weights: the replays read each layer's decay parameters."""

    if model is None:
        return []
    from mlx.utils import tree_flatten

    arrays = []
    seen: set[int] = set()
    for _name, value in tree_flatten(model.parameters()):
        if hasattr(value, "nbytes") and id(value) not in seen:
            seen.add(id(value))
            arrays.append(value)
    return arrays


def commit_recurrent(
    model: Any,
    items: list[tuple[Any, tuple, Any]],
    replay: Callable[[Any, tuple, Any], tuple],
    *,
    keep_tokens: int,
    verified_tokens: int,
    committed_tokens: int | None = None,
) -> list[tuple]:
    """``(conv tail, state)`` after the kept rows for every item, in order.

    ``items`` are ``(layer, rows, pre)``: a recurrent layer, the six arrays
    its verify forward captured and its state before the verify.
    ``replay(layer, rows, pre)`` is the model's own lazy replay of one layer.
    ``committed_tokens`` is the length of the answer so far (None: unknown):
    nothing is recorded or checked inside an answer's first tokens.

    When the site serves, the results are evaluated arrays and ``replay`` is
    not called. Otherwise they are ``replay``'s lazy results, and on a call
    the site records or checks they are evaluated here before it returns.
    """

    ticket = None
    inputs: list = []
    site = commit_site(model) if enabled() else None
    if site is not None and not site.declined():
        for _layer, rows, pre in items:
            inputs.extend(rows)
            inputs.extend(pre[:2])
        if all(hasattr(value, "nbytes") for value in inputs):
            key = (int(keep_tokens), int(verified_tokens), len(items))
            ticket = site.begin(
                key,
                inputs,
                quiet=False if committed_tokens is None else quiet_start(committed_tokens),
            )
    if ticket is not None and ticket.native:
        flat = ticket.outputs
    else:
        flat = []
        for layer, rows, pre in items:
            flat.extend(replay(layer, rows, pre))
    if ticket is not None:
        # A recorded or checked call evaluates the model's graph here and
        # closes; a native call closes its times; any other does nothing.
        ticket.finish(flat)
    del inputs
    return [(flat[2 * index], flat[2 * index + 1]) for index in range(len(items))]


__all__ = ["COMMIT", "commit_recurrent", "commit_site", "site_of_runtime"]
