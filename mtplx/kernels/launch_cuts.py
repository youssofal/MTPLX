"""Per-cut admission for model graphs, proposal reads and attention.

A decode round of Flash-Next is a few thousand Metal launches, and more than
half of them are glue between kernels: copies of a slice so the next kernel can
read it flat, a transpose materialised for one consumer, a cast, a
concatenation.  A cut removes such launches by letting a kernel read the layout
it is given, or by folding a small step into its neighbour.  The model graph is
the one place a cut lives, so the MLX path and the native executor (which
replays whatever the graph launches) get the same cut from the same code.

Each cut has a name, an exactness class and a probe:

* class ``A``: every output bit equals the graph before the cut.  Its probe
  runs once on this GPU, on first use, and compares bits against the stock
  path; a difference or a build failure turns the cut off for the process with
  one printed line, and the stock path serves.
* class ``B``: a different proposal with the same target distribution. The
  model-bound checks run on the draft products and the sampled reader.
* class ``C``: float32 summation order or contraction may differ. The
  serving route requires a measured rounding bound and explicit admission.

A new cut is off until it is named.  Registering a class A cut does not turn
it on: only the names in ``DEFAULT_ON`` are on with the switch unset, and a
name enters that set by an edit of this file, after the cut's own proofs and
the model-graph tests are green with it named and after it has given the same
output as the tree without it on a real pack at a fixed seed.

The switch is ``MTPLX_QWEN4_LAUNCH_CUTS``, a comma list:

    unset or ``a``       the default set (``DEFAULT_ON``)
    ``0``                turn all registered cuts off, including the routed draft
                         pieces and long-context verify attention on every GPU
    ``name``, ``+name``  that cut too (a new class A cut, or a class C cut);
                         write ``a,+name`` to keep the default set beside it
    ``-name``            without that cut

``report()`` returns each cut's class, admission, completed forwards and
declines by reason. A routed request receives its own forward counts.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from typing import Callable

ENV = "MTPLX_QWEN4_LAUNCH_CUTS"

_OFF = {"0", "off", "none", "false", "no"}

# name -> (class, what it removes)
CUTS: dict[str, tuple[str, str]] = {}
_PROBES: dict[str, Callable[[], str | None] | None] = {}
_REPLAY_MARKERS: dict[str, tuple[str, ...]] = {}
_REPLAY_COMPONENTS: dict[str, tuple[tuple[str, str], ...]] = {}
_HYBRID_INSTALLERS: dict[str, Callable] = {}
_VERDICT: dict[str, str | None] = {}  # name -> "" (passed) or the reason it is off
_ENGAGED: dict[str, int] = {}
_DECLINED: dict[str, dict[str, int]] = {}
_AT_INSTALL: set[tuple[str, str]] = set()  # the declines made when a load checked a kernel, not at a call
_ANNOUNCED: set[tuple[str, bool]] = set()
#: The admitted cuts that are on with the switch unset.  Every other cut is
#: served only when the switch names it.
#: ``hc_down_split``, ``hc_read_widths``, ``qsa_block_topk``,
#: ``qsa_rows_attend`` and ``qsa_select_widths`` joined on 12 Nov 2026: the
#: same text as the tree without them on Flash-Next Optimized Speed at fixed
#: seeds (a cold 130K prompt, its follow-up turn, six turns of file rewrites
#: at 16K to 24K with a screenshot), each one seen in the recorded programs.
#: ``expert_block`` joined on 17 Nov 2026: the same text as the tree without
#: it on the 35B-A3B Optimized Speed and Optimized Balance packs at a fixed
#: seed (the founder prompt at depths 1 to 3, a 4K rewrite with copy windows,
#: an image turn, plain decode), its four launches seen in the recorded
#: programs of both packs.  It binds blocks of the model library's own class
#: only, so Flash-Next and the other families with a block class of ours load
#: as before.
#: The 20 November hybrid candidates are qualified with their named switches.
#: A 512-token Speed census matched all token IDs but its timing and image turns
#: lost native verify coverage. Restore the defaults only with matching product
#: tokens and stable native programs on Speed, Balance and FP16.
DEFAULT_ON = frozenset(
    {
        "compact_draft_vocabulary",
        "compact_draft_weights",
        "packed_verify_attention",
        "draft_expert_block",
        "sampled_draft_chain",
        "decode_widths",
        "dense_causal_attention",
        "dense_down_residual",
        "dense_gate_up",
        "dense_kv_trim",
        "dense_recurrent_rows",
        "ranked_draft_read",
        "dense_residual_norm",
        "dense_tape_commit",
        "exact_draft_step",
        "exact_proposal_chain",
        "expert_block",
        "gdn_commit",
        "gdn_qkv_view",
        "gdn_rows",
        "hc_down_split",
        "hc_mixer_row",
        "hc_read_widths",
        "hc_v3_pending",
        "moe_draft_row",
        "moe_prefill_combine",
        "moe_one_row",
        "moe_shared",
        "one_read_group",
        "one_read_rows",
        "packed_products",
        "plain_mixers",
        "prompt_attention",
        "prompt_rows",
        "prompt_seen",
        "recurrent_projections",
        "qsa_block_topk",
        "qsa_epilogue",
        "qsa_epilogue_row",
        "qsa_idx_f32",
        "qsa_pooled_inplace",
        "qsa_q_heads",
        "qsa_rows_attend",
        "qsa_select_widths",
        "wide_experts",
        "wide_products",
    }
)


# Non-bit-identical defaults require the founder's class-specific go.
# The shipped ranking passed a million device-support correction draws in
# both head precisions, serial and queued generation, and forced KV rollback
# (tests/test_qwen4_draft_device_chain.py). Compact weights also prove each
# quantized proposal product against its own dense weight before replacement.
ADMITTED_BEYOND_A = {
    "compact_draft_vocabulary": "B",  # Founder, 20 Nov 2026: "the compact vocabulary".
    "compact_draft_weights": "B",     # Founder, 20 Nov 2026: "compact draft weights". Check against dense products.
    "sampled_draft_chain": "B",       # Founder, 20 Nov 2026: "all that", including the sampled-reader dependency.
    # Founder, 20 Nov 2026: "the long context attention". The portable form
    # checks the target's bits and races its actual verify width on this Mac.
    "packed_verify_attention": "C",
}


def _default(name):
    klass = CUTS.get(name, (None,))[0]
    return name in DEFAULT_ON and klass is not None and (klass == "A" or ADMITTED_BEYOND_A.get(name) == klass)


def register(
    name: str, klass: str, what: str, probe: Callable[[], str | None] | None, *,
    replay_markers: tuple[str, ...] = (), bind_hybrid: Callable | None = None,
    replay_components: tuple[tuple[str, str], ...] = (),
) -> None:
    """Declare a cut.  ``probe`` returns None when the cut is proven here, or why not.

    A missing probe means the proof needs model or request operands.
    Declaring a cut does not turn it on: see ``DEFAULT_ON``.
    """

    if klass not in ("A", "B", "C"):
        raise ValueError(f"launch cut {name}: class must be A, B or C, got {klass!r}")
    CUTS[name] = (klass, what)
    _PROBES[name] = probe
    if replay_markers:
        _REPLAY_MARKERS[name] = tuple("custom_kernel_" + marker for marker in replay_markers)
    else:
        _REPLAY_MARKERS.pop(name, None)
    if replay_components:
        _REPLAY_COMPONENTS[name] = tuple((component, "custom_kernel_" + prefix) for component, prefix in replay_components)
    else:
        _REPLAY_COMPONENTS.pop(name, None)
    if bind_hybrid is not None:
        _HYBRID_INSTALLERS[name] = bind_hybrid
    else:
        _HYBRID_INSTALLERS.pop(name, None)


def hybrid_installers() -> dict[str, Callable]:
    """Model-bound first-use checks requested in this process."""
    load_all()
    return {name: install for name, install in _HYBRID_INSTALLERS.items() if requested(name)}


def replay_counts(steps) -> dict[str, int]:
    """Count each cut's identifying dispatches once when sealing a native program."""
    names = tuple(step.kernel_name for step in steps)
    counts = {}
    for cut, prefixes in _REPLAY_MARKERS.items():
        count = sum(name.startswith(prefixes) for name in names)
        if count:
            counts[cut] = count
    for components in _REPLAY_COMPONENTS.values():
        for component, prefix in components:
            if count := sum(name.startswith(prefix) for name in names):
                counts[component] = count
    return counts


_SWITCHES: dict[str | None, tuple[bool, bool, dict[str, bool]]] = {}


def _switch(raw: str | None) -> tuple[bool, bool, dict[str, bool]]:
    """(all off, default set kept, named overrides) for one value of the switch, the last naming winning."""

    parsed = _SWITCHES.get(raw)
    if parsed is None:
        tokens = [token.strip() for token in (raw or "a").strip().lower().split(",") if token.strip()]
        named: dict[str, bool] = {}
        for token in tokens:
            named[token[1:] if token[:1] in "+-" else token] = token[:1] != "-"
        parsed = (any(token in _OFF for token in tokens), "a" in tokens or not tokens, named)
        if len(_SWITCHES) < 64:
            _SWITCHES[raw] = parsed
    return parsed


def requested(name: str) -> bool:
    """What the switch says about ``name``. The switch is read per call (tests flip it); each value is parsed once."""

    off, keep_default, named = _switch(os.environ.get(ENV))
    if off:
        return False
    return named.get(name, _default(name) and keep_default)


def named(name: str) -> bool:
    """True only when the switch names ``name`` itself (``name`` or ``+name``); the default set does not count.

    For a cell narrower than the cut's own default (one precision, one model, one
    context range) that a measurement kept off: the cut serves there only when asked for."""

    off, _, names = _switch(os.environ.get(ENV))
    return not off and names.get(name, False)


def on_gpu() -> bool:
    """True when arrays are made on the GPU by default (what every serving process does)."""

    import mlx.core as mx

    try:
        return bool(mx.metal.is_available()) and mx.default_device() == mx.gpu
    except Exception:  # noqa: BLE001 - no Metal: the stock path serves
        return False


def serves(name: str) -> bool:
    """True when ``name`` is asked for and proven on this GPU (probing once).

    A cut is a Metal kernel proven against the chain the GPU runs, and some
    read tables of that chain's own results (a gate's sigmoid at every input).
    With another default device the stock chain is another lowering (the CPU's
    sigmoid differs from the GPU's fused one at 777 of 65,536 bfloat16 inputs),
    so nothing is served, probed or remembered there: a table made on the CPU
    must never reach a later GPU forward of the same process.
    """

    if name not in CUTS or not requested(name):
        return False
    if not on_gpu():
        return False
    if _PROBES[name] is None:  # A proof on a bound model or request supplies the verdict.
        return _VERDICT.get(name) == ""
    if name not in _VERDICT:
        try:
            why = _PROBES[name]()
        except Exception as exc:  # noqa: BLE001 - a probe that cannot run leaves the stock path serving
            why = f"probe raised {type(exc).__name__}: {exc}"
        _VERDICT[name] = "" if why is None else str(why)
        _announce(name)
    return _VERDICT[name] == ""


def model_verdict(name: str, reason: str | None) -> bool:
    """Publish a model-bound proof. A partially served cut keeps each rejected shape's reason."""
    if reason:
        declined(name, reason, at_install=True)
        if _VERDICT.get(name) != "":
            _VERDICT[name] = reason
            _announce(name)
        return False
    _VERDICT[name] = ""
    _announce(name)
    return True


# The tensor-unit prefill recurrence (``mtplx/kernels/gdn_recurrence_wide.py``)
# is not a cut here: it is the parent's own class C route, on for tensor-unit
# Macs and off on M1 to M4 exactly as the parent ships it, under its own switch
# ``MTPLX_GDN_WIDE_RECURRENCE``. Listed here it read "not default" while it
# served, and ``0`` below would have taken a shipped route away from "the
# shipped graph" (``mtplx/engine/switches.py``).
for _name, _klass, _what in (
    ("moe_prefill_combine", "A", "unsort and combine the expert prefill rows in one launch"),
    ("packed_verify_attention", "C", "use the portable packed verify kernel above its measured threshold"),
    ("draft_expert_block", "A", "run a proven expert block in the draft layer"),
    ("compact_draft_weights", "B", "pack only the proposal's floating-point products"),
    ("compact_draft_vocabulary", "B", "read only the ranked proposal rows"),
    ("sampled_draft_chain", "B", "queue sampled proposals and confirm them against the host distribution"),
):
    register(_name, _klass, _what, None)


def _announce(name: str) -> None:
    decision = (name, _VERDICT.get(name) == "")
    if decision in _ANNOUNCED or name not in CUTS:
        return
    _ANNOUNCED.add(decision)
    klass, what = CUTS[name]
    why = _VERDICT.get(name)
    if why == "":
        print(f"[mtplx] launch cut {name} on (class {klass}): {what}", flush=True)
    else:
        print(f"[mtplx] launch cut {name} off, stock path serves: {why}", flush=True)


_FORWARD_CUTS = ContextVar("mtplx_forward_cuts", default=None)
_REQUEST_CUTS = ContextVar("mtplx_request_cuts", default=None)
_TRACED_FORWARDS = ContextVar("mtplx_traced_forwards", default=None)


def counts_hybrid(runtime) -> bool:
    return bool(getattr(runtime, "routed_moe_lane", False) or getattr(runtime, "dense_verify_default", False))


def counted_request(fn):
    """Carry just this generation's serving counters through its stats, including overlapping requests."""
    @wraps(fn)
    def run(rt, *args, **kwargs):
        if not counts_hybrid(rt) or _REQUEST_CUTS.get() is not None:
            return fn(rt, *args, **kwargs)
        counts = {}
        token = _REQUEST_CUTS.set(counts)
        try:
            result = fn(rt, *args, **kwargs)
            result.stats.launch_cuts = counts
            return result
        finally:
            _REQUEST_CUTS.reset(token)
    return run


def _request_entry(name):
    counts = _REQUEST_CUTS.get()
    return counts.setdefault(name, {"engaged": 0, "declined": {}}) if counts is not None else None


@dataclass
class ForwardRoutes:
    used: set[str] = field(default_factory=set)
    refused: set[tuple[str, str]] = field(default_factory=set)

    def publish(self):
        for name in self.used:
            engaged(name)
        for name, reason in self.refused:
            declined(name, reason)


@contextmanager
def capture_forward():
    """Collect the cuts and refusals of one graph, to count when it actually serves."""
    routes = ForwardRoutes()
    token = _FORWARD_CUTS.set(routes)
    try:
        yield routes
    finally:
        _FORWARD_CUTS.reset(token)


def engagement_count(name: str) -> int:
    """Published engagements without building the full diagnostic report."""
    return _ENGAGED.get(name, 0)


def engaged(name: str, count: int = 1) -> None:
    """Count completed forwards served, once per cut even if many layers use it."""
    pending = _FORWARD_CUTS.get()
    if pending is not None:
        pending.used.add(name)
    else:
        _ENGAGED[name] = _ENGAGED.get(name, 0) + int(count)
        entry = _request_entry(name)
        if entry is not None:
            entry["engaged"] += int(count)


@contextmanager
def trace_forwards(sequence):
    """Remember each dependent draft forward in a fixed-shape compiled chain."""
    sequence.clear()
    token = _TRACED_FORWARDS.set(sequence)
    try:
        yield
    finally:
        _TRACED_FORWARDS.reset(token)


def counted_forward(fn):
    """Account for an ordinary routed-trunk forward. An enclosing trace owns its receipt."""
    @wraps(fn)
    def run(rt, *args, **kwargs):
        trace = _TRACED_FORWARDS.get()
        if not counts_hybrid(rt) or (trace is None and _FORWARD_CUTS.get() is not None):
            return fn(rt, *args, **kwargs)
        with capture_forward() as routes:
            result = fn(rt, *args, **kwargs)
        if trace is None:
            routes.publish()
        else:
            trace.append(routes)
        return result
    return run


def declined(name: str, reason: str, *, at_install=False) -> None:
    """Count a call the cut could have served and did not, with the reason."""

    pending = _FORWARD_CUTS.get()
    if pending is not None and not at_install:
        pending.refused.add((name, reason))
        return
    bucket = _DECLINED.setdefault(name, {})
    bucket[reason] = bucket.get(reason, 0) + 1
    if at_install or reason.startswith("install"):
        _AT_INSTALL.add((name, reason))
    entry = None if at_install else _request_entry(name)
    if entry is not None:
        reasons = entry["declined"]
        reasons[reason] = reasons.get(reason, 0) + 1


def refused() -> dict[str, list[str]]:
    """What this Mac refused when it checked our kernels, by name, with the reasons: the one place to look when a
    Mac is slower than its kind. Another compiled kernel serves in each case."""

    out = {name: [why] for name, why in _VERDICT.items() if why and requested(name)}
    for name, why in sorted(_AT_INSTALL):
        if why not in out.setdefault(name, []):
            out[name].append(why)
    return out


def report() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for name, (klass, what) in sorted(CUTS.items()):
        verdict = _VERDICT.get(name)
        out[name] = {
            "class": klass,
            "default": _default(name),
            "what": what,
            "requested": requested(name),
            "proven": None if verdict is None else verdict == "",
            "off_reason": verdict or None,
            "engaged": _ENGAGED.get(name, 0),
            "declined": dict(_DECLINED.get(name, {})),
        }
    return out


#: Modules that register a cut when imported.
HOMES = (
    "mtplx.kernels.gdn_conv_norm",
    "mtplx.kernels.gdn_rows_fused",
    "mtplx.kernels.gdn_commit",
    "mtplx.kernels.qwen4_m4_rope",
    "mtplx.kernels.qsa_epilogue",
    "mtplx.kernels.qsa_indexer_prepare",
    "mtplx.kernels.moe_shared",
    "mtplx.kernels.moe_rows",
    "mtplx.kernels.qsa_pooled_row",
    "mtplx.kernels.qsa_rows_attend",
    "mtplx.kernels.qsa_block_topk",
    "mtplx.kernels.hc_verify_read",
    "mtplx.kernels.plain_mixers",
    "mtplx.kernels.hyper_connection_v3",
    "mtplx.kernels.qsa_verify_select",
    "mtplx.kernels.topk_select",
    "mtplx.kernels.qsa_draft_rows",
    "mtplx.kernels.expert_block",
    "mtplx.kernels.expert_block.live_tiles",
    "mtplx.kernels.expert_block.v3_panel",
    "mtplx.kernels.v3_affine_panel",
    "mtplx.kernels.v3_dense_mlp",
    "mtplx.kernels.recurrent_projections",
    "mtplx.kernels.recurrent_rows",
    "mtplx.kernels.dense_causal_attention",
    "mtplx.kernels.dense_mlp",
    "mtplx.kernels.ranked_draft_read",
    "mtplx.kernels.dense_kv_trim",
    "mtplx.kernels.dense_tape_commit",
    "mtplx.kernels.residual_norm",
    "mtplx.kernels.attention_verify",
    "mtplx.kernels.draft_input_norms",
    "mtplx.kernels.draft_step",
    "mtplx.kernels.proposal_chain",
    "mtplx.kernels.wide_attention",
    "mtplx.kernels.verify_head",
    "mtplx.kernels.history_rows",
    "mtplx.kernels.token_embedding",
    "mtplx.kernels.gdn_deferred_verify",
    "mtplx.kernels.moe_grouped_verify",
    "mtplx.kernels.moe_wide",
    "mtplx.kernels.wide_experts",
    "mtplx.kernels.wide_products",
    "mtplx.kernels.nemochonk_trunk",
    "mtplx.kernels.one_read_group",
    "mtplx.kernels.packed_products",
    "mtplx.kernels.qsa_group_attend",
    "mtplx.kernels.kv_int8_nax_attend",
)


def load_all() -> None:
    """Import every module that registers a cut."""

    import importlib

    for home in HOMES:
        importlib.import_module(home)


#: Cuts that only a dense Qwen trunk (3.5, 3.6, 3.8) can use. Its own install proves them.
DENSE_TRUNK = frozenset({
    "dense_causal_attention", "dense_down_residual", "dense_gate_up", "dense_kv_trim", "dense_residual_norm",
    "dense_tape_commit", "ranked_draft_read",
})


def prove_all() -> dict[str, dict]:
    """Run every requested cut's probe now, and report.

    Called where a Qwen4 model is installed, outside any trace: the first round
    then finds each verdict made and each kernel built.  A cut first met
    anywhere else still proves itself on first use, so the ones no Qwen4 model
    has a layer for (``DENSE_TRUNK``) do not hold up its start.
    """

    load_all()
    for name in sorted(CUTS.keys() - DENSE_TRUNK):
        serves(name)
    return report()


#: The fused lanes of the 4-row verify forward at every other decode width:
#: plain decode's one row and the 2 to 8 rows of the other draft depths.  The
#: name is the switch and the counter; the proof is each lane's own, per width
#: and per context, against the stock chain on the model's weights at install
#: (``hc_verify_read.extend``, ``qsa_verify_select.extend``, the expert lane's
#: install).  A width a lane cannot prove keeps the stock chain there and is
#: counted under ``declined``.
WIDTHS_CUT = "decode_widths"
DECODE_WIDTHS = (1, 2, 3, 4, 5, 6, 7, 8)


def dense_widths() -> tuple[int, ...]:
    """Widths proved at bind for the dense hybrid's cuts."""
    return DECODE_WIDTHS if requested(WIDTHS_CUT) else (4,)


#: Where a decode forward runs.  A lane's kernels are the same in all three;
#: what differs is which lowering of a sigmoid gate the stock chain takes
#: there, so a lane proves each context on its own and keeps a list of widths
#: for each.
#:
#: * ``compiled``: inside a compiled step body (the verify step at any width);
#:   gates fuse with their neighbours (fast ``exp``).
#: * ``eager_verify``: the eager verify forward (phase ``decode_verify``),
#:   whose gates take the same fused expressions.
#: * ``eager_plain``: the eager one-row decode forward (phase ``ar_decode``,
#:   what plain decode runs), whose gates are standalone sigmoids.
COMPILED = "compiled"
EAGER_VERIFY = "eager_verify"
EAGER_PLAIN = "eager_plain"
CONTEXTS = (COMPILED, EAGER_VERIFY, EAGER_PLAIN)


_TRACED_BODY: ContextVar[bool] = ContextVar("mtplx_launch_cuts_traced_body", default=False)


@contextmanager
def traced_body():
    """Mark a function body that ``mx.compile`` is tracing.

    The model's compiled decode runs (contiguous GDN layers at 1 to 4 rows)
    are traced outside ``compiled_step_body``, but what they replay is a
    compiled graph: gates fuse there whatever the phase was when the trace
    was made.  Inside this scope ``call_context`` answers ``compiled``.
    """

    token = _TRACED_BODY.set(True)
    try:
        yield
    finally:
        _TRACED_BODY.reset(token)


def call_context():
    """Which of ``CONTEXTS`` this call is in, or None (prefill and everything else)."""

    from mtplx.attention_context import current_attention_phase
    from mtplx.compile_state import in_compiled_step_body

    if in_compiled_step_body() or _TRACED_BODY.get():
        return COMPILED
    phase = current_attention_phase()
    if phase == "decode_verify":
        return EAGER_VERIFY
    if phase == "ar_decode":
        return EAGER_PLAIN
    return None
register(
    WIDTHS_CUT,
    "A",
    "the verify forward's fused lanes at 1 to 8 rows (plain decode and every draft depth), not only at 4",
    lambda: None,
)


def note_width(rows: int, *, base: bool = False) -> None:
    """Count a lane serving at a decode width the four-row forward did not have.

    ``base`` is True for the shipped case (four rows in a compiled step), which
    is not this cut's.
    """

    if not base and int(rows) in DECODE_WIDTHS:
        _ENGAGED[WIDTHS_CUT] = _ENGAGED.get(WIDTHS_CUT, 0) + 1


def reset_for_tests() -> None:
    _VERDICT.clear()
    _ENGAGED.clear()
    _DECLINED.clear()
    _AT_INSTALL.clear()
    _ANNOUNCED.clear()


def bits_equal(a, b) -> bool:
    """Same shape, same dtype, same bytes."""

    import mlx.core as mx

    if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
        return False
    if a.size == 0:
        return True
    unsigned = {1: mx.uint8, 2: mx.uint16, 4: mx.uint32, 8: mx.uint64}[a.dtype.size]
    left = a if a.dtype == mx.bool_ else a.view(unsigned)
    right = b if b.dtype == mx.bool_ else b.view(unsigned)
    return bool(mx.all(left == right).item())
