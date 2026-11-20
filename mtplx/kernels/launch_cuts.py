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

``report()`` is the receipt: per cut its class, whether it was asked for, the
probe's verdict, how many times it was built into a graph and how many times
it declined, by reason.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable

ENV = "MTPLX_QWEN4_LAUNCH_CUTS"

_OFF = {"0", "off", "none", "false", "no"}

# name -> (class, what it removes)
CUTS: dict[str, tuple[str, str]] = {}
_PROBES: dict[str, Callable[[], str | None] | None] = {}
_REPLAY_MARKERS: dict[str, tuple[str, ...]] = {}
_VERDICT: dict[str, str | None] = {}  # name -> "" (passed) or the reason it is off
_ENGAGED: dict[str, int] = {}
_DECLINED: dict[str, dict[str, int]] = {}
_ANNOUNCED: set[str] = set()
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
DEFAULT_ON = frozenset(
    {
        "packed_verify_attention",
        "draft_expert_block",
        "decode_widths",
        "draft_input_norms",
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
        "recurrent_projections",
        "recurrent_rows",
        "residual_norm",
        "verify_attention_projections",
        "verify_expert_grids",
        "verify_expert_widths",
        "verify_head_offsets",
        "verify_recurrent_widths",
        "verify_qk_norm",
        "verify_qk_rotary",
        "verify_wide_attention",
        "qsa_block_topk",
        "qsa_epilogue",
        "qsa_epilogue_row",
        "qsa_idx_f32",
        "qsa_pooled_inplace",
        "qsa_q_heads",
        "qsa_rows_attend",
        "qsa_select_widths",
    }
)


# A non-bit-identical cut also needs its class-specific go. The 20 Nov go for
# "the long context attention" retains the established tensor-unit route.
# Default portable admission requires real 8K, 16K and 64K teacher-forced rows.
# The 20 Nov go for "the compact vocabulary, compact draft weights ... all that"
# includes the sampled reader. They enter DEFAULT_ON after the empirical law passes.
ADMITTED_BEYOND_A = {
    "packed_verify_attention": "C",
    "compact_draft_vocabulary": "B",
    "compact_draft_weights": "B",
    "sampled_draft_chain": "B",
}


def _default(name):
    klass = CUTS.get(name, (None,))[0]
    return name in DEFAULT_ON and klass is not None and (klass == "A" or ADMITTED_BEYOND_A.get(name) == klass)


def register(
    name: str, klass: str, what: str, probe: Callable[[], str | None] | None, *, replay_markers: tuple[str, ...] = ()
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


def replay_counts(steps) -> dict[str, int]:
    """Count each cut's identifying dispatches once when sealing a native program."""
    names = tuple(step.kernel_name for step in steps)
    counts = {}
    for cut, prefixes in _REPLAY_MARKERS.items():
        count = sum(name.startswith(prefixes) for name in names)
        if count:
            counts[cut] = count
    return counts


def requested(name: str) -> bool:
    """What the switch says about ``name`` (read per call: tests flip it)."""

    raw = (os.environ.get(ENV) or "a").strip().lower()
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    if any(token in _OFF for token in tokens):
        return False
    on = _default(name) and ("a" in tokens or not tokens)
    for token in tokens:
        if token in (name, "+" + name):
            on = True
        elif token == "-" + name:
            on = False
    return on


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
        declined(name, reason)
        if _VERDICT.get(name) != "":
            _VERDICT[name] = reason
        return False
    _VERDICT[name] = ""
    return True


for _name, _klass, _what in (
    ("moe_prefill_combine", "A", "unsort and combine the expert prefill rows in one launch"),
    ("gdn_prefill_recurrence", "C", "process several recurrent state rows in one SIMD group at prefill"),
    ("packed_verify_attention", "C", "use the portable packed verify kernel above its measured threshold"),
    ("draft_expert_block", "A", "run a proven expert block in the draft layer"),
    ("compact_draft_weights", "B", "pack only the proposal's floating-point products"),
    ("compact_draft_vocabulary", "B", "read only the ranked proposal rows"),
    ("sampled_draft_chain", "B", "queue sampled proposals and confirm them against the host distribution"),
):
    register(_name, _klass, _what, None)


def _announce(name: str) -> None:
    if name in _ANNOUNCED:
        return
    _ANNOUNCED.add(name)
    klass, what = CUTS[name]
    why = _VERDICT.get(name)
    if why == "":
        print(f"[mtplx] launch cut {name} on (class {klass}): {what}", flush=True)
    else:
        print(f"[mtplx] launch cut {name} off, stock path serves: {why}", flush=True)


def engaged(name: str, count: int = 1) -> None:
    """Count a graph that was built with the cut (trace time or eager call)."""

    _ENGAGED[name] = _ENGAGED.get(name, 0) + int(count)


def declined(name: str, reason: str) -> None:
    """Count a call the cut could have served and did not, with the reason."""

    bucket = _DECLINED.setdefault(name, {})
    bucket[reason] = bucket.get(reason, 0) + 1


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
    "mtplx.kernels.hyper_connection_v3",
    "mtplx.kernels.qsa_verify_select",
    "mtplx.kernels.topk_select",
    "mtplx.kernels.qsa_draft_rows",
    "mtplx.kernels.expert_block",
    "mtplx.kernels.expert_block.live_tiles",
    "mtplx.kernels.expert_block_wide",
    "mtplx.kernels.recurrent_projections",
    "mtplx.kernels.recurrent_rows",
    "mtplx.kernels.residual_norm",
    "mtplx.kernels.attention_verify",
    "mtplx.kernels.draft_input_norms",
    "mtplx.kernels.draft_step",
    "mtplx.kernels.proposal_chain",
    "mtplx.kernels.wide_attention",
    "mtplx.kernels.verify_head",
)


def load_all() -> None:
    """Import every module that registers a cut."""

    import importlib

    for home in HOMES:
        importlib.import_module(home)


def prove_all() -> dict[str, dict]:
    """Run every requested cut's probe now, and report.

    Called where the model is installed, outside any trace: the first round
    then finds each verdict made and each kernel built.  A cut first met
    anywhere else still proves itself on first use.
    """

    load_all()
    for name in sorted(CUTS):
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
