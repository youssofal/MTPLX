"""The compact-table guard: a request whose text keeps leaving the compact
proposal table drafts from the full head, and comes back when it returns.

Class B either way: the target decides every token, so greedy text is the same
with the guard on or off; only how many proposals land changes.
"""

from __future__ import annotations

import gc
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx import compact_vocab_guard as guard_module
from mtplx.sampling import SamplerConfig

VOCAB = 96
TABLE = np.arange(VOCAB // 2, dtype=np.int64)  # the "compact table": the first half of the rows


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in ("", "_WINDOW", "_ENTER", "_EXIT", "_MIN_OBSERVED"):
        monkeypatch.delenv(guard_module.ENV + name, raising=False)
    monkeypatch.delenv("MTPLX_DROP_EVENTS", raising=False)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")  # it would copy this model's repeated words, not draft them
    guard_module.reset_for_tests()
    yield
    guard_module.reset_for_tests()


def _mask():
    mask = np.zeros(VOCAB, dtype=bool)
    mask[TABLE] = True
    return mask


def _guard(**kw):
    params = dict(window=64, enter=0.10, exit=0.02, min_observed=32)
    params.update(kw)
    return guard_module.Guard(_mask(), **params)


IN, OUT = 3, VOCAB - 3  # one token inside the table, one outside


def test_text_inside_the_table_never_moves_the_request():
    g = _guard()
    tokens = []
    for _ in range(300):
        tokens.append(IN)
        assert not g.observe(tokens)
    assert not g.full and not guard_module.full_head()
    # One stray token in a window is far below the share that moves a request.
    tokens += [OUT] + [IN] * 40
    g.observe(tokens)
    assert not g.full and g.report()["switches_to_full"] == 0


def test_text_outside_the_table_moves_the_request_and_recovery_brings_it_back():
    g = _guard()
    tokens = [IN] * 40
    g.observe(tokens)
    tokens += [OUT, IN, IN] * 4  # 4 outside of 52: 7.7%, below the 10% that moves it
    assert not g.observe(tokens)
    tokens += [OUT]  # 5 of 53: 9.4%
    assert not g.observe(tokens)
    tokens += [OUT]  # 6 of 54: 11.1%
    assert g.observe(tokens) and g.full and guard_module.full_head()
    assert g.report()["first_switch_at_token"] == 54
    # Back only once a whole window is at or below 2% outside.
    tokens += [IN] * 62
    assert not g.observe(tokens) and g.full
    tokens += [IN] * 2
    assert g.observe(tokens) and not g.full and not guard_module.full_head()
    report = g.close()
    assert (report["switches_to_full"], report["switches_to_compact"], report["head_at_end"]) == (1, 1, "compact")
    assert guard_module.totals()["requests_on_full_head"] == 1


def test_a_prompt_in_another_script_starts_the_request_on_the_full_head():
    g = _guard()
    assert g.seed([OUT, IN] * 40) and g.full and guard_module.full_head()
    report = g.close()
    assert report["seeded_full"] and report["switches_to_full"] == 0
    assert guard_module.totals()["seeded_full"] == 1 and not guard_module.full_head()


def test_a_request_that_raises_leaves_no_guard_behind():
    g = _guard()
    g.seed([OUT] * 64)
    assert guard_module.full_head()
    del g  # a request that raised before close(): its frame and guard are gone
    gc.collect()
    assert not guard_module.full_head()


def test_a_draft_step_reads_the_full_head_only_while_the_guard_says_so():
    """The model's forward and the compiled steps ask the same function."""
    text = SimpleNamespace(_mtplx_draft_lm_head="table", _mtplx_frspec_draft_head="table", _mtplx_frspec_saved_head="full")
    guard = guard_module.Guard(_mask(), window=64, enter=0.1, exit=0.02, min_observed=32)
    assert guard_module.draft_head(text) == "table"
    guard.full = True
    assert guard_module.draft_head(text) == "full"
    text._mtplx_draft_lm_head = "a head of the user's own"
    assert guard_module.draft_head(text) == "a head of the user's own"
    assert guard_module.draft_head(SimpleNamespace()) is None
    text._mtplx_draft_lm_head = "table"
    guard.close()
    assert guard_module.draft_head(text) == "table"


def test_the_next_request_without_a_table_starts_clear():
    g = _guard()
    g.seed([OUT] * 64)
    guard_module.clear()
    assert not guard_module.full_head()
    del g


def _text(compact=True, full=True):
    text = SimpleNamespace()
    head = SimpleNamespace(_host_ids=TABLE, _vocab_rows=VOCAB, _ranked_digest="table")
    if compact:
        text._mtplx_frspec_draft_head = head
        text._mtplx_draft_lm_head = head
    if full:
        text._mtplx_frspec_saved_head = SimpleNamespace(weight=mx.zeros((VOCAB, 4)))
    return text


def test_open_needs_a_live_table_and_its_full_head_and_the_switch_on(monkeypatch):
    rt = SimpleNamespace(model=_text())
    assert guard_module.open_for(rt) is not None
    assert guard_module.open_for(SimpleNamespace(model=_text(full=False))) is None
    assert guard_module.open_for(SimpleNamespace(model=_text(compact=False))) is None
    swapped = _text()
    swapped._mtplx_draft_lm_head = object()  # the table is installed but not the live head
    assert guard_module.open_for(SimpleNamespace(model=swapped)) is None
    monkeypatch.setenv(guard_module.ENV, "0")
    assert guard_module.open_for(rt) is None
    monkeypatch.setenv(guard_module.ENV, "1")
    monkeypatch.setenv(guard_module.ENV + "_WINDOW", "16")
    monkeypatch.setenv(guard_module.ENV + "_ENTER", "0.5")
    opened = guard_module.open_for(rt)
    assert opened.window.maxlen == 16 and opened.enter == 0.5 and opened.min_observed == 16


# ---------------------------------------------------------------------------
# Through the generation loop
# ---------------------------------------------------------------------------


def _runtime(*, guard_table=True):
    """A tiny MTP runtime whose target prefers tokens outside the table and
    whose draft forward proposes from the table unless the guard says full."""

    from mtplx.mtp_patch import MTPContract
    from mtplx.runtime import MTPLXRuntime

    rng = np.random.default_rng(7)
    table = rng.normal(0, 1.0, size=(VOCAB, VOCAB)).astype(np.float32)
    table[:, VOCAB // 2:] += 4.0  # the target's choices sit outside the compact table
    draft_table = (table + rng.normal(0, 0.3, size=(VOCAB, VOCAB))).astype(np.float32)
    target, draft = mx.array(table), mx.array(draft_table)
    outside = mx.array(np.where(_mask(), 0.0, -np.inf).astype(np.float32))

    class Tokenizer:
        def decode(self, tokens, **_kwargs):
            return " ".join(str(int(token)) for token in tokens)

    class Model:
        def __init__(self):
            self.mtp = SimpleNamespace(_mtplx_lora_targets=[])

        def make_cache(self):
            return []

        def make_mtp_cache(self):
            return []

        def _logits(self, input_ids):
            return mx.take(target, input_ids.astype(mx.int32), axis=0)

        def __call__(self, input_ids, *, cache=None, return_hidden=False, hidden_variant=None, **_kwargs):
            hidden = mx.zeros((1, int(input_ids.shape[1]), 2), dtype=mx.float32)
            return (self._logits(input_ids), hidden) if return_hidden else self._logits(input_ids)

        def mtp_forward(self, hidden_states, next_token_ids, *, mtp_cache=None, concat_order=None,
                        return_hidden=False, mtp_hidden_variant=None, position_offset=None):
            hidden = mx.zeros((1, int(next_token_ids.shape[1]), 2), dtype=mx.float32)
            logits = mx.take(draft, next_token_ids.astype(mx.int32), axis=0)
            if guard_table and not guard_module.full_head():
                logits = logits + outside  # the compact head's domain: nothing outside the table
            return (logits, hidden) if return_hidden else logits

        def mtp_update_cache(self, hidden_states, next_token_ids, **_kwargs):
            return hidden_states

    model = Model()
    if guard_table:
        compact = SimpleNamespace(_host_ids=TABLE, _vocab_rows=VOCAB, _ranked_digest="table")
        model._mtplx_frspec_draft_head = compact
        model._mtplx_draft_lm_head = compact
        model._mtplx_frspec_saved_head = SimpleNamespace(weight=mx.zeros((VOCAB, 2)))
    rt = MTPLXRuntime(model=model, tokenizer=Tokenizer(), model_path=Path("tiny"), mtp_enabled=True,
                      contract=MTPContract())
    rt.qwen4_relaxed_draft_ties = True

    def capture_stub(input_ids, cache=None, return_hidden=False, hidden_variant=None, capture_backend=None):
        hidden = mx.zeros((1, int(input_ids.shape[1]), 2), dtype=mx.float32)
        if return_hidden:
            return model._logits(input_ids), hidden, {}
        return model._logits(input_ids), {}

    rt.forward_ar_capture = capture_stub
    return rt


def _generate(rt, prompt=(3,), max_tokens=96, temperature=0.0, seed=0):
    from mtplx.generation import generate_mtpk

    return generate_mtpk(
        rt, list(prompt), max_tokens=max_tokens,
        sampler=SamplerConfig(temperature=temperature, top_p=0.95, top_k=8),
        speculative_depth=3, mtp_history_policy="committed", verify_strategy="capture_commit",
        stop_token_ids=set(), seed=seed,
    )


def _accepted(out):
    return sum(out.stats.accepted_by_depth or [])


def test_greedy_text_is_the_targets_with_the_guard_on_or_off_and_more_proposals_land(monkeypatch):
    monkeypatch.setenv(guard_module.ENV, "0")
    off = _generate(_runtime())
    assert off.stats.compact_vocabulary_guard == {}
    monkeypatch.setenv(guard_module.ENV, "1")
    on = _generate(_runtime())
    assert list(on.tokens) == list(off.tokens)  # class B: the target decides every token
    report = on.stats.compact_vocabulary_guard
    assert report["switches_to_full"] == 1 and report["head_at_end"] == "full"
    assert report["first_switch_at_token"] <= 40
    assert report["outside_table"] > report["committed_tokens"] // 2
    assert _accepted(on) > _accepted(off)
    # The same text without a table at all: the guard drafts as the full head does.
    plain = _generate(_runtime(guard_table=False))
    assert list(plain.tokens) == list(off.tokens)
    assert guard_module.totals()["requests_on_full_head"] == 1
    assert not guard_module.full_head()


def test_an_invented_chat_keeps_the_table(monkeypatch):
    """Its text is nonsense. On the full head it would prove steps that hardly any chat asks for, and leave out the table's."""
    from mtplx import rehearsal

    with rehearsal.rehearsing(0, seconds=1.0):
        out = _generate(_runtime(), prompt=[VOCAB - 1, VOCAB - 2] * 40)
    assert out.stats.compact_vocabulary_guard == {}


def test_a_prompt_outside_the_table_starts_on_the_full_head(monkeypatch):
    out = _generate(_runtime(), prompt=[VOCAB - 1, VOCAB - 2] * 40)
    report = out.stats.compact_vocabulary_guard
    assert report["seeded_full"] and report["switches_to_full"] == 0 and report["head_at_end"] == "full"


class _StubHead:
    """The compact head's capture surface (identity ranked rows, as in the chain tests)."""

    def __init__(self):
        ids = np.arange(VOCAB, dtype=np.int64)
        self._ids = mx.array(ids.astype(np.int32))
        self._vocab_rows = VOCAB
        self.armed = False

    def arm_prescatter_capture(self, enabled: bool) -> None:
        self.armed = bool(enabled)

    def take_prescatter_row(self, dense):
        return dense.reshape(-1, dense.shape[-1])[-1]


def test_the_sampled_chain_moves_to_the_full_head_plan_and_releases_the_table(monkeypatch):
    import mtplx.generation as generation
    from mtplx import qwen4_draft_device_chain as chain

    monkeypatch.setenv("MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN", "1")
    ids = np.arange(VOCAB, dtype=np.int64)
    head = _StubHead()
    common = dict(ids_np=ids, ids_mx=head._ids, rows=VOCAB, vocab_rows=VOCAB, top_k=8, temperature=1.0, top_p=0.95)
    compact_plan = chain.SampledChainPlan(head=head, **common)
    full_plan = chain.SampledChainPlan(head=None, **common)
    claims = []
    monkeypatch.setattr(generation._qwen4_sampled_chain, "claim", lambda rt, sampler: (compact_plan, None))
    monkeypatch.setattr(generation._qwen4_sampled_chain, "claim_full",
                        lambda rt, sampler: (claims.append(sampler) or (full_plan, None)))
    head.armed = True  # as claim() leaves it
    out = _generate(_runtime(), temperature=1.0, seed=3)
    report = out.stats.compact_vocabulary_guard
    assert out.stats.sampled_draft_chain_status == "installed" and out.stats.sampled_draft_chain_rounds > 0
    assert report["switches_to_full"] >= 1 and report["full_head_chain"] == "installed"
    assert len(claims) == 1  # claimed once, on the first switch
    assert not head.armed  # the table's capture is released at the end, whichever head the request ended on


def test_claim_full_reads_the_full_head_directly():
    from mtplx import qwen4_draft_device_chain as chain

    text = SimpleNamespace(_mtplx_frspec_saved_head=SimpleNamespace(weight=mx.zeros((VOCAB, 4))))
    rt = SimpleNamespace(model=SimpleNamespace(language_model=text))
    plan, why = chain.claim_full(rt, SamplerConfig(temperature=1.0, top_p=0.95, top_k=8))
    assert why is None and plan.head is None and plan.rows == plan.vocab_rows == VOCAB
    assert np.array_equal(plan.ids_np, np.arange(VOCAB))
    plan, why = chain.claim_full(SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace())),
                                 SamplerConfig(temperature=1.0, top_p=0.95, top_k=8))
    assert plan is None and why == "no_full_head"


# ---------------------------------------------------------------------------
# Through the 35B's real install
# ---------------------------------------------------------------------------

# Every Qwen 3.6 35B-A3B pack: an untied output head of 248,320 rows in affine
# groups of 64, and the 4-bit g64 draft head its mtplx_runtime.json recommends.
# Speed packs keep the output head in 4 bits, Balance packs in 6.
QWEN36_35B_ROWS = 248_320
QWEN36_35B_RUNTIME = {
    "recommended_profile": "sustained",
    "recommended_draft_lm_head": {"bits": 4, "group_size": 64, "mode": "affine"},
}


@pytest.mark.parametrize(
    "pack_bits, dtype",
    [(4, mx.bfloat16), (6, mx.bfloat16), (4, mx.float16), (6, mx.float16)],
    ids=["Speed", "Balance", "Speed-FP16", "Balance-FP16"],
)
def test_the_35b_install_leaves_the_guard_its_full_head(pack_bits, dtype, monkeypatch):
    """runtime.load's draft head install for a routed 35B pack, then the guard.

    The tests above stub the full head. Here the real install builds the table,
    so a change anywhere between the install and ``open_for`` that leaves the
    guard without its full head fails here instead of passing unseen.
    """
    import mlx.nn as nn

    from mtplx import qwen4_draft_device_chain as chain
    from mtplx.draft_lm_head import _install_draft_lm_head, draft_lm_head_spec_from_runtime_contract
    from mtplx.kernels.first_use import ProofCache

    for name in ("MTPLX_QWEN4_LAUNCH_CUTS", "MTPLX_FRSPEC_DRAFT", "MTPLX_FRSPEC_LEGACY", "MTPLX_FRSPEC_VOCAB"):
        monkeypatch.delenv(name, raising=False)
    dense = nn.Linear(64, QWEN36_35B_ROWS, bias=False)
    dense.set_dtype(dtype)
    target_head = nn.QuantizedLinear.from_linear(dense, group_size=64, bits=pack_bits)
    text = SimpleNamespace(lm_head=target_head, args=SimpleNamespace(tie_word_embeddings=False),
                           _mtplx_uses_configured_draft_head=True)
    rt = SimpleNamespace(model=SimpleNamespace(language_model=text), kernel_proofs=ProofCache(None, None),
                         routed_moe_lane=True, draft_vocabulary="builtin:qwen38-code-64k")
    report = _install_draft_lm_head(rt, **draft_lm_head_spec_from_runtime_contract(QWEN36_35B_RUNTIME))
    assert report["frspec"]["installed"], report

    guard = guard_module.open_for(rt)
    assert guard is not None, "the compact table is live without the full head the guard drafts from"
    saved = text._mtplx_frspec_saved_head
    # On Speed packs the full draft head is the target's own output head, so the
    # guard keeps nothing more resident; on Balance packs it is the 4-bit copy
    # the table was cut from.
    assert (saved is target_head) == (pack_bits == 4)
    assert int(saved.bits) == 4 and int(saved.weight.shape[0]) == QWEN36_35B_ROWS

    # A prompt outside the table moves the request to the full head. It gives
    # the table's rows bit for bit and fills the rows the table leaves out.
    ids = np.asarray(text._mtplx_frspec_draft_head._host_ids)
    outside = int(np.setdiff1d(np.arange(QWEN36_35B_ROWS), ids)[0])
    guard.seed([outside] * guard.window.maxlen)
    assert guard_module.full_head()
    x = mx.random.normal((1, 1, 64), key=mx.random.key(3)).astype(dtype)
    compact, full = text._mtplx_draft_lm_head(x), saved(x)
    assert compact.shape[-1] == full.shape[-1] == QWEN36_35B_ROWS
    rows = mx.array(ids.astype(np.int32))
    assert bool(mx.array_equal(mx.take(full, rows, axis=-1).view(mx.uint16),
                               mx.take(compact, rows, axis=-1).view(mx.uint16)))
    assert float(compact[0, 0, outside].item()) < -1e20 < float(full[0, 0, outside].item())
    plan, why = chain.claim_full(rt, SamplerConfig(temperature=0.6, top_p=0.95, top_k=20))
    assert why is None and plan.rows == plan.vocab_rows == QWEN36_35B_ROWS
    chain.release(plan)
    guard.close()
