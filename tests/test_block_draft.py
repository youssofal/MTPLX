"""Block drafters: spec parsing, the forward, exact chain acceptance, and the probe.

Everything here runs on tiny random weights; no pack is loaded. The probe's
target is the synthetic four-layer hybrid model with its MTP head injected
the product way (``dense_mrope_synth``).
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from mtplx.block_draft import (
    BlockDrafter,
    DrafterSpecError,
    ProposalHead,
    Sampler,
    TargetHead,
    accept_chain,
    draft_chain,
    load_block_drafter,
    spec_from_config,
    target_rows,
)
from mtplx.block_draft.model import _GatedConv
from mtplx.block_draft.probe import (
    TargetSession,
    WidenedTargetSession,
    decode_rounds,
    measure,
    session_for,
    time_verify_widths,
)
from mtplx.sampling import SamplerConfig, SparseDistribution, distribution_from_logits

from tests import dense_mrope_synth as synth

VOCAB = 128
MASK = 127


def tiny_config(head: str, **overrides) -> dict:
    draft = {"block_size": 4, "mask_token_id": MASK, "target_layer_ids": [0, 2]}
    config = {
        "model_type": "qwen3",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": VOCAB,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "num_hidden_layers": 2,
        "num_target_layers": 4,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "sliding_window": 6,
        "draft": draft,  # found by its fields, whatever its key
    }
    if head == "pairwise":
        config["is_causal"] = False
        draft.update(selector_top_k=4, selector_rank=8, conv_kernel_size=2, conv_group_size=16)
    elif head == "code_bridge":
        config["is_causal"] = True
        draft.update(
            selected_prefix_code_bridge={"code_size": 16, "rank": 8, "eps": 1e-6, "kappa": 10.0},
            selected_prefix_feature_writes=True,
            selected_prefix_feature_write_mode="independent",
            selected_prefix_terminal=False,
            selected_prefix_decode_mode="serial",
            selected_prefix_feature_layers=[1, 2],
            draft_block_causal=True,
            selected_prefix_last_write_refine={"kind": "exact_sender", "version": 1, "head_topk": 4, "weight": 1.0},
        )
        config["code_bridge_second_pass"] = {"mode": "serial_table", "first_exact": 1, "head_topk": 4}
    config.update(overrides)
    return config


def random_drafter(head: str, seed: int = 3, **overrides) -> BlockDrafter:
    mx.random.seed(seed)
    drafter = BlockDrafter(spec_from_config(tiny_config(head, **overrides)))
    params = [(name, mx.random.normal(value.shape) * 0.2) for name, value in tree_flatten(drafter.parameters())]
    drafter.update(tree_unflatten(params))
    if head == "code_bridge":
        # The bridge runs in bfloat16, as the published weights do.
        drafter.update(tree_unflatten([(n, v.astype(mx.bfloat16)) for n, v in tree_flatten(drafter.parameters())]))
    mx.eval(drafter.parameters())
    return drafter


# --- spec -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("head", "expected"),
    [
        ("independent", ProposalHead.INDEPENDENT),
        ("pairwise", ProposalHead.PAIRWISE),
        ("code_bridge", ProposalHead.CODE_BRIDGE),
    ],
)
def test_the_head_is_read_from_the_config_fields(head, expected):
    spec = spec_from_config(tiny_config(head))
    assert spec.head is expected
    assert spec.tap_layers == (0, 2)
    assert spec.drafts_per_block == 3
    assert spec.context_window == 6


def test_causality_follows_the_declaration_or_the_layer_kind():
    assert all(layer.causal for layer in spec_from_config(tiny_config("code_bridge")).layers)
    assert not any(layer.causal for layer in spec_from_config(tiny_config("pairwise")).layers)
    mixed = spec_from_config(tiny_config("independent", layer_types=["sliding_attention", "full_attention"]))
    assert [(layer.window, layer.causal) for layer in mixed.layers] == [(6, True), (None, False)]
    assert mixed.context_window is None


def test_the_draft_section_is_found_by_its_fields_not_its_key():
    config = tiny_config("pairwise")
    config["block_drafting"] = config.pop("draft")
    assert spec_from_config(config).head is ProposalHead.PAIRWISE
    with pytest.raises(DrafterSpecError, match="no draft section"):
        spec_from_config({**config, "block_drafting": {"block_size": 4}})
    with pytest.raises(DrafterSpecError, match="more than one"):
        spec_from_config({**config, "second": dict(config["block_drafting"])})


def test_a_bridge_that_does_not_write_after_every_layer_is_refused():
    config = tiny_config("code_bridge")
    config["draft"]["selected_prefix_feature_layers"] = [2]
    with pytest.raises(DrafterSpecError, match="every layer"):
        spec_from_config(config)


def test_a_drafter_for_another_target_is_refused():
    spec = spec_from_config(tiny_config("pairwise"))
    with pytest.raises(DrafterSpecError, match="layers"):
        spec.check_target(hidden_size=64, num_layers=6, vocab_size=VOCAB)


def test_omitted_target_layers_and_default_rope_scaling_are_accepted():
    cfg = tiny_config(
        "pairwise",
        num_target_layers=None,
        is_causal=True,
        rope_theta=10000000,
        rope_scaling={
            "rope_theta": 10000000,
            "partial_rotary_factor": 1.0,
            "rope_type": "default",
            "use_fope": False,
        },
        rope_parameters={
            "rope_theta": 10000000,
            "partial_rotary_factor": 1.0,
            "rope_type": "default",
            "use_fope": False,
        },
    )
    spec = spec_from_config(cfg)
    assert spec.target_layers is None
    assert spec.rope_theta == 10000000.0
    assert spec.head is ProposalHead.PAIRWISE
    # Valid target with enough layers for tap_layers=(0, 2) passes; too few fails.
    spec.check_target(hidden_size=64, num_layers=40, vocab_size=VOCAB)
    with pytest.raises(DrafterSpecError, match="tap layers"):
        spec.check_target(hidden_size=64, num_layers=2, vocab_size=VOCAB)
    # Round-trip serialization keeps target_layers=None cleanly.
    rt_cfg = spec.to_config_dict()
    assert rt_cfg["num_target_layers"] is None
    assert spec_from_config(rt_cfg) == spec
    # Genuine rotary scaling is still refused.
    scaled = dict(cfg)
    scaled["rope_scaling"] = {"rope_type": "yarn", "factor": 4.0}
    with pytest.raises(DrafterSpecError, match="rotary scaling"):
        spec_from_config(scaled)
    partial = dict(cfg)
    partial["rope_scaling"] = {"rope_type": "default", "partial_rotary_factor": 0.5}
    with pytest.raises(DrafterSpecError, match="rotary scaling"):
        spec_from_config(partial)


# --- forward --------------------------------------------------------------


def test_the_gated_convolution_reads_each_row_and_its_left_neighbour():
    mx.random.seed(1)
    conv = _GatedConv(32, 2, 16)
    conv.update(tree_unflatten([(n, mx.random.normal(v.shape)) for n, v in tree_flatten(conv.parameters())]))
    x = mx.random.normal((1, 5, 32))
    kernels = conv.kernels(x)
    out = np.array(conv.convolve(x, kernels, 1))
    xs, ks, base = np.array(x)[0], np.array(kernels), np.array(conv.base)
    for t in range(5):
        expect = (base[1, 0] + np.repeat(ks[t, 1, 0], 16)) * xs[t]
        if t:
            expect = expect + (base[1, 1] + np.repeat(ks[t, 1, 1], 16)) * xs[t - 1]
        np.testing.assert_allclose(out[0, t], expect, rtol=1e-4, atol=1e-4)


class _FakeTarget:
    """Stands in for the target's embedding and head: fixed random tables."""

    def __init__(self, width: int = 64, seed: int = 9):
        mx.random.seed(seed)
        self.table = mx.random.normal((VOCAB, width)) * 0.5

    def embed(self, ids):
        return self.table[ids]

    def logits(self, rows):
        return rows.astype(mx.float32) @ self.table.T

    def rows(self, ids):
        return self.table[ids].astype(mx.float32)


@pytest.mark.parametrize("head", ["pairwise", "code_bridge", "independent"])
def test_a_proposal_has_one_row_per_draft_and_finite_transitions(head):
    drafter = random_drafter(head)
    ring = drafter.new_ring()
    drafter.observe(ring, mx.random.normal((9, 128)), position=0)
    proposal = drafter.propose(ring, anchor=5, target=_FakeTarget(), candidates=4)
    assert proposal.candidates.shape == (3, 4)
    assert proposal.transitions.shape == (3, 4, 4)
    assert np.isfinite(proposal.transitions).all()
    assert ring.end == 9 and ring.end - ring.start == 6  # the window keeps six positions
    # Row 0 follows the anchor whichever sender index is read.
    assert np.allclose(proposal.transitions[0], proposal.transitions[0, :1])


def test_a_causal_block_row_does_not_see_the_rows_to_its_right():
    drafter = random_drafter("code_bridge")
    ring = drafter.new_ring()
    drafter.observe(ring, mx.random.normal((4, 128)), position=0)
    mask = np.array(drafter._mask(0, ring, ring.end))
    assert mask.shape == (4, 8)
    # Rows sit at positions 4..7 and see context positions p - 6 < k.
    window = np.array([[1, 1, 1, 1], [1, 1, 1, 1], [0, 1, 1, 1], [0, 0, 1, 1]], dtype=bool)
    assert np.array_equal(mask[:, :4], window)
    assert np.array_equal(mask[:, 4:], np.tril(np.ones((4, 4), dtype=bool)))


# --- chain ----------------------------------------------------------------


def test_target_rows_match_the_product_sampler():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(3, 500)).astype(np.float32) * 3
    sampler = Sampler(temperature=1.0, top_p=0.95, top_k=20)
    rows = target_rows(mx.array(logits), sampler)
    for row, sparse in zip(logits, rows):
        dense = distribution_from_logits(row, SamplerConfig(temperature=1.0, top_p=0.95, top_k=20))
        np.testing.assert_allclose(sparse.to_dense(), dense, atol=1e-6)


def _first_token_counts(p_rows, q_rows, trials, rng):
    counts: dict[tuple[int, ...], int] = {}
    for _ in range(trials):
        tokens = [int(rng.choice(q.token_ids, p=q.probs)) for q in q_rows]
        outcome = accept_chain(tokens, q_rows, p_rows, rng)
        key = tuple(tokens[: outcome.accepted] + [outcome.next_token])[:1]
        counts[key] = counts.get(key, 0) + 1
    return counts


def test_the_first_committed_token_follows_the_target_for_any_proposal():
    rng = np.random.default_rng(7)
    vocab = 6
    p0 = SparseDistribution(np.arange(vocab), np.array([0.4, 0.25, 0.15, 0.1, 0.06, 0.04]), vocab)
    q0 = SparseDistribution(np.array([1, 2, 5]), np.array([0.6, 0.3, 0.1]), vocab)  # sparse, overlapping
    p1 = SparseDistribution(np.arange(vocab), np.full(vocab, 1 / vocab), vocab)
    trials = 60_000
    counts = _first_token_counts([p0, p1], [q0], trials, rng)
    observed = np.array([counts.get((t,), 0) for t in range(vocab)]) / trials
    sigma = np.sqrt(p0.probs * (1 - p0.probs) / trials)
    assert np.all(np.abs(observed - p0.probs) < 5 * sigma + 1e-9)


def test_draft_chain_follows_the_sampled_sender():
    proposal = type(
        "P",
        (),
        {
            "candidates": np.array([[10, 11], [20, 21]]),
            "transitions": np.array([[[50.0, -50.0], [50.0, -50.0]], [[-50.0, 50.0], [50.0, -50.0]]], dtype=np.float32),
            "nucleus": False,
            "vocab_size": 64,
        },
    )()
    tokens, q_rows = draft_chain(proposal, Sampler(1.0, 0.95, 20), np.random.default_rng(0))
    assert tokens == [10, 21]  # row 1 reads the table of sender 0 (token 10)
    assert math.isclose(q_rows[1].probability(21), 1.0, rel_tol=1e-9)


# --- probe on the synthetic hybrid target ---------------------------------


def _tiny_target(tmp_path):
    model = synth.model_with_draft_head(tmp_path, tie=False)
    return model, model.make_cache


def test_taps_are_the_layer_outputs_of_the_verify(tmp_path):
    model, make_cache = _tiny_target(tmp_path)
    prompt = [3, 9, 4, 22, 17, 8]
    session = TargetSession(model, make_cache)
    _, prompt_taps = session.prefill(prompt, (0, 2), tail=4)
    assert prompt_taps[2].shape == (4, 64)
    _, taps = session.verify([5, 6, 7], (2, 0))
    reference = TargetSession(model, make_cache)
    reference.prefill(prompt, (0, 2), tail=0)
    slots = {0: None, 2: None}
    model(mx.array([[5, 6, 7]]), cache=reference.cache, taps=slots)
    expected = mx.concatenate([slots[2][0], slots[0][0]], axis=-1)  # the order asked for
    np.testing.assert_allclose(np.array(taps), np.array(expected), rtol=1e-4, atol=1e-4)


def test_commit_leaves_the_cache_as_if_only_the_kept_rows_were_read(tmp_path):
    model, make_cache = _tiny_target(tmp_path)
    prompt = [3, 9, 4, 22, 17, 8, 30, 31]
    session = TargetSession(model, make_cache)
    session.prefill(prompt, (0, 2), tail=4)
    session.verify([5, 6, 7, 40], (0, 2))
    session.commit(2)  # keep 5, 6
    probe_logits, _ = session.verify([50], (0, 2))
    session.commit(1)

    reference = TargetSession(model, make_cache)  # the same reads, without the two dropped rows
    reference.prefill(prompt, (), tail=0)
    model(mx.array([[5, 6]]), cache=reference.cache)
    expected = model(mx.array([[50]]), cache=reference.cache)[0, -1]
    np.testing.assert_allclose(np.array(probe_logits[-1]), np.array(expected), rtol=1e-4, atol=1e-4)


def test_greedy_block_drafting_reproduces_plain_greedy_decoding(tmp_path):
    model, make_cache = _tiny_target(tmp_path)
    prompt = [3, 9, 4, 22, 17, 8, 30, 31, 2, 64]
    drafter = random_drafter("pairwise")
    session = TargetSession(model, make_cache)
    last, taps = session.prefill(prompt, drafter.spec.tap_layers, tail=8)
    log = decode_rounds(
        session,
        drafter,
        TargetHead(model),
        prompt_taps=taps,
        first_token=int(mx.argmax(last).item()),
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_new_tokens=12,
        stop_ids=frozenset(),
        rng=np.random.default_rng(0),
    )

    cache = make_cache()
    token = int(mx.argmax(model(mx.array([prompt]), cache=cache)[0, -1]).item())
    plain = []
    for _ in log.tokens:
        plain.append(token)
        token = int(mx.argmax(model(mx.array([[token]]), cache=cache)[0, -1]).item())
    assert log.tokens == plain


def test_measure_reports_every_width_for_each_drafter(tmp_path):
    model, make_cache = _tiny_target(tmp_path)
    drafters = [random_drafter("pairwise"), random_drafter("code_bridge", seed=4)]
    report = measure(
        model,
        make_cache,
        drafters,
        [3, 9, 4, 22, 17, 8, 30, 31, 2, 64],
        sampler=Sampler(1.0, 0.95, 20),
        max_new_tokens=16,
        seed=1,
        stop_ids=frozenset(),
    )
    assert report["prompt_tokens"] == 10
    for entry in report["drafters"]:
        assert entry["committed_tokens"] >= 16
        widths = entry["tokens_per_round_by_width"]
        assert set(widths) == {"1", "2", "3", "4"}
        assert widths["1"] == 1.0
        assert widths["2"] <= widths["3"] <= widths["4"]


def test_a_drafter_can_start_from_a_short_tail_of_the_prompt(tmp_path):
    model, make_cache = _tiny_target(tmp_path)
    prompt = [3, 9, 4, 22, 17, 8, 30, 31, 2, 64]
    drafter = random_drafter("pairwise")
    session = TargetSession(model, make_cache)
    last, taps = session.prefill(prompt, drafter.spec.tap_layers, tail=8)
    observed = []
    original = drafter.observe

    def spy(ring, rows, position):
        observed.append((int(rows.shape[0]), position))
        original(ring, rows, position)

    drafter.observe = spy
    decode_rounds(
        session,
        drafter,
        TargetHead(model),
        prompt_taps=taps,
        first_token=int(mx.argmax(last).item()),
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_new_tokens=4,
        stop_ids=frozenset(),
        rng=np.random.default_rng(0),
        context_positions=2,
    )
    assert observed[0] == (2, len(prompt) - 2)  # only the prompt's last two positions


def test_verify_widths_are_timed_on_the_eager_and_the_compiled_route(tmp_path):
    from mtplx.attention_split import configure_split_full_attention
    from mtplx.mtp_patch import MTPContract
    from mtplx.runtime import MTPLXRuntime

    model = synth.model_with_draft_head(tmp_path, tie=False)
    configure_split_full_attention(model)
    runtime = MTPLXRuntime(model=model, tokenizer=None, model_path=tmp_path, mtp_enabled=True, contract=MTPContract())
    report = time_verify_widths(runtime, [3, 9, 4, 22, 17, 8, 30, 31], widths=[1, 2, 4], rounds=2)
    for route in ("eager", "compiled"):
        assert set(report[route]) == {"1", "2", "4"}
        assert all(cell["median_ms"] > 0 for cell in report[route].values())
        assert all(sum(cell["routes"].values()) == 2 for cell in report[route].values())
    assert report["eager"]["4"]["routes"] == {"eager": 2}
    assert not any(name.startswith("bank_eager") for name in report["compiled"]["4"]["routes"])
    assert report["compiled_bank"]["compiled_calls"] > 0

    compiled_only = time_verify_widths(runtime, [3, 9, 4, 22, 17, 8, 30, 31], widths=[1, 4], rounds=1, routes=("compiled",))
    assert "eager" not in compiled_only and set(compiled_only["compiled"]) == {"1", "4"}
    assert set(compiled_only["first_use_ms"]["compiled"]) == {"1", "4"}
    assert set(compiled_only["phases_s"]) == {"prefill", "compiled first use", "compiled timed"}
    assert compiled_only["rounds_done"] == {"compiled": 1} and not compiled_only["truncated_at_deadline"]


def test_the_probe_reads_its_prompt_in_the_product_layout_then_switches_to_the_decode_one(tmp_path, monkeypatch):
    import os

    import mtplx.generation as generation
    from mtplx.block_draft.probe import product_cache_layout

    model, make_cache = _tiny_target(tmp_path)
    calls = []
    monkeypatch.setattr(generation, "_make_target_prefill_cache", lambda rt: calls.append(("make", rt)) or make_cache())
    monkeypatch.setattr(generation, "_maybe_repage_target_prefill_cache", lambda rt, cache: calls.append(("repage", rt)))
    runtime = object()
    monkeypatch.delenv("MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS", raising=False)
    factory, finish = product_cache_layout(runtime, 10)
    assert os.environ["MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS"] == "10"  # what a request publishes

    session = TargetSession(model, factory, finish)
    assert calls == [("make", runtime)]
    session.prefill([3, 9, 4, 22, 17, 8, 30, 31, 2, 64], (), tail=0)
    assert calls == [("make", runtime), ("repage", runtime)]  # once, after the whole prompt


def test_a_verify_width_probe_reads_and_times_in_the_contiguous_then_repaged_layout(tmp_path, monkeypatch):
    from mtplx.attention_split import configure_split_full_attention
    from mtplx.mtp_patch import MTPContract
    from mtplx.runtime import MTPLXRuntime

    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL_LAYOUT", "contiguous_then_repage")
    model = synth.model_with_draft_head(tmp_path, tie=False)
    configure_split_full_attention(model)
    runtime = MTPLXRuntime(model=model, tokenizer=None, model_path=tmp_path, mtp_enabled=True, contract=MTPContract())
    report = time_verify_widths(runtime, [3, 9, 4, 22, 17, 8, 30, 31], widths=[1, 4], rounds=1)
    assert set(report["eager"]) == set(report["compiled"]) == {"1", "4"}
    assert report["rounds_done"] == {"eager": 1, "compiled": 1}


def test_a_verify_width_probe_past_its_deadline_returns_what_it_has(tmp_path):
    from mtplx.attention_split import configure_split_full_attention
    from mtplx.mtp_patch import MTPContract
    from mtplx.runtime import MTPLXRuntime

    model = synth.model_with_draft_head(tmp_path, tie=False)
    configure_split_full_attention(model)
    runtime = MTPLXRuntime(model=model, tokenizer=None, model_path=tmp_path, mtp_enabled=True, contract=MTPContract())
    report = time_verify_widths(runtime, [3, 9, 4, 22, 17, 8, 30, 31], widths=[1, 4], rounds=5, deadline_s=0.0)
    assert report["truncated_at_deadline"]
    assert report["rounds_done"] == {"eager": 0, "compiled": 0}
    assert "eager" not in report and "compiled" not in report
    assert set(report["phases_s"]) == {"prefill"}


def test_a_drafter_past_its_deadline_stops_and_says_so(tmp_path):
    model, make_cache = _tiny_target(tmp_path)
    report = measure(
        model,
        make_cache,
        [random_drafter("pairwise"), random_drafter("code_bridge", seed=4)],
        [3, 9, 4, 22, 17, 8, 30, 31, 2, 64],
        sampler=Sampler(1.0, 0.95, 20),
        max_new_tokens=16,
        seed=1,
        stop_ids=frozenset(),
        deadline_s=0.0,
    )
    assert [entry["truncated_at_deadline"] for entry in report["drafters"]] == [True, True]
    assert [entry["rounds"] for entry in report["drafters"]] == [0, 0]
    assert set(report["phases_s"]) == {"prefill", "drafter 0", "drafter 1"}
    assert report["prefill_s"] == report["phases_s"]["prefill"]


# --- probe on a widened (Flash-Next family) target -------------------------


@pytest.fixture()
def flash():
    """A tiny Flash-Next-family trunk, on the CPU with the stock state cache,
    as the family's own capture-commit tests run it."""

    import mlx_lm.models.cache as cache_module

    import mtplx.models.qwen4_exp as qwen4_exp

    device, arrays_cache = mx.default_device(), qwen4_exp.ArraysCache
    qwen4_exp.ArraysCache = cache_module.ArraysCache
    mx.set_default_device(mx.cpu)
    mx.random.seed(0)
    model = qwen4_exp.TextModel(
        qwen4_exp.TextArgs(
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=VOCAB,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            hc_count=2,
            hc_lowrank=16,
            indexer_n_heads=2,
            indexer_kv_heads=1,
            indexer_head_dim=16,
            indexer_budget=8,
            indexer_compress_ratio=2,
            ple_layer_ids=[2],
            ngram_vocab_size_base=512,
            heads_per_ngram=2,
            ple_embed_dim=64,
        )
    )
    mx.eval(model.parameters())
    yield model
    qwen4_exp.ArraysCache = arrays_cache
    mx.set_default_device(device)


def test_asking_for_taps_leaves_the_widened_trunk_bit_identical(flash):
    prompt = mx.array([[3, 9, 4, 22, 17, 8]])
    plain = flash(prompt, cache=flash.make_cache())
    slots = {0: None, 2: None}
    tapped = flash(prompt, cache=flash.make_cache(), taps=slots)
    assert np.array_equal(np.array(plain), np.array(tapped))
    assert all(slot is not None for slot in slots.values())


def test_a_widened_trunk_is_read_via_next_attn_hyper_connection_and_mixer(flash):
    session = session_for(flash, flash.make_cache)
    assert isinstance(session, WidenedTargetSession)
    prompt = [3, 9, 4, 22, 17, 8]
    # Include both interior layers (0, 2 -> layers[idx+1].attn_hyper_connection) and
    # the terminal layer (3 -> hyper_connection_mixer).
    session.prefill(prompt, (0, 2, 3), tail=4)
    _, taps = session.verify([5, 6, 7], (2, 0, 3))

    reference = flash.make_cache()
    flash(mx.array([prompt]), cache=reference)
    slots = {0: None, 2: None, 3: None}
    flash(mx.array([[5, 6, 7]]), cache=reference, taps=slots)
    inner = flash.model
    expected = mx.concatenate(
        [
            inner.layers[3].attn_hyper_connection(slots[2])[0][0],
            inner.layers[1].attn_hyper_connection(slots[0])[0][0],
            inner.hyper_connection_mixer(slots[3])[0],
        ],
        axis=-1,
    )
    np.testing.assert_allclose(np.array(taps), np.array(expected), rtol=1e-5, atol=1e-5)

    # Already-reduced [..., hidden] taps pass straight through unchanged.
    already_reduced = mx.random.normal((1, 3, flash.args.hidden_size))
    mx.eval(already_reduced)
    out = session._rows(already_reduced, 0)
    assert np.array_equal(np.array(out), np.array(already_reduced))


def test_greedy_block_drafting_on_a_widened_trunk_reproduces_plain_greedy_after_a_rewind(flash):
    prompt = [3, 9, 4, 22, 17, 8, 30, 31, 2, 64]
    drafters = [random_drafter("pairwise"), random_drafter("pairwise", seed=5)]
    session = session_for(flash, flash.make_cache)
    last, taps = session.prefill(prompt, drafters[0].spec.tap_layers, tail=8)
    start = session.checkpoint()
    runs = []
    for index, drafter in enumerate(drafters):
        if index:
            session.rewind(start)
        runs.append(
            decode_rounds(
                session,
                drafter,
                TargetHead(flash),
                prompt_taps=taps,
                first_token=int(mx.argmax(last).item()),
                sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
                max_new_tokens=12,
                stop_ids=frozenset(),
                rng=np.random.default_rng(0),
            ).tokens
        )

    cache = flash.make_cache()
    token = int(mx.argmax(flash(mx.array([prompt]), cache=cache)[0, -1]).item())
    plain = []
    for _ in range(max(map(len, runs))):
        plain.append(token)
        token = int(mx.argmax(flash(mx.array([[token]]), cache=cache)[0, -1]).item())
    for tokens in runs:  # each drafter, the second after a rewind, commits the target's own greedy stream
        assert tokens == plain[: len(tokens)]


def test_a_published_layout_loads_under_our_names(tmp_path):
    drafter = random_drafter("code_bridge")
    ours = dict(tree_flatten(drafter.parameters()))
    published_names = (
        ("bridge.write", "selected_prefix_bridge.feature_write_weights"),
        ("bridge.sender_gate.", "selected_prefix_bridge.predecessor_gate."),
        ("bridge.value.", "selected_prefix_bridge.prev."),
        ("bridge.", "selected_prefix_bridge."),
    )
    published = {}
    for name, value in ours.items():
        if name == "bridge.read":
            published["selected_prefix_bridge.early_read_weights"] = value[:-1]
            published["selected_prefix_bridge.read_weight"] = value[-1]
            continue
        ours_prefix, theirs = next(((o, t) for o, t in published_names if name.startswith(o)), ("", ""))
        published[theirs + name[len(ours_prefix) :]] = value
    published["selected_prefix_bridge.out.weight"] = mx.zeros((16, 8), dtype=mx.bfloat16)
    published["selected_prefix_bridge.independent_write_version"] = mx.array(1, dtype=mx.int64)
    published["selected_prefix_bridge.terminal_disabled_version"] = mx.array(1, dtype=mx.int64)
    published["draft_block_causal_version"] = mx.array(1, dtype=mx.int64)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), published)
    import json

    (tmp_path / "config.json").write_text(json.dumps(tiny_config("code_bridge")))
    loaded = load_block_drafter(tmp_path)
    for name, value in tree_flatten(loaded.parameters()):
        assert np.array_equal(np.array(value.astype(mx.float32)), np.array(ours[name].astype(mx.float32))), name


# --- diagnostic routes ----------------------------------------------------


def test_the_probe_routes_exist_only_when_their_folder_is_named(tmp_path, monkeypatch):
    import threading

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from mtplx.server.block_drafter_probe import PREFIX, PROBE_DIR_ENV, register_block_drafter_probe

    class Idle:
        lock = threading.Lock()

        def begin_foreground(self):
            pass

        def end_foreground(self):
            pass

    def routes(app):
        return {route.path for route in app.routes if route.path.startswith(PREFIX)}

    monkeypatch.delenv(PROBE_DIR_ENV, raising=False)
    off = FastAPI()
    register_block_drafter_probe(off, Idle())
    assert routes(off) == set()

    monkeypatch.setenv(PROBE_DIR_ENV, str(tmp_path))
    on = FastAPI()
    register_block_drafter_probe(on, Idle())
    assert routes(on) == {f"{PREFIX}/block-drafter", f"{PREFIX}/verify-widths"}
    client = TestClient(on)
    ask = {"messages": [{"role": "user", "content": "hi"}]}
    assert client.post(f"{PREFIX}/block-drafter", json=ask).status_code == 400  # no drafter named
    for name in ("absent", "../outside"):  # only folders inside the named one
        assert client.post(f"{PREFIX}/block-drafter", json={**ask, "drafters": [name]}).status_code == 404
