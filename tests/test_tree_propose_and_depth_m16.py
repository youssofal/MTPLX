# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU tests for static-budget DFlash2 tree proposals, verify layout, and M=4..16 depth."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx

import numpy as np
import pytest


@pytest.fixture(scope="module", autouse=True)
def _cpu_default_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)

from mtplx.block_draft.depth import (
    DEFAULT_LINEAR_WIDTH,
    DEFAULT_MAX_WIDTH,
    ENV_ADAPTIVE_WIDTH,
    ENV_DEPTH_CANDIDATES,
    ENV_DRAFT_WIDTH,
    MIN_DWELL_ROUNDS,
    SUPPORTED_SWEEP_WIDTHS,
    SWITCH_MIN_GAIN,
    AcceptanceEmaWidthSelector,
    CausalDepthController,
    SharedDepthStats,
    default_depth_candidates,
    depth_policy_summary,
    resolve_default_linear_width,
    resolve_explicit_draft_width,
)
from mtplx.block_draft.tree import (
    DraftTree,
    _shape_distribution_np,
    build_tree_attention_mask,
    verify_tree_greedy,
    verify_tree_stochastic,
)
from mtplx.block_draft.tree_propose import (
    BudgetDraftTree,
    build_dflash_budget_tree,
    build_linear_chain_tree,
    estimate_expected_tokens_per_round,
    row_entropy_nats,
)
from mtplx.block_draft.tree_verify_state import (
    STATIC_WAVE_OFFSET_LEN,
    SUPPORTED_TREE_BUDGETS,
    TREE_VERIFY_METAL_SOURCE,
    NgramHashSpec,
    TreeVerifyLayout,
    compile_tree_verify_metal_offline,
    conv_commit_accepted_state_mx,
    conv_commit_accepted_state_np,
    conv_gather_committed_tail_np,
    conv_tree_wave_step_mx,
    conv_tree_wave_step_np,
    evaluate_marginal_fit_np,
    gdn_commit_accepted_state_mx,
    gdn_commit_accepted_state_np,
    gdn_tree_wave_step_mx,
    gdn_tree_wave_step_np,
    plan_tree_ngram_prefetch,
    qsa_compact_kv_slots_mx,
    qsa_compact_kv_slots_np,
    verify_tree_path_exact_np,
)
from mtplx.sampling import NonFiniteLogitsError, SparseDistribution


def _make_sparse_row(
    ids: list[int], probs: list[float], vocab_size: int = 128
) -> SparseDistribution:
    return SparseDistribution(
        token_ids=np.asarray(ids, dtype=np.int64),
        probs=np.asarray(probs, dtype=np.float64),
        vocab_size=vocab_size,
    )


def _confident_rows(n_rows: int = 7, base_tok: int = 20, vocab_size: int = 128) -> list[SparseDistribution]:
    rows = []
    for d in range(n_rows):
        t = base_tok + d * 4
        rows.append(_make_sparse_row([t, t + 1, t + 2], [0.94, 0.04, 0.02], vocab_size))
    return rows


def _mixed_coding_rows(vocab_size: int = 128) -> list[SparseDistribution]:
    # Early uncertain tokens (H > 0.6), confident continuation tail (H < 0.6).
    specs = [
        [0.52, 0.28, 0.12, 0.05, 0.03],  # d=0: H ~ 1.24
        [0.62, 0.22, 0.09, 0.04, 0.03],  # d=1: H ~ 1.09
        [0.72, 0.16, 0.07, 0.03, 0.02],  # d=2: H ~ 0.90
        [0.91, 0.05, 0.02, 0.01, 0.01],  # d=3: H ~ 0.41
        [0.92, 0.04, 0.02, 0.01, 0.01],  # d=4: H ~ 0.37
        [0.92, 0.04, 0.02, 0.01, 0.01],  # d=5: H ~ 0.37
        [0.92, 0.04, 0.02, 0.01, 0.01],  # d=6: H ~ 0.37
    ]
    return [
        _make_sparse_row([10 + d * 10 + r for r in range(len(ps))], ps, vocab_size)
        for d, ps in enumerate(specs)
    ]


def _uncertain_rows(n_rows: int = 7, vocab_size: int = 128) -> list[SparseDistribution]:
    ps = [0.45, 0.25, 0.15, 0.08, 0.04, 0.03]  # H ~ 1.47
    return [
        _make_sparse_row([10 + d * 10 + r for r in range(len(ps))], ps, vocab_size)
        for d in range(n_rows)
    ]


def _assert_static_padding_invariants(tree: BudgetDraftTree, budget: int, pad_tok: int) -> None:
    assert isinstance(tree, DraftTree)
    assert isinstance(tree, BudgetDraftTree)
    assert tree.budget == budget
    assert 1 <= tree.live_node_count <= budget
    assert tree.size == tree.live_node_count
    assert tree.padded_count == budget - tree.live_node_count
    assert tree.pad_token_id == pad_tok
    assert len(tree.padded_token_ids) == budget
    assert len(tree.padded_parent_idx) == budget
    assert len(tree.padded_position_offsets) == budget
    assert len(tree.padded_valid_mask) == budget
    live = tree.live_node_count
    assert tree.padded_token_ids[:live] == tree.token_ids
    assert tree.padded_token_ids[live:] == (pad_tok,) * tree.padded_count
    assert tree.padded_parent_idx[:live] == tree.parent_idx
    assert tree.padded_parent_idx[live:] == (0,) * tree.padded_count
    assert tree.padded_position_offsets[:live] == tree.position_offsets
    assert tree.padded_position_offsets[live:] == (0,) * tree.padded_count
    assert all(tree.padded_valid_mask[:live])
    assert not any(tree.padded_valid_mask[live:])

    # Padded parent indices form a valid non-NaN topological attention mask.
    pad_mask = np.asarray(build_tree_attention_mask(tree.padded_parent_idx, dtype=mx.float32))
    assert pad_mask.shape == (budget, budget)
    assert np.all(np.any(np.isfinite(pad_mask), axis=1))
    if live < budget:
        assert np.all(np.isneginf(pad_mask[:live, live:]))

    # Layout padded arrays match exact static [B] shape with self-only padded SDPA rows.
    layout = tree.to_verify_layout()
    assert layout.budget == budget
    assert layout.active_nodes == live
    assert layout.padded_count == tree.padded_count
    assert layout.token_ids.shape == (budget,)
    assert layout.attn_mask.shape == (budget, budget)
    assert np.all(layout.valid_mask[:live])
    assert not np.any(layout.valid_mask[live:])
    for j in range(live, budget):
        assert int(layout.parent_idx[j]) == -1
        assert int(layout.depth[j]) == -1
        assert bool(layout.attn_mask[j, j]) is True
        assert int(np.sum(layout.attn_mask[j])) == 1
    assert tuple(tree.padded_token_ids_array().shape) == (budget,)
    assert tuple(tree.padded_position_offsets_array().shape) == (budget,)
    add_mask = np.asarray(tree.padded_attention_mask(dtype=mx.float32))
    assert add_mask.shape == (budget, budget)
    assert np.all(np.any(np.isfinite(add_mask), axis=1))


@pytest.mark.parametrize("budget", SUPPORTED_TREE_BUDGETS)
def test_static_padding_all_entropy_regimes(budget: int) -> None:
    anchor = 7

    # 1. All-confident, empty lookup -> deep unbranched linear chain + static padding.
    conf = _confident_rows(7)
    assert all(row_entropy_nats(r) < 0.6 for r in conf)
    t_conf, q_conf = build_dflash_budget_tree(
        anchor,
        conf,
        budget=budget,
        max_depth=8,
        history_tail=(),
        enable_lookup=True,
        branch_entropy_threshold=0.6,
    )
    _assert_static_padding_invariants(t_conf, budget, pad_tok=anchor)
    assert t_conf.is_linear_chain is True
    assert t_conf.live_node_count == 8
    assert t_conf.padded_count == budget - 8
    assert max(t_conf.depth) == 7
    assert len(q_conf) == 7

    # 2. All-confident + chain-tail & root lookup match.
    chain_toks = [int(r.token_ids[0]) for r in conf]
    # History repeats chain_toks followed by token 99 (extends depth 7 -> 8!)
    # and also has a divergent root continuation [anchor, 101, 102, 103].
    history = [5, anchor, *chain_toks, 99, 100, 1, 2, 3, 5, anchor]
    t_lk, _ = build_dflash_budget_tree(
        anchor,
        conf,
        budget=budget,
        max_depth=8,
        history_tail=history,
        enable_lookup=True,
        branch_entropy_threshold=0.6,
        pad_token_id=0,
    )
    _assert_static_padding_invariants(t_lk, budget, pad_tok=0)
    if budget > 8:
        assert t_lk.lookup_count >= 1
        assert 99 in t_lk.token_ids
        assert max(t_lk.depth) == 8

    # Divergent root lookup match guarantees root lookup branch injection even at B=8.
    div_history = [5, 6, anchor, 111, 112, 113, 114, 1, 2, 5, 6, anchor]
    t_div, _ = build_dflash_budget_tree(
        anchor,
        conf,
        budget=budget,
        max_depth=8,
        history_tail=div_history,
        enable_lookup=True,
    )
    _assert_static_padding_invariants(t_div, budget, pad_tok=anchor)
    assert t_div.lookup_count >= 1
    assert 111 in t_div.token_ids
    for idx, flag in enumerate(t_div.node_is_lookup):
        if flag:
            assert t_div.node_is_deterministic[idx] is True

    # 3. Uncertain profile -> branching early siblings; non-primary siblings are strictly leaves.
    unc = _uncertain_rows(7)
    t_unc, q_unc = build_dflash_budget_tree(
        anchor,
        unc,
        budget=budget,
        max_depth=8,
        enable_lookup=False,
        branch_entropy_threshold=0.6,
    )
    _assert_static_padding_invariants(t_unc, budget, pad_tok=anchor)
    assert t_unc.live_node_count == budget
    assert t_unc.padded_count == 0
    assert len(t_unc.children_of[0]) >= 2
    if budget == 16:
        assert len(t_unc.children_of[0]) >= 3
    for parent_idx, kids in enumerate(t_unc.children_of):
        if len(kids) > 1:
            assert parent_idx in q_unc
            # Parallel block drafting invariant: only first (primary) drafted child may expand.
            for alt_sib in kids[1:]:
                assert t_unc.children_of[alt_sib] == ()

    # 4. Short proposal (2 rows) and empty proposal (0 rows) pad cleanly to exact B.
    t_short, _ = build_dflash_budget_tree(
        anchor,
        conf[:2],
        budget=budget,
        max_depth=8,
        enable_lookup=False,
        pad_token_id=3,
    )
    _assert_static_padding_invariants(t_short, budget, pad_tok=3)
    assert t_short.live_node_count == 3
    assert t_short.padded_count == budget - 3

    t_empty, q_empty = build_dflash_budget_tree(
        anchor,
        [],
        budget=budget,
        max_depth=8,
        enable_lookup=False,
    )
    _assert_static_padding_invariants(t_empty, budget, pad_tok=anchor)
    assert t_empty.live_node_count == 1
    assert t_empty.padded_count == budget - 1
    assert q_empty == {}


def test_tree_propose_prefix_lookup_duck_typing_and_validation() -> None:
    anchor = 2
    # High-confidence depth 0..1 prefix followed by uncertain depth 2..3.
    rows = [
        SimpleNamespace(token_ids=[10, 10, 11], probs=[0.50, 0.45, 0.05]),  # duplicate 10 merged -> 0.95
        SimpleNamespace(token_ids=mx.array([20, 21]), probs=mx.array([0.96, 0.04])),
        SimpleNamespace(token_ids=[30, 31, 32], probs=[0.40, 0.35, 0.25]),
    ]
    # History matches [anchor=2, 10, 20] -> continuation [77, 78].
    history = [9, 2, 10, 20, 77, 78, 1, 3, 9]
    tree, q_map = build_dflash_budget_tree(
        anchor,
        rows,
        budget=12,
        max_depth=6,
        history_tail=history,
        enable_lookup=True,
        branch_entropy_threshold=0.6,
    )
    assert 77 in tree.token_ids
    assert 78 in tree.token_ids
    assert abs(q_map[0].probability(10) - 0.95) < 1e-12

    # Verification ignores padded tail rows even when target logits are full [1, B, V]
    # with extreme/NaN values in padded slots.
    vocab = 128
    logits = np.full((1, 12, vocab), -10.0, dtype=np.float32)
    logits[0, 0, 10] = 5.0
    logits[0, 1, 20] = 5.0
    logits[0, 2, 77] = 5.0  # hits lookup sibling!
    node_77 = tree.token_ids.index(77)
    logits[0, node_77, 78] = 5.0
    node_78 = tree.token_ids.index(78)
    logits[0, node_78, 42] = 5.0
    # Poison padded tail rows (live_node_count .. 11) with NaN to prove they are untouched.
    logits[0, tree.live_node_count :, :] = np.nan

    acc_toks, acc_nodes, bonus = verify_tree_greedy(tree, logits)
    assert acc_toks == [10, 20, 77, 78]
    assert bonus == 42
    assert all(idx < tree.live_node_count for idx in acc_nodes)

    s_toks, s_nodes, s_bonus = verify_tree_stochastic(
        tree,
        q_map,
        logits,
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        rng_key=np.random.default_rng(7),
    )
    assert all(idx < tree.live_node_count for idx in s_nodes)
    assert 0 <= s_bonus < vocab
    assert len(s_nodes) == len(s_toks) + 1

    with pytest.raises(ValueError, match="budget"):
        build_dflash_budget_tree(anchor, rows, budget=10, max_depth=6)
    with pytest.raises(ValueError, match="max_depth"):
        build_dflash_budget_tree(anchor, rows, budget=8, max_depth=9)
    with pytest.raises(NonFiniteLogitsError):
        build_dflash_budget_tree(
            anchor,
            [SimpleNamespace(token_ids=[1, 2], probs=[float("nan"), 1.0])],
            budget=8,
            max_depth=4,
        )
    with pytest.raises(ValueError, match="non-negative"):
        build_dflash_budget_tree(
            anchor,
            [SimpleNamespace(token_ids=[1, 2], probs=[-0.1, 1.1])],
            budget=8,
            max_depth=4,
        )


def test_class_b_unbiasedness_deterministic_and_stochastic_qwen4_sampler() -> None:
    """Verify exact Class B marginal distribution at native Qwen4 sampler (T=1.0, p=0.95, k=20)."""

    vocab = 32
    temp, top_p, top_k = 1.0, 0.95, 20
    gen_setup = np.random.default_rng(20261207)

    # Deliberately mismatched draft vs target distributions to expose any rejection bias.
    raw_draft_logits = gen_setup.normal(0.0, 1.2, size=(5, vocab))
    draft_rows = []
    for d in range(5):
        qd = _shape_distribution_np(
            raw_draft_logits[d], is_logits=True, temperature=temp, top_p=top_p, top_k=top_k
        )
        nz = np.flatnonzero(qd > 0.0)
        draft_rows.append(SparseDistribution(nz, qd[nz], vocab_size=vocab))

    root_target_logits = gen_setup.normal(0.0, 1.1, size=(vocab,))
    child_target_logits = gen_setup.normal(0.0, 1.1, size=(vocab, vocab))
    target_root_p = _shape_distribution_np(
        root_target_logits, is_logits=True, temperature=temp, top_p=top_p, top_k=top_k
    )

    history = [3, 4, 1, 15, 16, 17, 2, 3, 4, 1]

    # Case A: Deterministic top-k + lookup tree (fixed tree across 30,000 trials).
    tree_det, q_det = build_dflash_budget_tree(
        1,
        draft_rows,
        budget=12,
        max_depth=6,
        history_tail=history,
        enable_lookup=True,
        branch_entropy_threshold=0.5,
        stochastic=False,
    )
    assert len(tree_det.children_of[0]) >= 2
    assert tree_det.lookup_count >= 1
    logits_det = np.zeros((1, 12, vocab), dtype=np.float64)
    logits_det[0, 0] = root_target_logits
    for node in range(1, tree_det.live_node_count):
        logits_det[0, node] = child_target_logits[tree_det.token_ids[node]]

    n_trials_det = 30_000
    rng_det = np.random.default_rng(101)
    first_counts_det = np.zeros((vocab,), dtype=np.int64)
    cond_tok = int(tree_det.token_ids[tree_det.children_of[0][0]])
    second_counts_det = np.zeros((vocab,), dtype=np.int64)
    for _ in range(n_trials_det):
        acc_t, _acc_n, bonus = verify_tree_stochastic(
            tree_det, q_det, logits_det, temp, top_p, top_k, rng_det
        )
        emitted = acc_t + [bonus]
        first_counts_det[emitted[0]] += 1
        if len(acc_t) >= 1 and acc_t[0] == cond_tok:
            second_counts_det[emitted[1]] += 1

    fit_det_0 = evaluate_marginal_fit_np(first_counts_det, target_root_p)
    assert fit_det_0.tvd < 0.015, f"det pos0 biased: {fit_det_0}"
    assert fit_det_0.p_value > 0.001, f"det pos0 chi2 fail: {fit_det_0}"

    if int(np.sum(second_counts_det)) >= 1000:
        target_child_p = _shape_distribution_np(
            child_target_logits[cond_tok],
            is_logits=True,
            temperature=temp,
            top_p=top_p,
            top_k=top_k,
        )
        fit_det_1 = evaluate_marginal_fit_np(second_counts_det, target_child_p)
        assert fit_det_1.tvd < 0.035, f"det pos1 biased: {fit_det_1}"
        assert fit_det_1.p_value > 0.001, f"det pos1 chi2 fail: {fit_det_1}"

    # Case B: Stochastic without-replacement + lookup tree (fresh tree per trial).
    # Validates deterministic-skeleton heap priorities produce zero selection bias.
    n_trials_st = 20_000
    rng_prop = np.random.default_rng(202)
    rng_ver = np.random.default_rng(303)
    first_counts_st = np.zeros((vocab,), dtype=np.int64)
    logits_st = np.zeros((12, vocab), dtype=np.float64)
    logits_st[0] = root_target_logits
    for _ in range(n_trials_st):
        tree_st, q_st = build_dflash_budget_tree(
            1,
            draft_rows,
            budget=12,
            max_depth=6,
            history_tail=history,
            enable_lookup=True,
            branch_entropy_threshold=0.5,
            stochastic=True,
            rng=rng_prop,
        )
        for node in range(1, tree_st.live_node_count):
            logits_st[node] = child_target_logits[tree_st.token_ids[node]]
        acc_t, _acc_n, bonus = verify_tree_stochastic(
            tree_st, q_st, logits_st, temp, top_p, top_k, rng_ver
        )
        first_counts_st[acc_t[0] if acc_t else bonus] += 1

    fit_st_0 = evaluate_marginal_fit_np(first_counts_st, target_root_p)
    assert fit_st_0.tvd < 0.018, f"stochastic pos0 biased: {fit_st_0}"
    assert fit_st_0.p_value > 0.001, f"stochastic pos0 chi2 fail: {fit_st_0}"


def test_tree_verify_layout_wave_steps_prefetch_and_metal31_compile() -> None:
    tree, _ = build_dflash_budget_tree(
        5,
        _mixed_coding_rows(),
        budget=12,
        max_depth=8,
        enable_lookup=False,
        branch_entropy_threshold=0.6,
    )
    layout = TreeVerifyLayout.from_draft_tree(tree, budget=12, pad_token_id=5)
    assert layout.budget == 12
    assert layout.active_nodes == tree.live_node_count
    assert layout.static_wave_offsets.shape == (STATIC_WAVE_OFFSET_LEN,)
    waves = layout.depth_waves()
    assert waves[0] == (0,)
    assert sum(len(w) for w in waves) == layout.active_nodes
    for d, wave in enumerate(waves):
        for node in wave:
            assert int(layout.depth[node]) == d
            ancs = set(layout.path_to(node))
            row = layout.attn_mask[node]
            assert set(np.flatnonzero(row).tolist()) == ancs

    # GDN breadth-first wave step: NumPy vs MLX CPU parity + zero-recompute commit.
    rng = np.random.default_rng(42)
    b, hv, hk, dv, dk = 12, 4, 2, 8, 8
    s0 = rng.normal(0.0, 0.2, size=(hv, dv, dk)).astype(np.float32)
    k = rng.normal(0.0, 0.2, size=(b, hk, dk)).astype(np.float32)
    v = rng.normal(0.0, 0.2, size=(b, hv, dv)).astype(np.float32)
    q = rng.normal(0.0, 0.2, size=(b, hk, dk)).astype(np.float32)
    decay = rng.uniform(0.7, 0.99, size=(b, hv)).astype(np.float32)
    beta = rng.uniform(0.05, 0.5, size=(b, hv)).astype(np.float32)

    g_np = gdn_tree_wave_step_np(s0, layout, k, v, decay, beta, q=q)
    g_mx = gdn_tree_wave_step_mx(
        mx.array(s0), layout, mx.array(k), mx.array(v), mx.array(decay), mx.array(beta), q=mx.array(q)
    )
    mx.eval(g_mx.node_states, g_mx.outputs)
    np.testing.assert_allclose(g_np.node_states, np.asarray(g_mx.node_states), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_np.outputs, np.asarray(g_mx.outputs), atol=1e-5, rtol=1e-5)

    # Sibling isolation: mutating sibling #2 cannot alter sibling #1's state.
    sib0, sib1 = layout.children_of[0][0], layout.children_of[0][1]
    k_mut = k.copy()
    k_mut[sib1] += 10.0
    g_mut = gdn_tree_wave_step_np(s0, layout, k_mut, v, decay, beta, q=q)
    np.testing.assert_array_equal(g_np.node_states[sib0], g_mut.node_states[sib0])

    accepted_path = layout.path_to(sib0)
    c_np = gdn_commit_accepted_state_np(s0, g_np.node_states, accepted_path, layout=layout)
    c_mx = gdn_commit_accepted_state_mx(mx.array(s0), g_mx.node_states, accepted_path, layout=layout)
    mx.eval(c_mx)
    np.testing.assert_allclose(c_np, np.asarray(c_mx), atol=1e-5, rtol=1e-5)

    # Dilated causal conv1d wave step (PLE dilation=3) NumPy vs MLX CPU parity + commit tail.
    ch, ks, dil = 6, 3, 3
    sl = (ks - 1) * dil
    cs0 = rng.normal(0.0, 0.3, size=(sl, ch)).astype(np.float32)
    nx = rng.normal(0.0, 0.3, size=(b, ch)).astype(np.float32)
    cw = rng.normal(0.0, 0.3, size=(ch, ks)).astype(np.float32)
    cb = rng.normal(0.0, 0.1, size=(ch,)).astype(np.float32)
    cv_np = conv_tree_wave_step_np(cs0, layout, nx, cw, bias=cb, dilation=dil, apply_silu=True)
    cv_mx = conv_tree_wave_step_mx(
        mx.array(cs0), layout, mx.array(nx), mx.array(cw), bias=mx.array(cb), dilation=dil, apply_silu=True
    )
    mx.eval(cv_mx.node_states, cv_mx.outputs)
    np.testing.assert_allclose(cv_np.outputs, np.asarray(cv_mx.outputs), atol=1e-5, rtol=1e-5)
    leaf_path = layout.path_to(int(waves[-1][0]))
    ref_tail = conv_gather_committed_tail_np(cs0, nx, leaf_path, state_len=sl, layout=layout)
    got_tail_np = conv_commit_accepted_state_np(cs0, cv_np.node_states, leaf_path, layout=layout)
    got_tail_mx = conv_commit_accepted_state_mx(mx.array(cs0), cv_mx.node_states, leaf_path, layout=layout)
    mx.eval(got_tail_mx)
    np.testing.assert_allclose(got_tail_np, ref_tail, atol=1e-6)
    np.testing.assert_allclose(np.asarray(got_tail_mx), ref_tail, atol=1e-6)

    # QSA KV compaction race-free parity.
    k_cache = rng.normal(0.0, 1.0, size=(2, 24, 4)).astype(np.float32)
    v_cache = rng.normal(0.0, 1.0, size=(2, 24, 4)).astype(np.float32)
    kn, vn, pn = qsa_compact_kv_slots_np(
        k_cache, v_cache, prefix_len=4, accepted_nodes=leaf_path, budget=12, layout=layout, zero_rejected=True
    )
    km, vm, pm = qsa_compact_kv_slots_mx(
        mx.array(k_cache), mx.array(v_cache), prefix_len=4, accepted_nodes=leaf_path, budget=12, layout=layout, zero_rejected=True
    )
    mx.eval(km, vm)
    assert pn.new_prefix_len == pm.new_prefix_len == 4 + len(leaf_path)
    np.testing.assert_allclose(kn, np.asarray(km), atol=1e-6)
    np.testing.assert_allclose(vn, np.asarray(vm), atol=1e-6)

    # Deduplicated n-gram prefetch planner saves reads over naive per-path traversal.
    spec = NgramHashSpec.for_qwen4_layer(vocab_size=256, ngram_size=3, heads_per_ngram=4, vocab_size_base=1009, eos_id=0)
    plan = plan_tree_ngram_prefetch(layout, [1, 0, 2, 3], spec)
    assert plan.duplicate_reads_saved_vs_paths > 0
    assert np.array_equal(np.unique(plan.unique_row_ids), plan.unique_row_ids_io_order)

    # Offline Metal 3.1 compile (-Wall -Wextra -Werror) and zero [&] lambdas.
    assert "[&]" not in TREE_VERIFY_METAL_SOURCE
    receipt = compile_tree_verify_metal_offline(std="metal3.1", warnings_as_errors=True)
    assert receipt.ok, f"Metal 3.1 compile failed: {receipt.stderr}"


def test_depth_precedence_clamping_to_16_and_zero_thrash_hysteresis(monkeypatch) -> None:
    assert DEFAULT_MAX_WIDTH == 16
    assert DEFAULT_LINEAR_WIDTH == 4
    assert SUPPORTED_SWEEP_WIDTHS == (4, 6, 8, 12, 16)
    assert MIN_DWELL_ROUNDS >= 16
    assert SWITCH_MIN_GAIN >= 0.05

    monkeypatch.delenv(ENV_DRAFT_WIDTH, raising=False)
    monkeypatch.delenv(ENV_ADAPTIVE_WIDTH, raising=False)
    monkeypatch.delenv(ENV_DEPTH_CANDIDATES, raising=False)

    # Default linear width stays 4 until GPU ABBA gating flips DEFAULT_LINEAR_WIDTH.
    assert resolve_default_linear_width() == 4
    assert resolve_default_linear_width(16) == 4
    assert resolve_default_linear_width(3) == 3

    # Default ladders up to M=16, clamping block_size > 16 cleanly to 16.
    assert default_depth_candidates(8, fused_round=True) == (4, 8)
    assert default_depth_candidates(8, fused_round=False) == (4, 6, 8)
    assert default_depth_candidates(16, fused_round=True) == (4, 6, 8, 12, 16)
    assert default_depth_candidates(16, fused_round=False) == tuple(range(4, 17))
    assert default_depth_candidates(32, fused_round=True) == (4, 6, 8, 12, 16)

    # Precedence 3: DEPTH_CANDIDATES clamps values > min(block_size, 16).
    monkeypatch.setenv(ENV_DEPTH_CANDIDATES, "4,8,24")
    pol_env = depth_policy_summary(16, fused_round=True)
    assert pol_env["candidates"] == [4, 8, 16]
    assert pol_env["candidate_source"] == "depth_candidates_env"
    assert pol_env["clamped_to_block_size"] is True

    # Precedence 2: ADAPTIVE_WIDTH=1 honors multi-width DEPTH_CANDIDATES, overrides single pin.
    monkeypatch.setenv(ENV_ADAPTIVE_WIDTH, "1")
    pol_am = depth_policy_summary(16, fused_round=True)
    assert pol_am["candidates"] == [4, 8, 16]
    assert pol_am["candidate_source"] == "adaptive_width+depth_candidates_env"
    monkeypatch.setenv(ENV_DEPTH_CANDIDATES, "4")
    pol_as = depth_policy_summary(16, fused_round=True)
    assert pol_as["candidates"] == [4, 6, 8, 12, 16]
    assert pol_as["candidate_source"] == "adaptive_width_env"

    # Precedence 1: MTPLX_BLOCK_DRAFT_WIDTH pins strictly (zero probing / zero re-records).
    for w in SUPPORTED_SWEEP_WIDTHS:
        monkeypatch.setenv(ENV_DRAFT_WIDTH, str(w))
        assert resolve_explicit_draft_width(16) == w
        assert resolve_default_linear_width(16) == w
        assert default_depth_candidates(16, fused_round=True) == (w,)
        assert resolve_explicit_draft_width(8) == min(w, 8)
        ctrl_pin = CausalDepthController(SharedDepthStats(greedy=True), block_size=16, greedy=True)
        assert ctrl_pin.candidates == (w,)
        assert ctrl_pin.propose_width_for(w) == w
        for step in range(40):
            pick, is_p = ctrl_pin.choose_width(
                context_tokens=512, remaining_tokens=200, now_ms=1000.0 + step * 500.0
            )
            assert (pick, is_p) == (w, False)
            ctrl_pin.observe(
                verify_width=pick, accepted=w - 1, round_ms=12.0, context_tokens=512, now_ms=1000.0 + step * 500.0
            )
        assert ctrl_pin.probes_issued == 0
        assert ctrl_pin.width_switches == 0
        sel_pin = AcceptanceEmaWidthSelector(block_size=16)
        assert sel_pin.candidates == (w,)
        assert sel_pin.choose_width(remaining_tokens=200) == w

    monkeypatch.delenv(ENV_DRAFT_WIDTH, raising=False)
    monkeypatch.delenv(ENV_ADAPTIVE_WIDTH, raising=False)
    monkeypatch.delenv(ENV_DEPTH_CANDIDATES, raising=False)

    # Zero-thrash hysteresis on CausalDepthController under oscillating noisy tok/ms (100 rounds).
    shared = SharedDepthStats(base_m4_ms=10.0, per_row_ms=1.5)
    # Seed measured costs so M=4 and M=8 are nearly tied (within ~3%).
    for _ in range(5):
        shared.costs.record(0, 4, 10.0, after_reject=False, now_ms=100.0)
        shared.costs.record(0, 8, 14.2, after_reject=False, now_ms=100.0)
    ctrl = CausalDepthController(shared, block_size=8, candidates=(4, 8), stale_ms=1e9)
    rng = np.random.default_rng(77)
    chosen_history: list[int] = []
    t_ms = 200.0
    for r in range(100):
        w, is_p = ctrl.choose_width(context_tokens=512, remaining_tokens=500, now_ms=t_ms)
        chosen_history.append(w)
        # Oscillating latency & acceptance around the 4 vs 8 indifference frontier.
        jitter = 1.0 + (0.035 if r % 2 == 0 else -0.035) + float(rng.normal(0.0, 0.01))
        base_ms = 10.0 if w == 4 else 14.2
        acc = (2 if w == 4 else 4) if (r % 2 == 0) else (1 if w == 4 else 3)
        ctrl.observe(
            verify_width=w,
            accepted=acc,
            round_ms=base_ms * jitter,
            context_tokens=512,
            is_probe=is_p,
            now_ms=t_ms,
        )
        t_ms += 12.0
    switches = sum(1 for a, b in zip(chosen_history, chosen_history[1:]) if a != b)
    assert switches <= 1, f"CausalDepthController thrashed with {switches} switches"

    # Bad 2-cycle probe recovers to anchor width immediately (not trapped for min_dwell_rounds).
    shared_bad = SharedDepthStats(base_m4_ms=10.0, per_row_ms=2.0)
    ctrl_bad = CausalDepthController(shared_bad, block_size=16, candidates=(4, 6))
    for i in range(20):
        ctrl_bad.observe(verify_width=4, accepted=0, round_ms=10.0, context_tokens=256, now_ms=float(i * 10))
    pw1, ip1 = ctrl_bad.choose_width(context_tokens=256, remaining_tokens=200, now_ms=210.0)
    assert (pw1, ip1) == (6, True)
    ctrl_bad.observe(verify_width=6, accepted=0, round_ms=45.0, context_tokens=256, is_probe=True, now_ms=220.0)
    pw2, ip2 = ctrl_bad.choose_width(context_tokens=256, remaining_tokens=200, now_ms=230.0)
    assert (pw2, ip2) == (6, True)
    ctrl_bad.observe(verify_width=6, accepted=0, round_ms=40.0, context_tokens=256, is_probe=True, now_ms=240.0)
    rec_w, rec_p = ctrl_bad.choose_width(context_tokens=256, remaining_tokens=200, now_ms=250.0)
    assert (rec_w, rec_p) == (4, False)

    # Zero-thrash hysteresis on AcceptanceEmaWidthSelector under noisy alternating rounds.
    sel = AcceptanceEmaWidthSelector(
        block_size=8, candidates=(4, 8), base_m4_ms=10.0, per_row_ms=1.12
    )
    sel_hist: list[int] = []
    for r in range(100):
        w = sel.choose_width(remaining_tokens=500)
        sel_hist.append(w)
        # Alternating acceptance around p_hat ~ 0.72 and +-3.5% ms jitter.
        acc = (3 if w == 4 else 5) if (r % 2 == 0) else (1 if w == 4 else 2)
        base_ms = 10.0 if w == 4 else 14.48
        sel.observe(verify_width=w, accepted=acc, round_ms=base_ms * (1.03 if r % 2 == 0 else 0.97))
    sel_switches = sum(1 for a, b in zip(sel_hist, sel_hist[1:]) if a != b)
    assert sel_switches <= 1, f"AcceptanceEmaWidthSelector thrashed with {sel_switches} switches"

    # Explicit dwell lock verification: immediately after switching 4 -> 16,
    # 15 consecutive zero-accept rounds still hold 16; round 16 drops to 4.
    sel_dwell = AcceptanceEmaWidthSelector(block_size=16, base_m4_ms=10.0, per_row_ms=0.8)
    for _ in range(16):
        sel_dwell.observe(verify_width=4, accepted=3, round_ms=10.0)
    promoted = sel_dwell.choose_width(remaining_tokens=500)
    assert promoted >= 8
    for _ in range(15):
        sel_dwell.observe(verify_width=promoted, accepted=0, round_ms=18.0)
        assert sel_dwell.choose_width(remaining_tokens=500) == promoted
    sel_dwell.observe(verify_width=promoted, accepted=0, round_ms=18.0)
    assert sel_dwell.choose_width(remaining_tokens=500) == 4
    assert sel_dwell.switches_suppressed_hysteresis >= 10


def test_analytical_expected_tokens_per_round_beats_m4_and_matches_mc() -> None:
    anchor = 1
    profiles = {
        "confident": _confident_rows(7),
        "mixed_coding": _mixed_coding_rows(),
        "uncertain": _uncertain_rows(7),
    }
    for name, rows in profiles.items():
        lin4 = build_linear_chain_tree(anchor, rows, width=4)
        lin8 = build_linear_chain_tree(anchor, rows, width=8)
        tree8, _ = build_dflash_budget_tree(anchor, rows, budget=8, max_depth=8, enable_lookup=False)
        tree12, _ = build_dflash_budget_tree(anchor, rows, budget=12, max_depth=8, enable_lookup=False)
        tree16, _ = build_dflash_budget_tree(anchor, rows, budget=16, max_depth=8, enable_lookup=False)

        e_m4 = estimate_expected_tokens_per_round(rows, lin4)
        e_m8 = estimate_expected_tokens_per_round(rows, lin8)
        e_b8 = estimate_expected_tokens_per_round(rows, tree8)
        e_b12 = estimate_expected_tokens_per_round(rows, tree12)
        e_b16 = estimate_expected_tokens_per_round(rows, tree16)

        assert e_b8 > e_m4, f"{name}: B=8 ({e_b8:.3f}) should beat M=4 ({e_m4:.3f})"
        assert e_b12 >= e_b8 >= e_m8 - 1e-12
        assert e_b16 >= e_b12
        if name == "confident":
            assert e_b8 > e_m4 + 2.0
        if name in ("mixed_coding", "uncertain"):
            assert e_b12 > e_m8
            assert e_b16 > e_b12
        if name == "uncertain":
            assert e_b8 > e_m8 + 0.3

    # Cross-check analytical formula against Monte Carlo verify_tree_path_exact_np.
    mixed = _mixed_coding_rows(vocab_size=128)
    tree12, _ = build_dflash_budget_tree(anchor, mixed, budget=12, max_depth=8, enable_lookup=False)
    expected = estimate_expected_tokens_per_round(mixed, tree12)
    per_node_p = np.zeros((tree12.live_node_count, 128), dtype=np.float64)
    for node in range(tree12.live_node_count):
        d = tree12.depth[node]
        if d < len(mixed):
            per_node_p[node] = mixed[d].to_dense()
        else:
            per_node_p[node, 0] = 1.0
    rng = np.random.default_rng(555)
    total_emitted = 0
    trials = 10_000
    for _ in range(trials):
        res = verify_tree_path_exact_np(tree12, per_node_p, is_logits=False, temperature=1.0, rng=rng)
        total_emitted += len(res.emitted_tokens)
    emp_mean = total_emitted / float(trials)
    assert abs(emp_mean - expected) < 0.06, f"MC {emp_mean:.4f} vs analytical {expected:.4f}"


def test_module_hygiene_no_em_dash_no_ref_lambda() -> None:
    root = Path(__file__).resolve().parents[1]
    targets = [
        root / "mtplx" / "block_draft" / "tree_verify_state.py",
        root / "mtplx" / "block_draft" / "tree_propose.py",
        root / "mtplx" / "block_draft" / "depth.py",
        Path(__file__).resolve(),
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash found in {path.name}"
    assert "[&]" not in TREE_VERIFY_METAL_SOURCE
