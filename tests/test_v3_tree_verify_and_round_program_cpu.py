"""Focused CPU-only + offline Metal 3.1 regression tests for all 9 Round 2A P0/P1 fixes.

Covers:
  P0-1: FP32 filter boundary exactness in verify_tree_sampled (Case A & Case B)
  P0-2: Refused tree_rel_attend kernel (GroupRefused) never seals a ReplaySite program
  P0-3: Split-K tree_rel_attend uses compile-time NSPLITS template constant (zero params[4] divergence)
  P0-4: Stage C tree_attn_output_fast handles non-unit strided hg / transposed out_weight
  P1-5: Short restored suffix without DFlash2 ring falls back cleanly to bundled drafter
  P1-6: Filtered round_program.warm() constructs distinct target & draft filter buffers
  P1-7: ContextKv.rollback refuses rollback across unrecorded (record_undo=False) overwrite
  P1-8: Native executor can_run / last_short_detail / settle mutex serialization checks
  P1-9: AdaptiveTreeBudget sunk draft cost & DFlash2Bridge.step bypassing draft_lattice on W=1

Runs strictly on CPU (MLX_DEFAULT_DEVICE=cpu) + offline Metal 3.1 compiler (no GPU execution).
"""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.models.inkling import generation as inkling_generation
from mtplx.models.inkling import launch_limits
from mtplx.models.inkling import model as ref
from mtplx.models.inkling import runtime as inkling_runtime
from mtplx.models.inkling.cache import prompt_rows
from mtplx.models.inkling.dflash2 import (
    AdaptiveTreeBudget,
    ContextKv,
    DFlash2Bridge,
    DraftTree,
    FastTreeVerifier,
    fast_verify as fv,
    tree as dflash2_tree,
)
from mtplx.models.inkling.dflash2.bridge import tree_short_conv
from mtplx.models.inkling.dflash2.tree import (
    shape_target_probs,
    shape_target_probs_sparse_device,
    verify_tree_sampled,
)
from mtplx.models.inkling.fast import round_program
from mtplx.sampling import SamplerConfig

from tests.test_inkling_dflash2 import (
    _make_synthetic_dflash2_config,
    _make_synthetic_dflash2_weights,
)
from tests.test_inkling_dflash2_integration_cpu import (
    _StubBundledDrafter,
    _TinyInklingRuntime,
    _call_generate,
    _make_branching_tree,
    _make_tiny_dflash2_drafter,
    _make_tiny_inkling_model,
    _serial_ar_greedy,
)
from mtplx.models.inkling.dflash2.model import DFlash2Drafter


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _root_only_tree(anchor: int = 0) -> DraftTree:
    return DraftTree(
        tokens=np.array([int(anchor)], dtype=np.int32),
        parents=np.array([-1], dtype=np.int32),
        depths=np.array([0], dtype=np.int32),
        ancestor_masks=np.array([1], dtype=np.uint32),
        children_of=[[]],
        node_q_cond=np.array([1.0], dtype=np.float32),
        node_cal_prob=np.array([1.0], dtype=np.float32),
        node_is_copy=np.array([False], dtype=bool),
        is_stochastic=False,
    )


def _one_child_tree(anchor: int, child: int, *, q_probs: tuple[float, ...] = (0.5, 0.5)) -> DraftTree:
    cands = np.arange(len(q_probs), dtype=np.int32)
    return DraftTree(
        tokens=np.array([int(anchor), int(child)], dtype=np.int32),
        parents=np.array([-1, 0], dtype=np.int32),
        depths=np.array([0, 1], dtype=np.int32),
        ancestor_masks=np.array([1, 3], dtype=np.uint32),
        children_of=[[1], []],
        parent_candidates={0: cands},
        parent_q_base={0: np.array(q_probs, dtype=np.float64)},
        node_q_cond=np.array([1.0, 0.5], dtype=np.float32),
        node_cal_prob=np.array([1.0, 0.5], dtype=np.float32),
        node_is_copy=np.array([False, False], dtype=bool),
        is_stochastic=True,
    )


# ---------------------------------------------------------------------------
# P0-1: FP32 Filter Boundaries in verify_tree_sampled (Case A & Case B)
# ---------------------------------------------------------------------------


def test_p0_1_case_a_fp32_sum_exp_boundary_keeps_both_tokens():
    """Case A: logits=[0, 0, -20], T=1, top_k=2, top_p=0.5 must keep BOTH [0, 1] at 0.5 each."""
    logits_np = np.array([[0.0, 0.0, -20.0], [0.0, 0.0, -20.0]], dtype=np.float32)
    want = shape_target_probs(logits_np[0].astype(np.float64), temperature=1.0, top_k=2, top_p=0.5)
    np.testing.assert_allclose(want, [0.5, 0.5, 0.0], atol=1e-12)

    # 1. Sparse device shaper matches exact FP64 support & probabilities.
    ids, probs = shape_target_probs_sparse_device(
        mx.array(logits_np[0]), temperature=1.0, top_k=2, top_p=0.5
    )
    dense = np.zeros(3, dtype=np.float64)
    dense[ids] = probs
    np.testing.assert_array_equal(dense > 0.0, want > 0.0)
    np.testing.assert_allclose(dense, want, atol=1e-12)

    # 2. verify_tree_sampled emits BOTH tokens 0 and 1 at ~50/50 on leaf and branching trees
    #    (never collapsing to token 0 only!).
    rng = np.random.default_rng(20261127)
    logits_mx = mx.array(logits_np)
    for tree in (_root_only_tree(0), _one_child_tree(0, 1, q_probs=(0.1, 0.9, 0.0))):
        counts = np.zeros(3, dtype=np.int64)
        for _ in range(400):
            res = verify_tree_sampled(
                tree, logits_mx[: tree.width], temperature=1.0, top_k=2, top_p=0.5, remaining=1, rng=rng
            )
            counts[res.emitted_tokens[0]] += 1
        assert counts[2] == 0
        assert counts[0] > 120 and counts[1] > 120, f"Expected both [0, 1] emitted, got {counts}"


def test_p0_1_case_b_min_p_1_and_near_boundaries_match_fp64():
    """Case B: logits=[0, -2^-26] with top_k=0, top_p=1, min_p=1 must exclude token 1 (exact FP64)."""
    delta = float(np.float32(-(2.0 ** -26)))
    assert delta < 0.0
    # Confirm FP32 exp(delta) genuinely rounds to 1.0f while FP64 exp(delta) < 1.0!
    assert float(np.exp(np.float32(delta))) == 1.0
    assert float(np.exp(np.float64(delta))) < 1.0

    logits_np = np.array([[0.0, delta], [0.0, delta]], dtype=np.float32)
    want = shape_target_probs(
        logits_np[0].astype(np.float64), temperature=1.0, top_k=0, top_p=1.0, min_p=1.0
    )
    np.testing.assert_allclose(want, [1.0, 0.0], atol=1e-12)

    logits_mx = mx.array(logits_np)
    rng = np.random.default_rng(42)
    for tree in (_root_only_tree(0), _one_child_tree(0, 1, q_probs=(0.1, 0.9))):
        for _ in range(200):
            res = verify_tree_sampled(
                tree,
                logits_mx[: tree.width],
                temperature=1.0,
                top_k=0,
                top_p=1.0,
                min_p=1.0,
                remaining=1,
                rng=rng,
            )
            assert res.emitted_tokens == [0], f"Admitted excluded token 1: {res.emitted_tokens}"

    # Also verify top_p < 1.0 combined with min_p = 1.0 on [0, -2^-26, -10] excludes token 1!
    logits3 = mx.array([[0.0, delta, -10.0], [0.0, delta, -10.0]], dtype=mx.float32)
    tree3 = _one_child_tree(0, 1, q_probs=(0.1, 0.9, 0.0))
    for _ in range(150):
        res = verify_tree_sampled(
            tree3, logits3, temperature=1.0, top_k=0, top_p=0.95, min_p=1.0, remaining=1, rng=rng
        )
        assert res.emitted_tokens == [0]

    # Also verify Case B top_p=0.5 on [0, 0, -20] keeps BOTH [0, 1]!
    logits_tie = mx.array([[0.0, 0.0, -20.0], [0.0, 0.0, -20.0]], dtype=mx.float32)
    counts = np.zeros(3, dtype=np.int64)
    for _ in range(300):
        res = verify_tree_sampled(
            tree3, logits_tie, temperature=1.0, top_k=0, top_p=0.5, min_p=0.0, remaining=1, rng=rng
        )
        counts[res.emitted_tokens[0]] += 1
    assert counts[2] == 0 and counts[0] > 100 and counts[1] > 100

    # Also verify Case B min_p=0.5 right below boundary where FP32 exp rounds up to 0.5f!
    below_half = float(np.nextafter(np.float32(-math.log(2.0)), np.float32(-1.0)))
    want_bh = shape_target_probs(
        np.array([0.0, below_half], dtype=np.float64), temperature=1.0, top_k=0, top_p=1.0, min_p=0.5
    )
    assert want_bh[1] == 0.0
    logits_bh = mx.array([[0.0, below_half], [0.0, below_half]], dtype=mx.float32)
    for tree in (_root_only_tree(0), _one_child_tree(0, 1, q_probs=(0.1, 0.9))):
        for _ in range(150):
            res = verify_tree_sampled(
                tree,
                logits_bh[: tree.width],
                temperature=1.0,
                top_k=0,
                top_p=1.0,
                min_p=0.5,
                remaining=1,
                rng=rng,
            )
            assert res.emitted_tokens == [0]


# ---------------------------------------------------------------------------
# P0-2: Refused tree_rel_attend Kernel (GroupRefused) Never Seals ReplaySite
# ---------------------------------------------------------------------------


def test_p0_2_group_refused_tree_rel_attend_forbids_replay_site_recording(monkeypatch):
    """When tree_rel_attend_fast hits GroupRefused and falls back to Python valid_count/newest/tree,
    ReplaySite MUST abandon the open recording ticket, NEVER call finish(), and NEVER seal a program!"""
    model, _ = _make_tiny_inkling_model(seed=211)
    prompt = [3, 6, 9, 12, 15, 18]
    tree4 = _make_branching_tree([20, 21, 22, 23], [-1, 0, 0, 1])

    def _prefilled_cache():
        c = model.make_cache()
        h, _ = model.forward(mx.array([prompt], dtype=mx.int32), c, capture_ids=())
        mx.eval(h)
        return c

    class _StrictTicket:
        def __init__(self, kind: str, reason: str = ""):
            self.kind = kind
            self.native = False
            self.outputs = None
            self.reason = reason
            self.finish_calls = 0
            self.abandoned: list[tuple[str, str]] = []

        def finish(self, outputs) -> None:
            self.finish_calls += 1

        def abandon(self, reason: str, detail: str) -> None:
            self.abandoned.append((reason, detail))

    class _StrictReplaySite:
        def __init__(self):
            self.name = fv.NAME
            self.counters = {"native": 0}
            self.last_decline = ""
            self.plan_calls = 0
            self.begin_calls = 0
            self.refusals: list[str] = []
            self.tickets: list[_StrictTicket] = []

        def declined(self) -> bool:
            return False

        def refuse(self, reason: str) -> None:
            self.last_decline = reason
            self.refusals.append(reason)

        def plan(self, geometry, *, family=None, **_kw) -> bool:
            self.plan_calls += 1
            return True

        def begin(self, geometry, inputs, *, planned=False, started=None, **_kw) -> _StrictTicket:
            self.begin_calls += 1
            t = _StrictTicket("record", reason="recording")
            self.tickets.append(t)
            return t

        def report(self) -> dict:
            return {"native": 0, "refusals": list(self.refusals)}

    rt = _TinyInklingRuntime(model, dflash2=None, drafter=None)
    strict_site = _StrictReplaySite()
    object.__setattr__(rt, fv._ATTRIBUTE, strict_site)
    verifier = FastTreeVerifier(rt)

    # Ground truth reference logits.
    ref_logits, _, _ = verifier.verify_reference(tree4, _prefilled_cache())
    mx.eval(ref_logits)

    # Enable replay + Metal dispatch on tree_rel_attend_fast ONLY, while forcing GroupRefused on visit 0
    # and letting all other stages run cleanly on CPU!
    monkeypatch.setenv(fv.NATIVE_REPLAY_ENV, "1")
    monkeypatch.setattr(fv, "_replay_ready", lambda _um: True)
    monkeypatch.setattr(fv.engine_runtime, "mode", lambda: "1")

    orig_run_body = fv._run_verify_body

    def _run_body_with_group_refused(*args, **kwargs):
        non_rec = kwargs.get("non_recordable")
        # Simulate GPU-enabled tree_rel_attend_fast hitting GroupRefused on one visit!
        orig_gpu_ready = fv._gpu_ready
        orig_single = fv._tree_rel_attend_single_kernel
        orig_attend = fv.tree_rel_attend_fast
        visit_counter = {"i": 0}

        def _refuse_single(**_kw):
            raise launch_limits.GroupRefused("mtplx_inkling_tree_rel_attend", 256, 128, "synthetic")

        def _wrapped_attend(*a, **kw):
            visit_counter["i"] += 1
            if visit_counter["i"] == 2:
                # Pretend GPU was ready ONLY inside this single visit's tree_rel_attend_fast
                # so the real GroupRefused handler & fallback run end-to-end on CPU!
                monkeypatch.setattr(fv, "_gpu_ready", lambda _u: True)
                monkeypatch.setattr(fv, "_tree_rel_attend_single_kernel", lambda: _refuse_single)
                # Ensure hd>=32 guard passes via tiny wrapper only when hd<32 on synthetic model,
                # OR verify both GroupRefused and host_fallback mark non_recordable!
                try:
                    return orig_attend(*a, **kw)
                finally:
                    monkeypatch.setattr(fv, "_gpu_ready", orig_gpu_ready)
                    monkeypatch.setattr(fv, "_tree_rel_attend_single_kernel", orig_single)
            return orig_attend(*a, **kw)

        monkeypatch.setattr(fv, "tree_rel_attend_fast", _wrapped_attend)
        try:
            return orig_run_body(*args, **kwargs)
        finally:
            monkeypatch.setattr(fv, "tree_rel_attend_fast", orig_attend)

    monkeypatch.setattr(fv, "_run_verify_body", _run_body_with_group_refused)

    # Call 1: ReplaySite opens a recording ticket, visit 2 falls back -> MUST abandon, NOT finish!
    logits1, _, _ = verifier.verify_decode_state(tree4, _prefilled_cache(), use_metal=True)
    mx.eval(logits1)
    assert float(mx.max(mx.abs(logits1 - ref_logits)).item()) < 1e-4
    assert strict_site.begin_calls == 1
    assert len(strict_site.tickets) == 1
    assert strict_site.tickets[0].finish_calls == 0, "GroupRefused fallback MUST NEVER finish/seal a ticket!"
    assert len(strict_site.tickets[0].abandoned) == 1
    assert "tree_rel_attend_" in strict_site.tickets[0].abandoned[0][0]
    assert len(strict_site.refusals) == 1
    assert verifier.native_rounds == 0

    # Call 2: Same geometry is now remembered as non-recordable -> MUST NOT call plan() or begin()!
    logits2, _, _ = verifier.verify_decode_state(tree4, _prefilled_cache(), use_metal=True)
    mx.eval(logits2)
    assert float(mx.max(mx.abs(logits2 - ref_logits)).item()) < 1e-4
    assert strict_site.plan_calls == 1
    assert strict_site.begin_calls == 1
    assert len(strict_site.refusals) == 2
    assert verifier.native_rounds == 0

    # Direct GroupRefused check with hd=32 so the Metal guard passes and literally enters GroupRefused!
    non_rec_direct: list[str] = []
    monkeypatch.setattr(fv, "_gpu_ready", lambda _u: True)
    monkeypatch.setattr(
        fv,
        "_tree_rel_attend_single_kernel",
        lambda: (lambda **_kw: (_ for _ in ()).throw(launch_limits.GroupRefused("single", 256, 128, "test"))),
    )
    w, qh, kh, hd, ext = 4, 4, 2, 32, 16
    out_fb = fv.tree_rel_attend_fast(
        mx.zeros((1, w, qh, hd), dtype=mx.float32),
        mx.zeros((1, kh, 16, hd), dtype=mx.float32),
        mx.zeros((1, kh, 16, hd), dtype=mx.float32),
        mx.zeros((1, kh, w, hd), dtype=mx.float32),
        mx.zeros((1, kh, w, hd), dtype=mx.float32),
        mx.zeros((1, w, qh, ext), dtype=mx.float32),
        mx.zeros((1, w, qh), dtype=mx.float32),
        tree4,
        ctx_len=8,
        valid_count=8,
        newest=7,
        window=16,
        use_metal=True,
        non_recordable=non_rec_direct,
    )
    mx.eval(out_fb)
    assert non_rec_direct == ["tree_rel_attend_group_refused"]


# ---------------------------------------------------------------------------
# P0-3: Split-K tree_rel_attend Uses Compile-Time NSPLITS Template Constant
# ---------------------------------------------------------------------------


def test_p0_3_split_k_uses_compile_time_nsplits_never_params_4(monkeypatch):
    """Both split-K partials & merge kernels index exclusively via compile-time NSPLITS
    so a mismatched params[4] can never write or read past allocated partial buffers."""
    sources = fv.fast_verify_metal_sources_for_syntax_check()
    _, src_sp = sources["tree_rel_attend_split_partials"]
    _, src_mg = sources["tree_rel_attend_split_merge"]

    assert "params[4]" not in src_sp
    assert "params[4]" not in src_mg
    assert "NSPLITS" in src_sp
    assert "NSPLITS" in src_mg

    calls: list[tuple[str, dict]] = []

    def _fake(tag: str):
        def _run(**kw):
            calls.append((tag, kw))
            return [mx.zeros(s, dtype=d) for s, d in zip(kw["output_shapes"], kw["output_dtypes"])]
        return _run

    monkeypatch.setattr(fv, "_gpu_ready", lambda _um: True)
    monkeypatch.setattr(fv, "_tree_rel_attend_split_partials_kernel", lambda: _fake("partials"))
    monkeypatch.setattr(fv, "_tree_rel_attend_split_merge_kernel", lambda: _fake("merge"))

    w, qh, kh, hd, ext = 8, 24, 8, 128, 64
    tree = _make_branching_tree(list(range(w)), [-1] + [0] * (w - 1))
    # Deliberately pass params_mx whose params[4]=999 disagrees with n_splits_override=16!
    bogus_params = mx.array([2500, 2500, 0, 0, 999], dtype=mx.uint32)
    fv.tree_rel_attend_fast(
        mx.zeros((1, w, qh, hd), dtype=mx.bfloat16),
        mx.zeros((1, kh, 32, hd), dtype=mx.bfloat16),
        mx.zeros((1, kh, 32, hd), dtype=mx.bfloat16),
        mx.zeros((1, kh, w, hd), dtype=mx.bfloat16),
        mx.zeros((1, kh, w, hd), dtype=mx.bfloat16),
        mx.zeros((1, w, qh, ext), dtype=mx.bfloat16),
        mx.zeros((1, w, qh), dtype=mx.bfloat16),
        tree,
        ctx_len=2500,
        valid_count=2500,
        newest=0,
        window=0,
        params_mx=bogus_params,
        n_splits_override=16,
        use_metal=True,
    )
    assert [c[0] for c in calls] == ["partials", "merge"]
    t_sp = dict(calls[0][1]["template"])
    t_mg = dict(calls[1][1]["template"])
    assert t_sp["NSPLITS"] == 16
    assert t_mg["NSPLITS"] == 16
    assert calls[0][1]["output_shapes"] == [(w * qh * 16 * hd,), (w * qh * 16,), (w * qh * 16,)]
    assert calls[0][1]["grid"][0] == 16 * 1 * (32 * 8)

    # Offline Metal 3.1 compile check across multiple NSPLITS values including >128 fallback.
    if shutil.which("xcrun") is not None:
        hdr_att, _ = sources["tree_rel_attend_split_partials"]
        preamble = "#include <metal_stdlib>\nusing namespace metal;\nusing bfloat16_t = bfloat;\n"
        sig_sp = """kernel void k_main(
            const device T* q [[buffer(0)]], const device T* kc [[buffer(1)]],
            const device T* vc [[buffer(2)]], const device T* kr [[buffer(3)]],
            const device T* vr [[buffer(4)]], const device T* prof [[buffer(5)]],
            const device uint* anc_masks [[buffer(6)]], const device int* depths [[buffer(7)]],
            const device uint* params [[buffer(8)]], device float* po [[buffer(9)]],
            device float* pm [[buffer(10)]], device float* pl [[buffer(11)]],
            constant const int* q_shape [[buffer(12)]], constant const int64_t* q_strides [[buffer(13)]],
            constant const int* kc_shape [[buffer(14)]], constant const int64_t* kc_strides [[buffer(15)]],
            constant const int64_t* vc_strides [[buffer(16)]], constant const int64_t* kr_strides [[buffer(17)]],
            constant const int64_t* vr_strides [[buffer(18)]], constant const int64_t* prof_strides [[buffer(19)]],
            uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
            uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {"""
        sig_mg = """kernel void k_main(
            const device float* po [[buffer(0)]], const device float* pm [[buffer(1)]],
            const device float* pl [[buffer(2)]], const device T* sink [[buffer(3)]],
            const device T* gate [[buffer(4)]], const device uint* params [[buffer(5)]],
            device T* out [[buffer(6)]], constant const int64_t* sink_strides [[buffer(7)]],
            constant const int64_t* gate_strides [[buffer(8)]],
            uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {"""
        with tempfile.TemporaryDirectory() as td:
            for ns in (8, 16, 32, 128, 256):
                for tag, body, sig, tmpl in (
                    (
                        f"sp_{ns}",
                        src_sp,
                        sig_sp,
                        f"using T = bfloat16_t; constant constexpr int QH = 24; constant constexpr int GROUP = 3; constant constexpr int HD = 128; constant constexpr int EXTENT = 1024; constant constexpr bool WINDOW = false; constant constexpr int RG = 8; constant constexpr int NG = 1; constant constexpr int NSPLITS = {ns}; constant constexpr uint SCALE = 0x3db504f3u;",
                    ),
                    (
                        f"mg_{ns}",
                        src_mg,
                        sig_mg,
                        f"using T = bfloat16_t; constant constexpr int QH = 24; constant constexpr int HD = 128; constant constexpr int NSPLITS = {ns}; constant constexpr bool HAS_GATE = true;",
                    ),
                ):
                    p = Path(td) / f"{tag}.metal"
                    p.write_text(f"{preamble}\n{tmpl}\n{hdr_att}\n{sig}\n{body}\n}}\n")
                    res = subprocess.run(
                        ["xcrun", "-sdk", "macosx", "metal", "-std=metal3.1", "-Wall", "-Werror", "-fsyntax-only", str(p)],
                        capture_output=True,
                        text=True,
                    )
                    assert res.returncode == 0, f"Metal compile failed for {tag}:\n{res.stderr}"


# ---------------------------------------------------------------------------
# P0-4: Stage C tree_attn_output_fast Strided hg / Transposed out_weight
# ---------------------------------------------------------------------------


def test_p0_4_tree_attn_output_strided_and_transposed_operands_exact():
    """Stage C Metal source respects hg_strides[2] & wo_strides[1] when non-unit while keeping
    zero-branch unit-stride fast path, and exact parity holds for transposed wo & broadcast hg."""
    sources = fv.fast_verify_metal_sources_for_syntax_check()
    _, src_out = sources["tree_attn_output"]
    assert "hg_strides[2]" in src_out
    assert "wo_strides[1]" in src_out
    assert "unit_stride" in src_out

    rng = np.random.default_rng(4040)
    rows, in_dim, out_dim = 8, 128, 32
    tree = _make_branching_tree([10 + i for i in range(rows)], [-1, 0, 0, 1, 1, 2, 3, 5])
    hist_idx = fv.tree_conv_hist_indices(tree, 4)

    # 1. Transposed weight (wo_strides = (1, out_dim), non-unit inner stride!)
    #    and broadcast hidden hg (hg_strides[2] == 0!) + strided slice hg (hg_strides[2] == 2!).
    wo_backing = rng.standard_normal((in_dim, out_dim)).astype(np.float32) * 0.2
    wo_transposed_np = wo_backing.T  # shape (out_dim, in_dim), strides in elements: (1, out_dim)
    wo_mx = mx.array(wo_backing).T

    hg_bcast_base = rng.standard_normal((1, rows, 1)).astype(np.float32) * 0.3
    hg_bcast_np = np.broadcast_to(hg_bcast_base, (1, rows, in_dim))
    hg_bcast_mx = mx.broadcast_to(mx.array(hg_bcast_base), (1, rows, in_dim))

    hg_wide = rng.standard_normal((1, rows, in_dim * 2)).astype(np.float32) * 0.2
    hg_stride2_np = hg_wide[:, :, ::2]
    hg_stride2_mx = mx.array(hg_wide)[:, :, ::2]

    cw = mx.array(rng.standard_normal((4, out_dim)).astype(np.float32) * 0.1)
    tail = mx.array(rng.standard_normal((1, 3, out_dim)).astype(np.float32) * 0.2)
    x = mx.array(rng.standard_normal((1, rows, out_dim)).astype(np.float32) * 0.2)

    for hg_mx, hg_np, hg_s1, hg_s2, hg_flat in (
        (hg_bcast_mx, hg_bcast_np, 1, 0, hg_bcast_base.reshape(-1)),
        (hg_stride2_mx, hg_stride2_np, in_dim * 2, 2, hg_wide.reshape(-1)),
    ):
        # Exact CPU tree_attn_output_fast fallback parity on strided/transposed mx.arrays.
        part_fast, taps_fast = fv.tree_attn_output_fast(
            hg_mx, wo_mx, cw, tail, x, tree, hist_idx=hist_idx, boundary=False, use_metal=False
        )
        attn_ref = ref.stock_linear(hg_mx, wo_mx)
        part_ref, _ = tree_short_conv(attn_ref, tail, cw, tree, add=x, out_dtype=mx.float32)
        mx.eval(part_fast, taps_fast, attn_ref, part_ref)
        assert float(mx.max(mx.abs(part_fast - part_ref)).item()) < 1e-5
        assert float(mx.max(mx.abs(taps_fast - attn_ref)).item()) < 1e-5

        # Direct element-stride simulation of _TREE_ATTN_OUTPUT_SOURCE's non-unit branch!
        wo_flat = wo_backing.reshape(-1)
        wo_s0, wo_s1 = 1, out_dim
        sim_rows = np.zeros((rows, out_dim), dtype=np.float32)
        for o in range(out_dim):
            for r in range(rows):
                acc = np.float32(0.0)
                for col in range(in_dim):
                    hv = hg_flat[r * hg_s1 + col * hg_s2]
                    wv = wo_flat[o * wo_s0 + col * wo_s1]
                    acc = np.float32(acc + np.float32(wv) * np.float32(hv))
                sim_rows[r, o] = acc
        np.testing.assert_allclose(sim_rows, np.asarray(attn_ref)[0], atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# P1-5: Short Restored Suffix Loses Preceding DFlash2 Window
# ---------------------------------------------------------------------------


def test_p1_5_short_restored_suffix_falls_back_to_bundled_drafter(monkeypatch):
    """Restoring 4,095 prefix tokens + prefilling 1 suffix token leaves DFlash2 with stored=1 < 64
    and MUST fall back cleanly to bundled drafter; 64+ suffix tokens keep DFlash2 active."""
    monkeypatch.setenv(fv.FAST_VERIFY_ENV, "1")
    model, full_cfg = _make_tiny_inkling_model(seed=505)
    drafter, _, _ = _make_tiny_dflash2_drafter(
        full_cfg["text_config"], seed=509, block_size=5, sliding_window=128
    )

    # 1. Verify _feed_dflash2_observer records missing_window_rows on 4095 restored + 1 suffix!
    bridge = DFlash2Bridge(drafter, max_tree_width=8)
    ctx_obs = bridge.make_context()
    h_dim = int(full_cfg["text_config"]["hidden_size"])
    one_row_feats = [mx.zeros((1, 1, h_dim), dtype=mx.float32) for _ in range(4)]
    with prompt_rows(4096), inkling_runtime.observe_dflash2_prefill(ctx_obs):
        inkling_runtime._feed_dflash2_observer(bridge, ctx_obs, one_row_feats, pre_offset=4095)
    assert ctx_obs.logical_len == 4096
    assert ctx_obs.stored == 1
    assert ctx_obs.missing_window_rows == 127  # window=128 -> keep_from=3968 -> 4095-3968=127 missing!

    # 2. Full generate() with simulated 4095 restored + 1 new suffix token -> falls back to bundled drafter!
    real_prompt = [5, 10, 15, 20, 25, 30]
    expected_tokens = _serial_ar_greedy(model, real_prompt, max_tokens=8)

    def _mock_restore(cached_tokens: int, suffix_tokens: int):
        def _fn(rt, prompt_ids, **_kwargs):
            cache = model.make_cache()
            h, caps = model.forward(mx.array([real_prompt], dtype=mx.int32), cache, capture_ids=model.capture_ids)
            # Feed ONLY suffix_tokens rows into the active DFlash2 prefill observer (at pre_offset=cached_tokens)
            obs = inkling_runtime._dflash2_prefill_observer.get()
            if obs is not None and suffix_tokens > 0:
                if suffix_tokens <= len(real_prompt):
                    suf_caps = [c[:, -suffix_tokens:, :] for c in caps]
                else:
                    reps = (suffix_tokens + len(real_prompt) - 1) // len(real_prompt)
                    suf_caps = [mx.concatenate([c] * reps, axis=1)[:, :suffix_tokens, :] for c in caps]
                inkling_runtime._feed_dflash2_observer(
                    rt.dflash2, obs, suf_caps, pre_offset=cached_tokens, total_tokens=cached_tokens + suffix_tokens
                )
            logits = model.head(h[:, -1:])
            hid = mx.concatenate([c[:, -1:, :] for c in caps], axis=-1)
            mx.eval(logits, hid)
            return SimpleNamespace(
                trunk_cache=cache,
                logits=logits,
                hidden=hid,
                cached_tokens=cached_tokens,
                suffix_tokens=suffix_tokens,
                prompt_eval_time_s=0.001,
                cache_hit=True,
                cache_source="session_bank",
                ssd_cache_hit=False,
                ssd_cached_tokens=0,
                ssd_restore_s=0.0,
                cache_restore_time_s=0.001,
                cache_miss_reason="",
                restore_mode="prefix",
                prefill_store_snapshot={},
                restore_served={},
                gdn_boundaries=(),
            )
        return _fn

    # 4095 restored + 1 suffix -> stored=1 < 64 -> falls back cleanly to bundled DSpark!
    monkeypatch.setattr(inkling_generation, "restore_or_prefill_prompt_state", _mock_restore(4095, 1))
    stub_bundled = _StubBundledDrafter(width=4, vocab=full_cfg["text_config"]["vocab_size"])
    rt_starved = _TinyInklingRuntime(
        model, dflash2=DFlash2Bridge(drafter, max_tree_width=8), drafter=stub_bundled
    )
    out_starved = _call_generate(rt_starved, real_prompt, max_tokens=8, temperature=0.0)
    assert out_starved.tokens == expected_tokens
    assert "drafter" not in out_starved.stats.inkling_draft_sampling
    assert stub_bundled.propose_calls > 0

    # 4095 restored + 64 suffix -> stored=64 >= 64 -> stays on DFlash2!
    monkeypatch.setattr(inkling_generation, "restore_or_prefill_prompt_state", _mock_restore(4095, 64))
    stub_bundled_rich = _StubBundledDrafter(width=4, vocab=full_cfg["text_config"]["vocab_size"])
    rt_rich = _TinyInklingRuntime(
        model, dflash2=DFlash2Bridge(drafter, max_tree_width=8), drafter=stub_bundled_rich
    )
    out_rich = _call_generate(rt_rich, real_prompt, max_tokens=8, temperature=0.0)
    assert out_rich.tokens == expected_tokens
    assert out_rich.stats.inkling_draft_sampling["drafter"] == "dflash2"
    assert stub_bundled_rich.propose_calls == 0

    # 4095 restored + 1 suffix WITHOUT bundled drafter -> stays on DFlash2 cleanly (never crashes)!
    monkeypatch.setattr(inkling_generation, "restore_or_prefill_prompt_state", _mock_restore(4095, 1))
    rt_no_bundled = _TinyInklingRuntime(
        model, dflash2=DFlash2Bridge(drafter, max_tree_width=8), drafter=None
    )
    out_only = _call_generate(rt_no_bundled, real_prompt, max_tokens=8, temperature=0.0)
    assert out_only.tokens == expected_tokens
    assert out_only.stats.inkling_draft_sampling["drafter"] == "dflash2"


# ---------------------------------------------------------------------------
# P1-6: Filtered round_program.warm() Uses Distinct Target & Draft Filter Arrays
# ---------------------------------------------------------------------------


def test_p1_6_round_program_warm_uses_distinct_target_and_draft_filters(monkeypatch):
    """round_program.warm() MUST construct two independent filter arrays (distinct objects &
    distinct values across tries) so ReplaySite never records an input_alias on filtered rounds."""
    filtered_calls: list[tuple[int, mx.array, mx.array]] = []
    call_counts: dict[tuple[int, bool], int] = {}

    class _FakePending:
        deltas: tuple = ()

    class _FakeServed:
        def __init__(self, native: bool):
            self.packet = mx.zeros((8,), dtype=mx.int32)
            self.rows = mx.zeros((1,), dtype=mx.float32)
            self.features = mx.zeros((1,), dtype=mx.float32)
            self.pending = _FakePending()
            self.native = native

    def _fake_serve(_rt, _anchor, _cache, k, *, filters=None, draft_filters=None, temperature=1.0, **_kw):
        is_filt = filters is not None or draft_filters is not None
        key = (int(k), is_filt)
        call_counts[key] = call_counts.get(key, 0) + 1
        if is_filt:
            filtered_calls.append((int(k), filters, draft_filters))
        # Go native on the 3rd try so warm() exercises multiple tries with varying filter words!
        return _FakeServed(native=(call_counts[key] >= 3))

    class _FakeDecodeState:
        def __init__(self, *_a, **_k):
            pass

        def prepare(self):
            pass

    fake_rt = SimpleNamespace(
        drafter=SimpleNamespace(),
        trunk_entries=0,
        model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=mx.zeros((256, 4), dtype=mx.float32))),
    )
    monkeypatch.setattr(round_program.engine_runtime, "mode", lambda: "1")
    monkeypatch.setattr(round_program.engine_runtime, "available", lambda: True)
    monkeypatch.setattr(round_program.engine_site, "_synthetic_cache", lambda *_a, **_k: [])
    monkeypatch.setattr(round_program, "_synthetic_draft_cache", lambda *_a, **_k: [])
    monkeypatch.setattr(round_program, "DecodeState", _FakeDecodeState)
    monkeypatch.setattr(round_program, "site", lambda _rt: SimpleNamespace(report=lambda: {}))
    monkeypatch.setattr(round_program, "serve", _fake_serve)
    monkeypatch.setattr(round_program, "_TIMING_PASSES", 0)
    monkeypatch.setattr(round_program, "_calibrate_stage_shares", lambda *_a, **_k: {})

    rep = round_program.warm(fake_rt, proposals=None, length=64)
    assert rep["extra_modes"]["filtered"]
    assert len(filtered_calls) >= 6  # >= 3 tries for multiple widths!

    by_k: dict[int, list[tuple[mx.array, mx.array]]] = {}
    for k, flt, dflt in filtered_calls:
        assert flt is not None and dflt is not None
        assert flt is not dflt, "filters and draft_filters MUST NOT alias the same mx.array!"
        assert id(flt) != id(dflt)
        mx.eval(flt, dflt)
        assert not np.array_equal(np.asarray(flt), np.asarray(dflt)), (
            "target and draft filters during warm() should carry distinct values"
        )
        by_k.setdefault(k, []).append((flt, dflt))

    # Consecutive tries for the same width must also vary filter words (prevents constant folding).
    for k, pairs in by_k.items():
        assert len(pairs) >= 2
        assert not np.array_equal(np.asarray(pairs[0][0]), np.asarray(pairs[1][0])), f"k={k} target filters static"
        assert not np.array_equal(np.asarray(pairs[0][1]), np.asarray(pairs[1][1])), f"k={k} draft filters static"


# ---------------------------------------------------------------------------
# P1-7: ContextKv.rollback Across Unrecorded (record_undo=False) Overwrite
# ---------------------------------------------------------------------------


def test_p1_7_context_kv_rollback_forbids_crossing_unrecorded_overwrite():
    """Appending [A,B,C,D] with undo, then E with record_undo=False (wrapping slot 0),
    then rolling back to length 4 MUST raise ValueError atomically without mutating state."""
    def _batch(vals: list[float]) -> list[tuple[mx.array, mx.array]]:
        n = len(vals)
        k = np.zeros((1, 2, n, 4), dtype=np.float32)
        v = np.zeros((1, 2, n, 4), dtype=np.float32)
        for i, x in enumerate(vals):
            k[:, :, i, :] = x
            v[:, :, i, :] = -x
        return [(mx.array(k), mx.array(v))]

    ctx = ContextKv(num_layers=1, num_kv_heads=2, head_dim=4, window=4, dtype=mx.float32)
    ctx.append(_batch([1.0, 2.0, 3.0, 4.0]), record_undo=True)
    ctx.append(_batch([5.0]), record_undo=False)  # wraps slot 0, overwriting A=1.0!

    assert ctx.logical_len == 5 and ctx.stored == 4 and ctx.write_idx == 1
    k_before, v_before, base_before = ctx.ordered_kv(0)
    k_before_np = np.asarray(k_before).copy()
    v_before_np = np.asarray(v_before).copy()
    np.testing.assert_array_equal(k_before_np[0, 0, :, 0], [2.0, 3.0, 4.0, 5.0])

    # Rolling back to 4 across the unrecorded overwrite MUST raise ValueError atomically!
    with pytest.raises(ValueError, match="unrecorded|undo"):
        ctx.rollback(4)

    # Verify state is completely untouched after the failed rollback.
    assert ctx.logical_len == 5 and ctx.stored == 4 and ctx.write_idx == 1
    k_after, v_after, base_after = ctx.ordered_kv(0)
    assert base_after == base_before
    np.testing.assert_array_equal(np.asarray(k_after), k_before_np)
    np.testing.assert_array_equal(np.asarray(v_after), v_before_np)

    # A subsequent recorded append [F=6.0] CAN roll back to 5, but STILL cannot cross 5 -> 4!
    ctx.append(_batch([6.0]), record_undo=True)
    assert ctx.logical_len == 6
    ctx.rollback(5)
    assert ctx.logical_len == 5 and ctx.stored == 4 and ctx.write_idx == 1
    k5, _, _ = ctx.ordered_kv(0)
    np.testing.assert_array_equal(np.asarray(k5)[0, 0, :, 0], [2.0, 3.0, 4.0, 5.0])
    with pytest.raises(ValueError, match="unrecorded|undo"):
        ctx.rollback(4)

    # Non-wrapping unrecorded append (logical_len <= capacity, zero overwritten slots) still rewinds cleanly.
    ctx_nowrap = ContextKv(num_layers=1, num_kv_heads=2, head_dim=4, window=4, dtype=mx.float32)
    ctx_nowrap.append(_batch([10.0, 20.0]), record_undo=True)
    ctx_nowrap.append(_batch([30.0]), record_undo=False)
    ctx_nowrap.rollback(2)
    assert ctx_nowrap.logical_len == 2 and ctx_nowrap.stored == 2
    knw, _, _ = ctx_nowrap.ordered_kv(0)
    np.testing.assert_array_equal(np.asarray(knw)[0, 0, :, 0], [10.0, 20.0])


# ---------------------------------------------------------------------------
# P1-8: Native Executor can_run / last_short_detail / settle Mutex Serialization
# ---------------------------------------------------------------------------


def test_p1_8_native_executor_can_run_mutex_and_value_return_contract():
    """Verify executor.h / executor.mm / module.mm guard can_run, last_short_detail,
    relax_input, and settle mutations under mutex_ with value return (zero shared-string race)."""
    root = Path(__file__).resolve().parents[1]
    hdr = (root / "native" / "engine" / "executor.h").read_text()
    src = (root / "native" / "engine" / "executor.mm").read_text()
    mod = (root / "native" / "bindings" / "module.mm").read_text()

    # Header contracts: mutable mutex_, value-returning locked last_short_detail, can_run_locked helper.
    assert "mutable std::mutex mutex_;" in hdr
    assert "std::string last_short_detail() const" in hdr
    assert "const std::string& last_short_detail()" not in hdr
    assert "can_run_locked(" in hdr
    assert "count_refusal_locked(" in hdr

    # Implementation contracts: public can_run locks mutex_ and delegates to can_run_locked;
    # bind_run calls can_run_locked; relax_input locks mutex_.
    assert "std::string Engine::can_run(" in src
    assert "return can_run_locked(program, inputs, settle_inputs, drain, holders, grow);" in src
    assert "can_run_locked(program, inputs, true, !options.skip_drain && !early, !early, &grow_)" in src
    assert "void Engine::count_refusal(const std::string& reason) {\n  std::lock_guard lock(mutex_);" in src
    assert "bool Engine::relax_input(Program& program, int index) {\n  std::lock_guard lock(mutex_);" in src

    # Bindings release GIL before acquiring engine mutex_ (no GIL <-> mutex_ inversion).
    assert 'def("last_short_detail"' in mod
    idx_lsd = mod.index('def("last_short_detail"')
    assert "gil_scoped_release" in mod[idx_lsd : idx_lsd + 160]


# ---------------------------------------------------------------------------
# P1-9: AdaptiveTreeBudget Sunk Draft Cost & W=1 Drafter Bypass
# ---------------------------------------------------------------------------


def test_p1_9_w1_bypasses_draft_lattice_and_post_draft_budget_includes_sunk_cost(monkeypatch):
    """1) DFlash2Bridge.step skips draft_lattice completely on remaining==1 and stall cooldown;
    2) AdaptiveTreeBudget.choose_width(..., draft_already_ran=True) includes sunk draft_cost_ms for W=1."""
    # Part A: AdaptiveTreeBudget sunk draft cost pricing
    budget = AdaptiveTreeBudget(max_width=16, nax=True)
    c1_pre = budget.round_cost_ms(1, 2_048, draft_already_ran=False)
    c1_post = budget.round_cost_ms(1, 2_048, draft_already_ran=True)
    assert c1_post == pytest.approx(c1_pre + budget.draft_cost_ms)
    # W >= 2 already includes draft_cost_ms in both modes.
    assert budget.round_cost_ms(2, 2_048, draft_already_ran=True) == pytest.approx(
        budget.round_cost_ms(2, 2_048, draft_already_ran=False)
    )

    # Moderate 2-node tree (p=0.25 -> E[tokens]=1.25 at W=2):
    # Pre-draft W=1 (1.0/20.26=0.0494) > W=2 (1.25/29.12=0.0429),
    # Post-draft W=1 (1.0/25.76=0.0388) < W=2 (1.25/29.12=0.0429) -> picks W=2 when draft already ran!
    mod_tree = DraftTree(
        tokens=np.array([0, 1], dtype=np.int32),
        parents=np.array([-1, 0], dtype=np.int32),
        depths=np.array([0, 1], dtype=np.int32),
        ancestor_masks=np.array([1, 3], dtype=np.uint32),
        children_of=[[1], []],
        node_cal_prob=np.array([1.0, 0.25], dtype=np.float32),
        node_is_copy=np.array([False, False], dtype=bool),
    )
    assert AdaptiveTreeBudget(max_width=16, nax=True).choose_width(
        mod_tree, context_len=2_048, draft_already_ran=False
    ) == 1
    assert AdaptiveTreeBudget(max_width=16, nax=True).choose_width(
        mod_tree, context_len=2_048, draft_already_ran=True
    ) == 2

    # Very weak tree (p=0.02) STILL chooses W=1 post-draft and activates stall cooldown!
    weak_tree = DraftTree(
        tokens=np.array([0, 1], dtype=np.int32),
        parents=np.array([-1, 0], dtype=np.int32),
        depths=np.array([0, 1], dtype=np.int32),
        ancestor_masks=np.array([1, 3], dtype=np.uint32),
        children_of=[[1], []],
        node_cal_prob=np.array([1.0, 0.02], dtype=np.float32),
        node_is_copy=np.array([False, False], dtype=bool),
    )
    b_weak = AdaptiveTreeBudget(max_width=16, nax=True)
    assert b_weak.choose_width(weak_tree, context_len=2_048, draft_already_ran=True) == 1
    assert b_weak.is_in_cooldown() is True

    # Part B: DFlash2Bridge.step bypasses drafter.draft_lattice on remaining==1 and stall cooldown!
    cfg = _make_synthetic_dflash2_config(hidden=64, vocab=32, block_size=6, selector_rank=32, selector_top_k=6)
    weights = _make_synthetic_dflash2_weights(cfg, seed=909)
    drafter = DFlash2Drafter(cfg, weights, quant_bits=8, quant_group_size=64)
    bridge = DFlash2Bridge(drafter, max_tree_width=8, max_children=3, nax=True)
    ctx = bridge.make_context()

    rng = np.random.default_rng(910)
    embed_table = mx.array(rng.normal(0.0, 0.2, size=(cfg.vocab_size, cfg.hidden_size)), dtype=mx.float32)
    unembed = mx.array(rng.normal(0.0, 0.2, size=(cfg.vocab_size, cfg.hidden_size)), dtype=mx.float32)
    bridge.observe_committed(
        [mx.array(rng.normal(0.0, 0.2, size=(1, 4, cfg.hidden_size)), dtype=mx.float32) for _ in range(4)],
        ctx,
    )

    draft_calls = {"n": 0}
    orig_draft_lattice = drafter.draft_lattice

    def _spy_draft_lattice(*args, **kwargs):
        draft_calls["n"] += 1
        return orig_draft_lattice(*args, **kwargs)

    monkeypatch.setattr(drafter, "draft_lattice", _spy_draft_lattice)

    seen_widths: list[int] = []

    def _mock_target_verify(tree: DraftTree):
        seen_widths.append(tree.width)
        logits = np.full((tree.width, cfg.vocab_size), -5.0, dtype=np.float32)
        logits[:, 7] = 5.0
        taps = [mx.zeros((1, tree.width, cfg.hidden_size), dtype=mx.float32) for _ in range(4)]
        return mx.array(logits), taps, lambda _path: None

    # 1. remaining == 1 -> MUST bypass draft_lattice completely!
    out_last = bridge.step(
        target_verify_fn=_mock_target_verify,
        embed_fn=lambda ids: embed_table[ids],
        target_unembed=unembed,
        anchor_id=3,
        ctx=ctx,
        context_len=4,
        temperature=0.0,
        remaining=1,
        use_metal=False,
    )
    assert draft_calls["n"] == 0, "remaining==1 MUST NOT run drafter.draft_lattice!"
    assert out_last.tree_width == 1 and out_last.proposed_nodes == 0
    assert out_last.emitted_tokens == [7]
    assert seen_widths[-1] == 1
    assert ctx.logical_len == 5

    # 2. Stall cooldown without copy_ids -> MUST bypass draft_lattice and decrement cooldown!
    bridge.budget._stall_cooldown = 2
    assert bridge.budget.is_in_cooldown() is True
    for expected_left in (1, 0):
        out_cd = bridge.step(
            target_verify_fn=_mock_target_verify,
            embed_fn=lambda ids: embed_table[ids],
            target_unembed=unembed,
            anchor_id=7,
            ctx=ctx,
            context_len=5,
            temperature=0.0,
            remaining=10,
            use_metal=False,
        )
        assert draft_calls["n"] == 0, "Stall cooldown round MUST bypass drafter.draft_lattice!"
        assert out_cd.tree_width == 1 and out_cd.emitted_tokens == [7]
        assert bridge.budget._stall_cooldown == expected_left

    # 3. Once cooldown expires, drafting resumes cleanly!
    out_after = bridge.step(
        target_verify_fn=_mock_target_verify,
        embed_fn=lambda ids: embed_table[ids],
        target_unembed=unembed,
        anchor_id=7,
        ctx=ctx,
        context_len=7,
        temperature=0.0,
        remaining=10,
        use_metal=False,
    )
    assert draft_calls["n"] == 1
    assert out_after.emitted_tokens[0] == 7

    # 4. Stall cooldown WITH copy_ids does NOT skip (allows copy rescue)!
    bridge.budget._stall_cooldown = 2
    out_copy = bridge.step(
        target_verify_fn=_mock_target_verify,
        embed_fn=lambda ids: embed_table[ids],
        target_unembed=unembed,
        anchor_id=7,
        ctx=ctx,
        context_len=8,
        temperature=0.0,
        copy_ids=[7, 7, 7],
        remaining=10,
        use_metal=False,
    )
    assert draft_calls["n"] == 2
    assert out_copy.tree_width >= 2
