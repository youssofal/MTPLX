"""Pure-CPU regression tests for V3 engine fixes (state_shared, Inkling DFlash2 pcts, Qwen3.8-27B S-Mode M=4).

Strictly CPU-only: pins ``mx.set_default_device(mx.cpu)`` in an autouse fixture so
zero Metal/GPU kernels run.
"""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mtplx.backends import family_settings as fs
from mtplx.block_draft.depth import (
    AcceptanceEmaWidthSelector,
    ENV_ADAPTIVE_WIDTH,
    ENV_DEPTH_CANDIDATES,
    ENV_DRAFT_WIDTH,
)
from mtplx.block_draft import serve_loop as serve_loop_mod
from mtplx.block_draft.model import BlockProposal
from mtplx.block_draft.serve_loop import (
    BlockDraftTargetAdapter,
    VerifyStepResult,
    _clear_shadow_refs,
    _get_or_build_deferred_zero_captures,
    generate_block_draft,
)
from mtplx.engine.contracts import ComputeMode
from mtplx.generation import GenerationStats, SamplerConfig
from mtplx.models.inkling.dflash2.fast_verify import FastTreeVerifier
from mtplx.models.inkling.dflash2.model import DFlash2Drafter
from mtplx.models.inkling.generation import _dflash2_stage_metrics_from_delta
from mtplx.server import openai as openai_mod
from mtplx.session_bank import SessionBank


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    assert mx.default_device() == mx.cpu
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _load_native_engine_holders():
    """Return ``_engine.holders`` (pure C++ refcount reader, zero Metal/GPU calls) if built."""
    import importlib.util
    import sys

    from mtplx.engine import runtime as engine_runtime

    existing = sys.modules.get("mtplx._engine")
    if existing is not None and callable(getattr(existing, "holders", None)):
        return existing.holders
    for path in engine_runtime._candidate_paths():
        if not path.is_file():
            continue
        try:
            spec = importlib.util.spec_from_file_location("mtplx._engine", path)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if callable(getattr(mod, "holders", None)):
                sys.modules["mtplx._engine"] = mod
                return mod.holders
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# 1. P0 - Eliminate block_draft_verify_state_shared eager fallbacks
# ---------------------------------------------------------------------------


def test_deferred_zero_captures_never_cached_or_shared(monkeypatch: pytest.MonkeyPatch) -> None:
    from mtplx.kernels import gdn_deferred_verify

    warm_calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        gdn_deferred_verify,
        "warm_tables",
        lambda dtypes, cuts, gates: warm_calls.append((dtypes, cuts, gates)),
    )
    monkeypatch.setattr(gdn_deferred_verify, "serving_threads", lambda: None)

    rt = SimpleNamespace()
    fake_gdn = SimpleNamespace(
        conv1d=SimpleNamespace(weight=mx.zeros((4, 3, 1), dtype=mx.float32)),
        num_v_heads=2,
        num_k_heads=2,
        head_k_dim=128,
        head_v_dim=128,
        output_gate_type="sigmoid",
    )
    specs = [(0, fake_gdn)]

    c4_a = _get_or_build_deferred_zero_captures(rt, specs, prev_max=4)
    c4_b = _get_or_build_deferred_zero_captures(rt, specs, prev_max=4)
    c8_a = _get_or_build_deferred_zero_captures(rt, specs, prev_max=8)

    # Tables warmed exactly once; zero mx.arrays cached on runtime.
    assert len(warm_calls) == 1
    for attr_val in vars(rt).values():
        assert not isinstance(attr_val, mx.array)
        if isinstance(attr_val, dict):
            assert not any(isinstance(v, mx.array) for v in attr_val.values())

    # Every call returns fresh distinct buffers (never aliasing previous calls).
    for a, b in zip(c4_a[0], c4_b[0]):
        assert a is not b
    assert tuple(c4_a[0][0].shape)[1] == 4
    assert tuple(c8_a[0][0].shape)[1] == 8

    holders_fn = _load_native_engine_holders()
    assert callable(holders_fn), "expected built native _engine.holders for refcount verification"
    for arr in c4_b[0]:
        data_use, is_donatable, _py_rc = holders_fn(arr)
        assert data_use == 1
        assert is_donatable is True


def test_deferred_ple_zeros_and_flush_produce_private_donatable_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mtplx.kernels import gdn_deferred_verify

    monkeypatch.setattr(gdn_deferred_verify, "warm_tables", lambda *a, **k: None)
    monkeypatch.setattr(gdn_deferred_verify, "serving_threads", lambda: None)

    adapter = object.__new__(BlockDraftTargetAdapter)
    adapter.rt = SimpleNamespace()
    adapter.block_size = 8
    adapter._deferred_gdn_enabled = True
    adapter._deferred_gdn_specs = []
    adapter._deferred_zero_captures = []
    adapter._deferred_prev_captures = []
    adapter._deferred_ple_enabled = True
    adapter._deferred_ple_specs = [(0, 4, 2, 6, mx.float32)]
    adapter._deferred_ple_zero_captures = []
    adapter._deferred_ple_zero_captures_by_width = {}
    adapter._deferred_ple_prev_captures = []
    adapter._deferred_pending_keep = 0
    adapter._deferred_prev_width = 0
    adapter._verify_layout_trusted = True
    adapter._verify_layout_gen = 0
    adapter._round_layout_trusted = True
    adapter._round_layout_gen = 0

    z4_a = adapter._deferred_ple_zeros_for_width(4)
    z4_b = adapter._deferred_ple_zeros_for_width(4)
    assert adapter._deferred_ple_zero_captures_by_width == {}
    assert z4_a[0][0] is not z4_b[0][0]
    assert z4_a[0][1] is not z4_b[0][1]

    # Simulate pending deferred PLE capture of width=8, keep=3 across a width switch flush.
    conv_buf = mx.arange(1 * 4 * 6, dtype=mx.float32).reshape(1, 4, 6)
    ng_buf = mx.arange(1 * 2, dtype=mx.int64).reshape(1, 2)
    cap_conv = mx.arange(100, 100 + 8 * 6, dtype=mx.float32).reshape(1, 8, 6)
    cap_ng = mx.arange(200, 208, dtype=mx.int64).reshape(1, 8)
    mx.eval(conv_buf, ng_buf, cap_conv, cap_ng)

    entry = SimpleNamespace(
        cache=[None, None, conv_buf, ng_buf],
        _mtplx_verify_rows=("stale",),
        _mtplx_verify_ple=("stale",),
    )
    adapter.cache = [entry]
    adapter._deferred_pending_keep = 3
    adapter._deferred_prev_width = 8
    adapter._deferred_ple_prev_captures = [(cap_conv, cap_ng)]

    adapter.flush_deferred_gdn()

    assert adapter._deferred_pending_keep == 0
    assert adapter._deferred_prev_width == 0
    assert adapter._deferred_prev_captures == []
    assert adapter._deferred_ple_prev_captures == []
    assert tuple(entry.cache[2].shape) == (1, 4, 6)
    assert tuple(entry.cache[3].shape) == (1, 2)
    # Tail of conv_buf (last 1 row) + first 3 rows of cap_conv.
    np.testing.assert_allclose(
        np.asarray(entry.cache[2][0, 1:, :]),
        np.asarray(cap_conv[0, :3, :]),
    )
    np.testing.assert_array_equal(
        np.asarray(entry.cache[3][0, :]),
        np.asarray(cap_ng[0, 1:3]),
    )

    # Committed PLE leaves must be private donatable buffers (not shared slice views).
    del cap_conv, cap_ng, conv_buf, ng_buf
    holders_fn = _load_native_engine_holders()
    assert callable(holders_fn)
    for leaf in (entry.cache[2], entry.cache[3]):
        data_use, is_donatable, _py_rc = holders_fn(leaf)
        assert data_use == 1
        assert is_donatable is True

    # _clear_shadow_refs must also clear _mtplx_verify_rows and _mtplx_verify_ple.
    shadow_entry = SimpleNamespace(
        cache=[mx.zeros((1,)), mx.zeros((1,))],
        _mtplx_verify_rows=("x",),
        _mtplx_verify_ple=("y",),
    )
    _clear_shadow_refs([shadow_entry], [(0, "rec", 2)])
    assert shadow_entry.cache == [None, None]
    assert shadow_entry._mtplx_verify_rows is None
    assert shadow_entry._mtplx_verify_ple is None


def test_session_bank_put_materializes_recurrent_snapshot_keeping_live_donatable() -> None:
    """SessionBank.put must eval cloned recurrent leaves so live GDN buffers stay donatable."""

    class _FakeRecurrentCache:
        def __init__(self, a: mx.array, b: mx.array) -> None:
            self.state = [a, b]

    live_conv = mx.arange(16, dtype=mx.float32).reshape(1, 4, 4)
    live_gdn = mx.arange(16, dtype=mx.float32).reshape(1, 2, 2, 4)
    mx.eval(live_conv, live_gdn)

    cache = [_FakeRecurrentCache(live_conv, live_gdn)]
    logits = mx.zeros((1, 1, 8), dtype=mx.float32)
    mx.eval(logits)

    bank = SessionBank(max_entries=4, max_bytes=16 * 1024 * 1024)
    fake_rt = SimpleNamespace(model_path="/cpu-test-model", mtp_enabled=True)
    rec = bank.put(
        runtime=fake_rt,
        session_id="sess-cpu-1",
        token_ids=[1, 2, 3, 4],
        cache=cache,
        logits=logits,
        hidden=None,
        keep_live_ref=False,
    )
    assert rec is not None

    holders_fn = _load_native_engine_holders()
    assert callable(holders_fn)
    # Drop our extra local bindings so only `cache[0].state` holds live leaves.
    del live_conv, live_gdn
    for leaf in cache[0].state:
        data_use, is_donatable, _py_rc = holders_fn(leaf)
        assert data_use == 1, f"live GDN buffer shared: data_use={data_use}"
        assert is_donatable is True, f"live GDN buffer pinned non-donatable"


# ---------------------------------------------------------------------------
# 2. P1 - Inkling 2 Mini DFlash2 native stage percentages
# ---------------------------------------------------------------------------


def test_inkling_dflash2_stage_metrics_and_openai_receipt_wiring() -> None:
    # Case A: mirrors live M5 Max Inkling DFlash2 run (434 native drafts, 424+1=425 native verifies / 435).
    draft_before = {
        "native_rounds": 10,
        "mlx_rounds": 2,
        "eager_rounds": 0,
        "decline_counts": {"dflash2_draft_recording": 1, "dflash2_draft_verifying": 1},
    }
    draft_after = {
        "native_rounds": 444,
        "mlx_rounds": 2,
        "eager_rounds": 0,
        "last_route": "draft_native_b8",
        "last_decline": None,
        "decline_counts": {"dflash2_draft_recording": 1, "dflash2_draft_verifying": 1},
    }
    verify_before = {
        "native_rounds": 50,
        "w1_native_rounds": 0,
        "mlx_replay_rounds": 0,
        "fast_rounds": 0,
        "reference_rounds": 0,
        "decline_counts": {},
    }
    verify_after = {
        "native_rounds": 474,
        "w1_native_rounds": 1,
        "mlx_replay_rounds": 10,
        "fast_rounds": 0,
        "reference_rounds": 0,
        "last_route": "fast_native_w8",
        "last_decline": None,
        "decline_counts": {
            "dflash2_verify_recording": 5,
            "dflash2_verify_verifying": 5,
        },
    }

    stage_kwargs, dr_delta, fv_delta = _dflash2_stage_metrics_from_delta(
        draft_before,
        draft_after,
        verify_before,
        verify_after,
        fallback_rounds=435,
    )
    assert stage_kwargs["draft_native_rounds"] == 434
    assert stage_kwargs["draft_total_rounds"] == 434
    assert stage_kwargs["draft_native_pct"] == pytest.approx(100.0)
    assert stage_kwargs["verify_native_rounds"] == 425
    assert stage_kwargs["verify_total_rounds"] == 435
    assert stage_kwargs["verify_native_pct"] == pytest.approx(round(100.0 * 425 / 435, 4))
    assert stage_kwargs["native_round_pct"] == pytest.approx(round(100.0 * 425 / 435, 4))
    assert stage_kwargs["total_rounds"] == 435
    assert stage_kwargs["native_rounds"] == 425
    assert stage_kwargs["decline_counters"] == {
        "dflash2_verify_recording": 5,
        "dflash2_verify_verifying": 5,
    }
    assert dr_delta["native_rounds"] == 434
    assert fv_delta["w1_native_rounds"] == 1

    stats_dict = GenerationStats(
        mode="mtp",
        generated_tokens=1024,
        elapsed_s=5.0,
        tok_s=204.8,
        verify_calls=435,
        inkling_target_draw="dflash2_tree_verify",
        inkling_draft_sampling={
            "drafter": "dflash2",
            "tree_widths": {8: 400, 4: 34, 1: 1},
            "draft_replay": dr_delta,
            "fast_verify_request": fv_delta,
        },
        **stage_kwargs,
    ).to_dict()

    inkling_state = SimpleNamespace(
        compute_mode=ComputeMode.LOSSLESS,
        execution_profile_digest="a" * 64,
        args=SimpleNamespace(model="inkling", generation_mode="mtp", load_mtp=True, speculation="auto"),
        runtime=SimpleNamespace(
            model_path="inkling",
            backend_id="inkling2_loop",
            mtp_enabled=True,
            dflash2=object(),
            dflash2_status={"enabled": True, "requested": True, "selected_drafter": "dflash2"},
        ),
        v3_scheduler=None,
    )
    rec = openai_mod._request_runtime_receipt_fields(
        stats=stats_dict,
        prompt_tokens=128,
        cached_tokens=0,
        new_prefill_tokens=128,
        state=inkling_state,
    )
    assert rec["draft_native_rounds"] == 434
    assert rec["draft_total_rounds"] == 434
    assert rec["draft_native_pct"] == pytest.approx(100.0)
    assert rec["verify_native_rounds"] == 425
    assert rec["verify_total_rounds"] == 435
    assert rec["verify_native_pct"] == pytest.approx(round(100.0 * 425 / 435, 4))
    assert rec["native_round_pct"] == pytest.approx(round(100.0 * 425 / 435, 4))
    assert rec["decline_counters"] == {
        "dflash2_verify_recording": 5,
        "dflash2_verify_verifying": 5,
    }
    assert rec["smode_runtime"]["speculation_active"] == "block-drafter"

    nr = openai_mod._native_rounds(stats_dict)
    assert nr is not None
    assert nr["rounds"] == 435
    assert nr["native"] == 425
    assert nr["mlx"] == 10
    assert nr["engine"] == "on"
    assert "not_offered" not in nr["mlx_reasons"]
    assert nr["mlx_reasons"] == {
        "dflash2_verify_recording": 5,
        "dflash2_verify_verifying": 5,
    }

    # Width counts helper reads Inkling DFlash2 tree_widths cleanly.
    wc, dom = openai_mod._extract_block_draft_width_info(stats_dict)
    assert wc == {"8": 400, "4": 34, "1": 1}
    assert dom == 8

    # Case B: draft_pct < verify_pct -> native_round_pct = min(draft, verify) = draft_pct.
    sk_b, _, _ = _dflash2_stage_metrics_from_delta(
        {},
        {"native_rounds": 9, "mlx_rounds": 1, "eager_rounds": 0, "decline_counts": {"dflash2_draft_warming": 1}},
        {},
        {"native_rounds": 10, "w1_native_rounds": 0, "mlx_replay_rounds": 0, "fast_rounds": 0, "reference_rounds": 0, "decline_counts": {}},
    )
    assert sk_b["draft_native_pct"] == pytest.approx(90.0)
    assert sk_b["verify_native_pct"] == pytest.approx(100.0)
    assert sk_b["native_round_pct"] == pytest.approx(90.0)

    # Case C: total_rounds == 0 -> all stage pcts MUST be None (never 100.0).
    sk_zero, _, _ = _dflash2_stage_metrics_from_delta(
        draft_after, draft_after, verify_after, verify_after, fallback_rounds=0
    )
    assert sk_zero["total_rounds"] == 0
    assert sk_zero["draft_native_pct"] is None
    assert sk_zero["verify_native_pct"] is None
    assert sk_zero["native_round_pct"] is None

    zero_stats = GenerationStats(
        mode="mtp",
        generated_tokens=1,
        elapsed_s=0.1,
        tok_s=10.0,
        verify_calls=0,
        inkling_draft_sampling={"drafter": "dflash2"},
        **sk_zero,
    ).to_dict()
    rec_zero = openai_mod._request_runtime_receipt_fields(
        stats=zero_stats,
        prompt_tokens=16,
        cached_tokens=0,
        new_prefill_tokens=16,
        state=inkling_state,
    )
    assert rec_zero["draft_native_pct"] is None
    assert rec_zero["verify_native_pct"] is None
    assert rec_zero["native_round_pct"] is None


def test_inkling_dflash2_decline_counter_helpers_pure_cpu() -> None:
    drafter = DFlash2Drafter.__new__(DFlash2Drafter)
    object.__setattr__(drafter, "_draft_replay_native_rounds", 3)
    object.__setattr__(drafter, "_draft_replay_mlx_rounds", 1)
    object.__setattr__(drafter, "_draft_replay_eager_rounds", 1)
    object.__setattr__(drafter, "_draft_replay_last_route", "draft_eager")
    object.__setattr__(drafter, "_draft_replay_last_decline", "cpu_or_metal_off")
    object.__setattr__(drafter, "_draft_replay_declines", {})
    drafter._record_draft_decline("warming")
    drafter._record_draft_decline("cpu_or_metal_off")
    dstats = drafter.draft_replay_stats()
    assert dstats["decline_counts"] == {
        "dflash2_draft_warming": 1,
        "dflash2_draft_cpu_or_metal_off": 1,
    }

    fv = FastTreeVerifier(SimpleNamespace(visit_order=()))
    fv._record_decline("recording")
    fv._record_decline("dflash2_verify_recording")
    assert fv.stats()["decline_counts"] == {"dflash2_verify_recording": 2}


# ---------------------------------------------------------------------------
# 3. P1 - Qwen 3.8 27B S-Mode decode regression (avoid fixed M=8 @ 90 ms/rd)
# ---------------------------------------------------------------------------


def test_qwen3_8_smode_env_stamp_pins_depth_candidates_to_m4() -> None:
    # Lossless stays strictly empty.
    assert (
        fs.smode_env_stamp(
            "qwen3_8",
            compute_mode="lossless",
            capabilities=(fs.TENSOR_UNIT_GPU,),
            env={},
        )
        == {}
    )

    # S-Mode Standard stamps MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES="4" on qwen3_8.
    st = fs.smode_env_stamp(
        "qwen3_8",
        compute_mode="smode_std",
        capabilities=(fs.TENSOR_UNIT_GPU,),
        env={},
    )
    assert st["MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES"] == "4"

    # Explicit operator override is preserved (never clobbered).
    st_ov = fs.smode_env_stamp(
        "qwen3_8",
        compute_mode="smode_std",
        capabilities=(fs.TENSOR_UNIT_GPU,),
        env={"MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES": "4,8"},
    )
    assert "MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES" not in st_ov


def test_acceptance_ema_selector_honors_single_width_depth_candidates_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ENV_DRAFT_WIDTH, raising=False)
    monkeypatch.delenv(ENV_ADAPTIVE_WIDTH, raising=False)
    monkeypatch.setenv(ENV_DEPTH_CANDIDATES, "4")

    sel = AcceptanceEmaWidthSelector(block_size=8)
    assert sel.candidates == (4,)
    assert sel._candidate_source == "depth_candidates_env"
    assert sel.choose_width(remaining_tokens=200) == 4

    # MTPLX_BLOCK_DRAFT_ADAPTIVE_WIDTH=1 still expands single-width pin to full sweep.
    monkeypatch.setenv(ENV_ADAPTIVE_WIDTH, "1")
    sel_adapt = AcceptanceEmaWidthSelector(block_size=8)
    assert sel_adapt.candidates == (4, 6, 8)

    # Explicit MTPLX_BLOCK_DRAFT_WIDTH retains highest precedence.
    monkeypatch.setenv(ENV_DRAFT_WIDTH, "8")
    sel_exp = AcceptanceEmaWidthSelector(block_size=8)
    assert sel_exp.candidates == (8,)
    assert sel_exp.choose_width(remaining_tokens=200) == 8


def test_dense_non_causal_smode_generate_block_draft_runs_m4_not_m8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dense non-widened non-causal drafter (Qwen3.8-27B DFlash2) in S-Mode uses M=4, never fixed M=8."""
    monkeypatch.delenv(ENV_DRAFT_WIDTH, raising=False)
    monkeypatch.delenv(ENV_ADAPTIVE_WIDTH, raising=False)
    monkeypatch.delenv(ENV_DEPTH_CANDIDATES, raising=False)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_DYNAMIC_WIDTH", raising=False)

    vocab = 32
    block_size = 8

    class _FakeDenseAdapter:
        is_nemochonk = False

        is_widened = False
        _can_compile_verify = False
        _deferred_gdn_enabled = False
        _has_ssd_ple = False
        _qsa_kv_int8_active = False
        _verify_site = None
        _pending_verify_finalize = None
        native_verify_rounds = 0
        compiled_verify_rounds = 0
        eager_verify_rounds = 0
        deferred_gdn_rounds = 0
        verify_decline_reasons: dict[str, int] = {}
        verify_site_lifecycle: dict[str, int] = {}
        propose_site_lifecycle: dict[str, int] = {}

        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.length = 0
            self.cache = [SimpleNamespace(offset=0)]
            self.text_model = SimpleNamespace()
            self.verified_widths: list[int] = []
            self.taps_dim = 8
            self.prefill_chunks = 1
            self.prefill_chunks_total = 1
            self.prefill_chunks_tap_skipped = 0
            self.prefill_chunks_logits_dropped = 0
            self.prefill_tap_rows_captured = 4
            self.prefill_tap_rows_skipped = 0
            self.prefill_tokens_completed = 4
            self.vision_active = False
            self.rope_delta = None
            self.qsa_kv_int8_layers = 0
            self.fused_round_rounds = 0
            self.fused_round_native_rounds = 0
            self.fused_round_compiled_rounds = 0
            self.commit_s = 0.0

        def prefill(self, prompt_ids: list[int], **_kw: Any) -> tuple[mx.array, mx.array]:
            self.length = len(prompt_ids)
            logits = mx.zeros((vocab,), dtype=mx.float32)
            logits = logits.at[5].add(10.0)
            taps = mx.zeros((len(prompt_ids), self.taps_dim), dtype=mx.float32)
            mx.eval(logits, taps)
            return logits, taps

        def verify(self, block_tokens: list[int], **_kw: Any) -> VerifyStepResult:
            w = len(block_tokens)
            self.verified_widths.append(w)
            logits = mx.zeros((w, vocab), dtype=mx.float32)
            # Match token 5 on positions 0..w-1 so decode advances cleanly.
            logits = logits.at[:, 5].add(10.0)
            taps = mx.zeros((w, self.taps_dim), dtype=mx.float32)
            mx.eval(logits, taps)
            return VerifyStepResult(logits=logits, taps=taps, route="eager")

        def commit(self, keep: int, *, committed_tokens: int) -> None:
            self.length += int(keep)

        def finalize_pending_verify(self) -> None:
            pass

        def flush_deferred_gdn(self) -> None:
            pass

    class _FakeNonCausalDrafterRt:
        _compiled_enabled = False
        _native_enabled = False
        _fused_kernels_enabled = False
        propose_native = 0
        propose_compiled = 0
        propose_eager = 0
        propose_decline_reasons: dict[str, int] = {}

        def __init__(self) -> None:
            self.spec = SimpleNamespace(
                block_size=block_size,
                drafts_per_block=block_size - 1,
                vocab_size=vocab,
                context_window=None,
                layers=[SimpleNamespace(causal=False, window=None)],
                tap_layers=(1,),
                target_layer_ids=(1,),
                hidden_size=8,
                head=SimpleNamespace(value="dense"),
                quant_bits=None,
                draft_group_size=None,
                draft_hadamard_h32=False,
            )
            self.quantization_info = None
            self.head = SimpleNamespace(kind="dense")
            self.proposed_widths: list[int] = []

        def new_ring(self, *, initial_capacity: int | None = None, **_kw: Any) -> SimpleNamespace:
            return SimpleNamespace(
                start=0,
                end=0,
                bounded=False,
                window=None,
                capacity=int(initial_capacity or 64),
                dtype=mx.float32,
                num_layers=1,
                keys=[],
                values=[],
            )

        def observe(self, ring: Any, taps: mx.array, *, position: int, sync: bool = False) -> None:
            ring.end = int(position) + int(taps.shape[0])

        def propose(self, ring: Any, anchor: int, *, block_size_override: int | None = None, **_kw: Any) -> BlockProposal:
            pw = int(block_size_override or block_size)
            self.proposed_widths.append(pw)
            rows = pw - 1
            cands = np.full((rows, 1), 5, dtype=np.int32)
            trans = np.zeros((rows, 1, 1), dtype=np.float32)
            return BlockProposal(
                candidates=cands,
                transitions=trans,
                nucleus=False,
                vocab_size=vocab,
            )

        def propose_site_lifecycle(self) -> dict[str, Any]:
            return {}

        def _resolve_width(self, candidates: Any) -> int | None:
            return None

    fake_smode = SimpleNamespace(
        receipt=lambda: {"compute_mode": "smode_std", "active": True},
        small_batch_dense_verify_scope=lambda: None,
    )
    fake_rt = SimpleNamespace(
        tokenizer=SimpleNamespace(
            eos_token_ids=set(),
            eos_token_id=None,
            decode=lambda ids: " ".join(str(x) for x in ids),
        ),
        model=SimpleNamespace(args=SimpleNamespace(model_type="qwen3_5")),
    )

    def _run_case() -> tuple[Any, _FakeDenseAdapter, _FakeNonCausalDrafterRt]:
        ad = _FakeDenseAdapter()
        dr = _FakeNonCausalDrafterRt()
        monkeypatch.setattr(serve_loop_mod, "BlockDraftTargetAdapter", lambda *_a, **_k: ad)
        res = generate_block_draft(
            fake_rt,
            [1, 2, 3, 4],
            max_tokens=16,
            drafter_rt=dr,
            sampler=SamplerConfig(temperature=0.0),
            smode_session=fake_smode,
            seed=42,
        )
        return res, ad, dr

    # 1. With smode_env_stamp's MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES="4":
    monkeypatch.setenv(ENV_DEPTH_CANDIDATES, "4")
    res_env, ad_env, dr_env = _run_case()
    assert ad_env.verified_widths and all(w == 4 for w in ad_env.verified_widths)
    assert all(pw == 8 for pw in dr_env.proposed_widths)
    assert res_env.extra["depth_candidates"] == [4]
    assert set(res_env.extra["verify_width_counts"].keys()) == {4}

    # 2. With env completely UNSET (bare CLI / direct call parity):
    monkeypatch.delenv(ENV_DEPTH_CANDIDATES, raising=False)
    res_def, ad_def, dr_def = _run_case()
    assert ad_def.verified_widths and all(w == 4 for w in ad_def.verified_widths)
    assert all(pw == 8 for pw in dr_def.proposed_widths)
    assert res_def.extra["depth_candidates"] == [4]
    assert set(res_def.extra["verify_width_counts"].keys()) == {4}

    # 3. With explicit MTPLX_BLOCK_DRAFT_WIDTH="8": honors explicit operator override!
    monkeypatch.setenv(ENV_DRAFT_WIDTH, "8")
    res_ov, ad_ov, _ = _run_case()
    assert ad_ov.verified_widths and all(w == 8 for w in ad_ov.verified_widths)
    assert res_ov.extra["depth_candidates"] == [8]

    # 4. With explicit MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES="4,8": dense priors start on M=4!
    monkeypatch.delenv(ENV_DRAFT_WIDTH, raising=False)
    monkeypatch.setenv(ENV_DEPTH_CANDIDATES, "4,8")
    res_adapt, ad_adapt, _ = _run_case()
    assert ad_adapt.verified_widths[0] == 4
    assert res_adapt.extra["depth_candidates"] == [4, 8]
    ema_sum = res_adapt.extra["ema_width_selector"]
    assert ema_sum is not None
    assert ema_sum["cost_ema_ms"]["4"] == pytest.approx(56.0, abs=1.0)
    assert ema_sum["cost_ema_ms"]["8"] == pytest.approx(90.0, abs=1.0)
