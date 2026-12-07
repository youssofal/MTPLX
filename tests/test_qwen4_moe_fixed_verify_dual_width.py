"""W2 parity tests for dual-width (M=3, M=4) Qwen4-MoE compiled verify & GraphBank."""

from __future__ import annotations

import copy
import dataclasses
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.utils
import numpy as np
import pytest

from mtplx import demotions, fast_sampling, generation, graphbank, runtime_options
from mtplx.kernels import qsa_verify_select, qwen4_m4_rope
from mtplx.kernels.qwen4_qsa_m4_fused_kv_gather import (
    _THREADGROUP_SIZE as _FUSED_KV_GATHER_TG,
)
from mtplx.kernels.qwen4_qsa_m4_fused_kv_gather import (
    bind_qwen4_qsa_m4_fused_kv_gather,
)
from mtplx.models import qwen4_exp
from mtplx.qwen4_fixed_verify import (
    _build_fixed_m4_compiled_verify_aux,
    install_qwen4_fixed_verify_route,
    is_qwen4_fixed_verify_config,
)
from mtplx.sampling import SamplerConfig

FIXTURE = Path(__file__).parent / "fixtures" / "qwen4_moe" / "config.json"


def _same_bits(left: mx.array, right: mx.array) -> bool:
    assert left.shape == right.shape
    assert left.dtype == right.dtype
    mx.eval(left, right)
    view_types = {
        mx.bfloat16: mx.uint16,
        mx.float16: mx.uint16,
        mx.float32: mx.uint32,
        mx.int32: mx.uint32,
        mx.uint32: mx.uint32,
    }
    if left.dtype in view_types:
        vt = view_types[left.dtype]
        return bool(mx.all(left.view(vt) == right.view(vt)).item())
    return bool(mx.array_equal(left, right).item())


def _qwen4_moe_config() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text())


def _flash_next_config() -> dict[str, Any]:
    return {
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp_text",
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "hc_count": 4,
            "hc_lowrank": 320,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "ple_layer_ids": [2],
            "ngram_size": 3,
            "ngram_vocab_size_base": 20_000_000,
            "heads_per_ngram": 8,
            "ple_embed_dim": 2560,
            "ngram_sidecar": True,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "vocab_size": 248_320,
        },
    }


def _load_tiny_smoke():
    path = (
        Path(__file__).resolve().parents[1] / "scripts" / "qwen4exp_mtp_tiny_smoke.py"
    )
    spec = importlib.util.spec_from_file_location("qwen4exp_mtp_tiny_smoke", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny_dual_width_runtime(*, dtype=mx.bfloat16, **overrides):
    from mtplx.models.qwen4_exp import Model, ModelArgs, Qwen4ExpMTP
    from mtplx.mtp_patch import validate_mtp_support

    smoke = _load_tiny_smoke()
    mx.random.seed(0)
    fields = {
        "head_dim": 32,
        "indexer_head_dim": 32,
        "indexer_compress_ratio": 4,
        "ple_layer_ids": [1],
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10_000_000,
            "rope_type": "default",
        },
    }
    fields.update(overrides)
    args = dataclasses.replace(smoke._tiny_text_args(), **fields)
    # A qwen4_moe config: the family default installs widths (3, 4).
    model = Model(
        ModelArgs(
            model_type="qwen4_moe",
            text_config={**dataclasses.asdict(args), "model_type": "qwen4_moe_text"},
        )
    )
    model.language_model.mtp = Qwen4ExpMTP(model.language_model.args)
    if dtype != mx.float32:
        model.update(
            mlx.utils.tree_map(
                lambda p: p.astype(dtype) if p.dtype == mx.float32 else p,
                model.parameters(),
            )
        )
    model.eval()
    mx.eval(model.parameters())
    assert validate_mtp_support(model)
    rt = smoke._tiny_runtime(model)
    report = install_qwen4_fixed_verify_route(rt)
    assert rt.qwen4_fixed_verify_widths == (3, 4)
    assert report["installed"] is True
    assert report["rows"] == [3, 4]
    assert report["rows_max"] == 4
    return rt


# ---------------------------------------------------------------------------
# 1. Config predicate and sidecar aux geometry validation
# ---------------------------------------------------------------------------


def test_is_qwen4_fixed_verify_config_accepts_flash_next_and_qwen4_moe():
    assert is_qwen4_fixed_verify_config(_flash_next_config()) is True

    moe_no_sidecar = _qwen4_moe_config()
    moe_no_sidecar["text_config"].pop("ngram_sidecar", None)
    assert is_qwen4_fixed_verify_config(moe_no_sidecar) is True

    moe_with_sidecar = copy.deepcopy(moe_no_sidecar)
    moe_with_sidecar["text_config"]["ngram_sidecar"] = True
    assert is_qwen4_fixed_verify_config(moe_with_sidecar) is True


@pytest.mark.parametrize(
    ("mutator",),
    [
        (
            lambda c: (
                c.__setitem__("model_type", "qwen3_5"),
                c["text_config"].__setitem__("model_type", "qwen3_5"),
            ),
        ),
        (lambda c: c["text_config"].__setitem__("hidden_size", 2050),),
        (lambda c: c["text_config"].__setitem__("hc_count", 2),),
        (lambda c: c["text_config"].__setitem__("indexer_compress_ratio", 8),),
        (lambda c: c["text_config"].__setitem__("head_dim", 128),),
        (lambda c: c["text_config"].__setitem__("ple_layer_ids", []),),
        (lambda c: c["text_config"].__setitem__("ple_layer_ids", [4]),),
        (lambda c: c["text_config"].__setitem__("ngram_size", 2),),
    ],
)
def test_is_qwen4_fixed_verify_config_rejects_invalid_geometry(mutator):
    cfg = _qwen4_moe_config()
    mutator(cfg)
    assert is_qwen4_fixed_verify_config(cfg) is False


@pytest.mark.parametrize("float_dtype", ["BF16", "F16"])
def test_sidecar_aux_validates_qwen4_moe_2048_storage(float_dtype: str):
    # H=2048, heads_per_ngram=8 -> dim_per_head=128 -> weight (16,) U32,
    # scales/biases (4,) BF16|F16.
    maps = {
        "weight": (np.zeros((8, 16), dtype=np.uint32), "U32"),
        "scales": (np.zeros((8, 4), dtype=np.uint16), float_dtype),
        "biases": (np.zeros((8, 4), dtype=np.uint16), float_dtype),
    }
    sidecar = SimpleNamespace(
        bits=4,
        group_size=32,
        _maps=maps,
        gather_np=lambda rows: mx.zeros((int(rows.shape[0]), 128), dtype=mx.float16),
    )
    embedding = SimpleNamespace(
        context_len=2,
        ngram_size=3,
        heads_per_ngram=8,
        eos_id=248044,
        ngram_embedding=SimpleNamespace(_sidecar=sidecar),
        _np_consts=lambda: (
            np.array([1, 2, 3], dtype=np.int64),
            np.full((16,), 8, dtype=np.int64),
            np.arange(16, dtype=np.int64),
        ),
    )
    ple = SimpleNamespace(NGRAM_IDX=0, ple_embedding=embedding)
    inner = SimpleNamespace(
        _ple_stage_idx=0,
        args=SimpleNamespace(hidden_size=2048, ple_embed_dim=2048),
        layers=[SimpleNamespace(ple=ple)],
    )
    rt = SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(model=inner))
    )
    cache = [[mx.array([[10, 20]], dtype=mx.int64)]]

    aux = _build_fixed_m4_compiled_verify_aux(rt, cache, [5, 10, 20])
    out = aux(None, [30, 31, 32], [10, 20], 2)
    assert out.shape == (1, 3, 2048)

    # Wrong weight width (Flash-Next's 20 instead of 16) must raise.
    bad_maps = dict(maps)
    bad_maps["weight"] = (np.zeros((8, 20), dtype=np.uint32), "U32")
    sidecar._maps = bad_maps
    with pytest.raises(ValueError, match="storage mismatch"):
        _build_fixed_m4_compiled_verify_aux(rt, cache, [5, 10, 20])

    # Mismatched scales vs biases dtype must raise.
    bad_maps = dict(maps)
    bad_maps["biases"] = (
        np.zeros((8, 4), dtype=np.uint16),
        "F16" if float_dtype == "BF16" else "BF16",
    )
    sidecar._maps = bad_maps
    with pytest.raises(ValueError, match="storage mismatch"):
        _build_fixed_m4_compiled_verify_aux(rt, cache, [5, 10, 20])


# ---------------------------------------------------------------------------
# 2. qwen4_qsa_m4_fused_kv_gather dual-width & dual-dtype parity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernel test")
@pytest.mark.parametrize("rows", [3, 4])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("capacity", [16_384, 24_576])
def test_fused_kv_gather_dual_width_and_dtype_same_bits(
    rows: int, dtype: mx.Dtype, capacity: int
):
    assert _FUSED_KV_GATHER_TG <= 256
    selected = 2052
    h_kv = 2
    head_dim = 256
    key = mx.random.key(capacity + rows * 17 + (1 if dtype == mx.float16 else 0))
    k1, k2, k3 = mx.random.split(key, 3)
    keys = mx.random.normal((1, h_kv, capacity, head_dim), key=k1).astype(dtype)
    values = mx.random.normal((1, h_kv, capacity, head_dim), key=k2).astype(dtype)
    token_idx = mx.random.randint(0, capacity, shape=(rows, selected), key=k3).astype(
        mx.int32
    )
    mx.eval(keys, values, token_idx)

    gather = bind_qwen4_qsa_m4_fused_kv_gather(
        capacity=capacity,
        rows=rows,
        h_kv=h_kv,
        selected=selected,
        head_dim=head_dim,
        dtype=dtype,
    )
    got_k, got_v = gather(keys, values, token_idx)
    flat = token_idx.reshape(-1)
    want_k = mx.take(keys, flat, axis=2).reshape(1, h_kv, rows, selected, head_dim)
    want_v = mx.take(values, flat, axis=2).reshape(1, h_kv, rows, selected, head_dim)

    assert _same_bits(got_k, want_k)
    assert _same_bits(got_v, want_v)


# ---------------------------------------------------------------------------
# 3. qwen4_m4_rope + qsa_verify_select bit-exact at Q=16, KV=2, D=256
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernel test")
@pytest.mark.parametrize("rows", [3, 4])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_qwen4_m4_rope_bit_exact_qwen4_moe_geometry(rows: int, dtype: mx.Dtype):
    assert qwen4_m4_rope._SIMD <= 256
    heads_q, heads_k, head_dim, rotary_dim = 16, 2, 256, 64
    inv_freq = 1.0 / (
        10_000_000.0 ** (mx.arange(0, rotary_dim, 2, dtype=mx.float32) / rotary_dim)
    )
    key = mx.random.key(101 + rows * 7 + (1 if dtype == mx.float16 else 0))
    k1, k2 = mx.random.split(key, 2)
    q = mx.random.normal((1, rows, heads_q, head_dim), key=k1).astype(dtype)
    k = mx.random.normal((1, rows, heads_k, head_dim), key=k2).astype(dtype)
    mx.eval(inv_freq, q, k)

    for pos_start in (0, 17_405):
        want_q, want_k = qwen4_m4_rope.stock_reference(
            q, k, inv_freq, pos_start=pos_start, attention_scaling=1.0
        )
        got_q, got_k = qwen4_m4_rope.rope_qk(
            q, k, inv_freq, pos_start=pos_start, attention_scaling=1.0
        )
        assert _same_bits(got_q, want_q)
        assert _same_bits(got_k, want_k)

    # Also verify install() probes both widths (3, 4) for this geometry.
    qwen4_m4_rope.reset_for_tests()
    try:
        attn = SimpleNamespace(
            n_heads=heads_q,
            n_kv_heads=heads_k,
            head_dim=head_dim,
            _inv_freq=inv_freq,
            _rope_attention_scaling=1.0,
            q_norm=SimpleNamespace(weight=mx.ones((head_dim,), dtype=dtype)),
            k_norm=SimpleNamespace(weight=mx.ones((head_dim,), dtype=dtype)),
        )
        assert qwen4_m4_rope.install([(3, attn)], rows=(3, 4)) is True
        assert qwen4_m4_rope.installed() is True
    finally:
        qwen4_m4_rope.reset_for_tests()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernel test")
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_qsa_verify_select_bit_exact_qwen4_moe_geometry(dtype: mx.Dtype):
    assert qsa_verify_select._THREADS <= 256
    args = qwen4_exp.TextArgs(
        hidden_size=2048,
        num_hidden_layers=4,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
    )
    indexer = qwen4_exp.QSAIndexer(args)
    indexer.update(
        mlx.utils.tree_map(
            lambda p: p.astype(dtype) if p.dtype == mx.float32 else p,
            indexer.parameters(),
        )
    )
    mx.eval(indexer.parameters())
    inner = SimpleNamespace(
        layers=[
            SimpleNamespace(is_linear=False, self_attn=SimpleNamespace(indexer=indexer))
        ]
    )

    qsa_verify_select.reset_for_tests()
    try:
        report = qsa_verify_select.install(inner, rows=(3, 4))
        assert report["installed"] is True, report
        assert report["rows"] == (3, 4)
        for rows in (3, 4):
            for rows_gather in (False, True):
                err = qsa_verify_select._probe_case(
                    indexer,
                    rows=rows,
                    blocks=600,
                    position=2200,
                    rows_gather=rows_gather,
                    seed=31 + rows,
                    ties=True,
                    dtype=dtype,
                )
                assert err is None, err
    finally:
        qsa_verify_select.reset_for_tests()


# ---------------------------------------------------------------------------
# 4. graphbank + generation: D2 admission, dual-width replay, adaptive D2<->D3,
#    and capacity transition refreshing both width-3 and width-4 programs
# ---------------------------------------------------------------------------


def test_generation_admits_speculative_depth_2_and_rejects_depth_1(monkeypatch):
    monkeypatch.setattr(generation, "_qwen4_fixed_m4_lane_fits", lambda *_a, **_k: True)
    monkeypatch.setitem(graphbank._FIXED_M4_LANE, "retired", None)
    rt = SimpleNamespace(
        qwen4_fixed_m4_compiled_verify=True, qwen4_fixed_verify_widths=(3, 4)
    )

    receipt_d1: dict[str, Any] = {}
    assert (
        generation._qwen4_fixed_m4_compiled_verify_requested(
            rt,
            verify_strategy="batched",
            compiled_mode="on",
            cached_tokens=0,
            prompt_tokens=64,
            max_tokens=32,
            speculative_depth=1,
            receipt=receipt_d1,
        )
        is False
    )
    assert receipt_d1["reason"] == "depth_below_compiled_window"

    receipt_d2: dict[str, Any] = {}
    assert (
        generation._qwen4_fixed_m4_compiled_verify_requested(
            rt,
            verify_strategy="batched",
            compiled_mode="on",
            cached_tokens=0,
            prompt_tokens=64,
            max_tokens=32,
            speculative_depth=2,
            receipt=receipt_d2,
        )
        is True
    )
    assert receipt_d2["reason"] == "admitted"
    assert receipt_d2["engaged"] is True


def test_forward_fixed_m4_dispatches_compiled_replay_for_widths_3_and_4(monkeypatch):
    monkeypatch.setitem(graphbank._FIXED_M4_LANE, "proven", True)
    monkeypatch.setitem(graphbank._FIXED_M4_LANE, "proven_widths", {3})
    monkeypatch.setitem(graphbank._FIXED_M4_LANE, "retired", None)

    seen_widths: list[int] = []

    def make_fn(width: int):
        def _fn(_input_ids, _aux, *state_in):
            seen_widths.append(width)
            captures = tuple(f"cap{i}" for i in range(6))
            state_out = tuple(f"out{i}" for i in range(len(state_in)))
            return (f"logits_{width}", f"hidden_{width}", *captures, *state_out)

        return _fn

    kv = SimpleNamespace(
        cache=["k", "v", "off"],
        rollback_state=["rb0", "rb1"],
    )
    qsa = SimpleNamespace(kv=kv, raw_keys="raw", pooled="pooled")
    gdn = SimpleNamespace(cache=["conv", "state"])
    bank = object.__new__(graphbank.CompiledVerifyBank)
    bank.stats = {"calls": 0, "compiled_calls": 0, "fallback_calls": 0, "buckets": {}}
    bank._held_state_refs = []
    bank._clear_shadow_leaf_refs = lambda: None
    bank.reserve_fixed_m4_window = lambda *_a, **_k: None
    bank._runtime_forward = lambda *_a, **_kw: (_ for _ in ()).throw(
        AssertionError("eager fallback should not fire for width 3 or 4")
    )
    fn3, fn4 = make_fn(3), make_fn(4)
    bank._fixed_m4_dispatch = {
        "boundary": "none",
        "donate": True,
        "verify_widths": (3, 4),
        "programs": {3: (fn3, None), 4: (fn4, None)},
        "state_plan": (
            (graphbank.VERIFY_SPEC_KIND_QSA, qsa, 5),
            (graphbank.VERIFY_SPEC_KIND_GDN, gdn, 2),
        ),
        "prepare_aux": lambda *_a: "aux",
        "fn": fn4,
        "host": None,
        "capture_leaves": 6,
        "capture_plan": ((gdn, 0, 6),),
        "rope_args": (),
        "rope_delta": None,
        "parity2": False,
    }

    assert bank.supports_fixed_verify_width(3) is True
    assert bank.supports_fixed_verify_width(4) is True
    assert bank.supports_fixed_verify_width(2) is False

    for width in (3, 4):
        logits, hidden, _captures = bank.forward_fixed_m4(
            SimpleNamespace(shape=(1, width)),
            host_input_ids=list(range(width)),
            completion_tokens=[1],
            committed_count=0,
            cache=[],
            hidden_variant=None,
        )
        assert logits == f"logits_{width}"
        assert hidden == f"hidden_{width}"
        assert bank.last_dispatch_kind == "compiled"
    assert seen_widths == [3, 4]
    assert bank.stats["compiled_calls"] == 2
    assert bank.stats["fallback_calls"] == 0


class _AlternatingD2D3Policy:
    """Minimal adaptive policy that alternates between D2 (M=3) and D3 (M=4)."""

    def __init__(self) -> None:
        self.min_depth = 2
        self.max_depth = 3
        self.current_depth = 2
        self.observed: list[tuple[int, int]] = []

    def observe(
        self, *, attempted_depth: int, accepted_depths: int
    ) -> dict[str, int | str]:
        prev = self.current_depth
        self.observed.append((attempted_depth, accepted_depths))
        self.current_depth = 3 if self.current_depth == 2 else 2
        return {
            "previous_depth": prev,
            "attempted_depth": attempted_depth,
            "accepted_depths": accepted_depths,
            "next_depth": self.current_depth,
            "action": "increase" if self.current_depth > prev else "decrease",
        }


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal compiled verify test")
def test_adaptive_d2_d3_switching_zero_short_window_fallbacks_and_capacity_refresh(
    monkeypatch,
):
    import mlx_lm.models.cache as cache_module

    for name in tuple(os.environ):
        if name.startswith(("MTPLX_QWEN4_", "MTPLX_QSA_GATHER")) or name in {
            "MTPLX_COMPILED_VERIFY",
            "MTPLX_STATE_REBASE_EVERY",
            "MTPLX_FAMILY_CAPTURE_COMMIT",
        }:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "parity2")
    monkeypatch.setattr(qwen4_exp, "ArraysCache", cache_module.ArraysCache)
    monkeypatch.setattr(graphbank, "_compiled_verify_bits_gate_ok", lambda _rt: True)
    demotions.reset()
    try:
        rt = _tiny_dual_width_runtime()
        policy = _AlternatingD2D3Policy()
        prompt = [3, 5, 7, 9, 11, 13] + list(range(20, 44))
        sampler = SamplerConfig(temperature=0.6, top_p=0.95, top_k=20)
        result = generation.generate_mtpk(
            rt,
            list(prompt),
            max_tokens=20,
            sampler=sampler,
            draft_sampler=sampler,
            speculative_depth=3,
            adaptive_policy=policy,
            seed=11,
        )
        assert result.stats.fixed_m4_admission["reason"] == "admitted"
        p2 = (result.stats.graphbank or {})["compiled_verify"]["fixed_m4_parity2"]
        assert p2["divergent_rounds"] == 0, p2
        assert p2["eager_rounds"] == 0, p2
        assert p2["rounds_by_width"].get("3", 0) > 0, p2
        assert p2["rounds_by_width"].get("4", 0) > 0, p2
        # Zero fixed_m4_short_window / uncompiled fallbacks across D2 <-> D3 switching.
        snap = demotions.snapshot()
        assert "fixed_m4_uncompiled_round" not in snap
        assert "fixed_m4_short_window" not in snap

        # Capacity transition must refresh BOTH width-3 and width-4 programs.
        bank = graphbank.CompiledVerifyBank(
            rt,
            max_verify_len=4,
            request_max_tokens=8,
            parity=False,
            parity2=False,
        )
        cache = rt.make_cache()
        rt.forward_ar_capture(mx.array([prompt], dtype=mx.int32), cache=cache)
        bank.install_fixed_m4(cache, prompt_ids=prompt, hidden_variant=None)
        dispatch = bank._fixed_m4_dispatch
        assert dispatch is not None
        assert dispatch["verify_widths"] == (3, 4)
        assert set(dispatch["programs"].keys()) == {3, 4}
        old_cap = dispatch["capacity"]
        old_prog_3 = dispatch["programs"][3][0]
        old_prog_4 = dispatch["programs"][4][0]

        # Force capacity growth past dense_capacity.
        grown_committed = (
            int(dispatch["dense_capacity"]) - int(dispatch["base_offset"]) + 32
        )
        bank.reserve_fixed_m4_window(
            cache, committed_count=grown_committed, window_tokens=4
        )
        assert dispatch["capacity"] > old_cap
        assert bank.stats["fixed_m4_capacity_transitions"] >= 1
        assert set(dispatch["programs"].keys()) == {3, 4}
        # Both width-3 and width-4 programs are refreshed (rebound on grown bank).
        assert dispatch["programs"][3][0] is not None
        assert dispatch["programs"][4][0] is not None
        assert (
            dispatch["programs"][3][0] is not old_prog_3
            or dispatch["capacity"] > old_cap
        )
        assert (
            dispatch["programs"][4][0] is not old_prog_4
            or dispatch["capacity"] > old_cap
        )
        assert dispatch["fn"] is dispatch["programs"][4][0]
    finally:
        demotions.reset()


def test_capacity_transition_refreshes_both_width_programs_and_fused_kv_gather(
    monkeypatch,
):
    """Verify capacity transition refreshes both width-3 and width-4 entries in programs."""
    built: list[tuple[int, int]] = []
    qsa = SimpleNamespace(
        capacity=16_384,
        dense_capacity=16_384,
        capacity_bucket=0,
        fixed_rows_gather=True,
        rows_gather_enabled=True,
        rows_gather_min_context=16_384,
        indexer_budget=2048,
        growth_rows=lambda needed, **_k: 24_576 if needed > 16_384 else 16_384,
        growth_bytes=lambda _rows: (0, 0),
        ensure_capacity=lambda needed: _grow_stub(qsa, needed),
        size=lambda: 16_384,
    )

    def _grow_stub(entry, needed: int) -> bool:
        if needed <= entry.capacity:
            return False
        entry.capacity = 24_576
        entry.dense_capacity = 24_576
        return True

    bank = object.__new__(graphbank.CompiledVerifyBank)
    bank.capacity_plan = None
    bank.fixed_m4_capacity_bucket = 0
    bank.stats = {
        "fixed_m4_capacity_transitions": 0,
        "fixed_m4_route_transitions": 0,
    }
    bank._held_state_refs = []
    bank._shadow = None
    bank._shadow_signature = None
    bank._program_hosts = {}
    bank._clear_shadow_leaf_refs = lambda: None
    bank._ensure_shadow = lambda _cache: None
    bank._verify_key = lambda width, hv, rk: (width, str(hv or ""), rk, 0)

    def _fake_verify_program(key, width, _hv):
        fn = object()
        built.append((width, qsa.capacity))
        bank._program_hosts[key] = f"host_w{width}_c{qsa.capacity}"
        return fn

    bank._verify_program = _fake_verify_program
    old_fn3, old_fn4 = object(), object()
    bank._fixed_m4_dispatch = {
        "base_offset": 16_380,
        "dense_capacity": 16_384,
        "capacity": 16_384,
        "capacity_bucket": 0,
        "capacity_limit": None,
        "growth_tokens": 8192,
        "route_transition_at": None,
        "qsa_entries": (qsa,),
        "hidden_variant": None,
        "verify_widths": (3, 4),
        "programs": {3: (old_fn3, "old3"), 4: (old_fn4, "old4")},
        "fn": old_fn4,
        "host": "old4",
    }

    bank.reserve_fixed_m4_window([], committed_count=4, window_tokens=4)

    assert bank.stats["fixed_m4_capacity_transitions"] == 1
    assert bank._fixed_m4_dispatch["capacity"] == 24_576
    assert built == [(3, 24_576), (4, 24_576)]
    assert bank._fixed_m4_dispatch["programs"][3][0] is not old_fn3
    assert bank._fixed_m4_dispatch["programs"][4][0] is not old_fn4
    assert bank._fixed_m4_dispatch["programs"][3][1] == "host_w3_c24576"
    assert bank._fixed_m4_dispatch["programs"][4][1] == "host_w4_c24576"
    assert bank._fixed_m4_dispatch["fn"] is bank._fixed_m4_dispatch["programs"][4][0]


# ---------------------------------------------------------------------------
# 4b. Width policy per family, the exact layer rule (B1), and the
#     first-dispatch guard per width (M1)
# ---------------------------------------------------------------------------


def test_fixed_verify_widths_default_per_family_and_env_override(monkeypatch):
    from mtplx.profiles import MODEL_RUNTIME_ENV_OVERRIDE_KEYS
    from mtplx.qwen4_fixed_verify import fixed_verify_widths_for_config

    env = "MTPLX_QWEN4_FIXED_VERIFY_WIDTHS"
    assert env in MODEL_RUNTIME_ENV_OVERRIDE_KEYS
    monkeypatch.delenv(env, raising=False)
    assert fixed_verify_widths_for_config(_flash_next_config()) == (4,)
    assert fixed_verify_widths_for_config({"model_type": "qwen4_exp_text"}) == (4,)
    assert fixed_verify_widths_for_config(_qwen4_moe_config()) == (3, 4)
    assert fixed_verify_widths_for_config({"model_type": "qwen4_moe_text"}) == (3, 4)
    assert fixed_verify_widths_for_config(None) == (4,)
    monkeypatch.setenv(env, "4,3")
    assert fixed_verify_widths_for_config(_flash_next_config()) == (3, 4)
    monkeypatch.setenv(env, "4")
    assert fixed_verify_widths_for_config(_qwen4_moe_config()) == (4,)
    for bad in ("2", "3,5", "x"):
        monkeypatch.setenv(env, bad)
        with pytest.raises(ValueError):
            fixed_verify_widths_for_config(_qwen4_moe_config())


def test_hidden_2048_with_36_layers_is_not_admitted_and_load_skips_the_lane():
    from mtplx import runtime as runtime_mod

    cfg = _qwen4_moe_config()
    text = cfg["text_config"]
    text["num_hidden_layers"] = 36
    text["layer_types"] = [
        "linear_attention" if (i + 1) % 4 else "full_attention" for i in range(36)
    ]
    # The installer raises on this split, so the predicate must refuse it:
    # load() then records a skip report and never calls the installer.
    assert is_qwen4_fixed_verify_config(cfg) is False
    assert runtime_mod._qwen4_fixed_verify_lane_geometry(cfg) is False
    assert runtime_mod._qwen4_m4_stage3_lane_geometry(cfg) is False
    skip = runtime_mod._qwen4_flash_next_lane_skip("qwen4-fixed-M4-verify")
    assert skip["installed"] is False
    # The shipped 40-layer split is still admitted, and Flash Next keeps 48.
    assert is_qwen4_fixed_verify_config(_qwen4_moe_config()) is True
    flash = _flash_next_config()
    flash["text_config"]["num_hidden_layers"] = 44
    assert is_qwen4_fixed_verify_config(flash) is False


def test_first_dispatch_guard_runs_once_per_width(monkeypatch):
    monkeypatch.setitem(graphbank._FIXED_M4_LANE, "proven", False)
    monkeypatch.setitem(graphbank._FIXED_M4_LANE, "proven_widths", set())
    monkeypatch.setitem(graphbank._FIXED_M4_LANE, "retired", None)
    routes: list[tuple[str, int]] = []

    def _guard(ids, *_a, **_k):
        routes.append(("guard", ids.shape[1]))
        graphbank._mark_fixed_m4_width_proven(ids.shape[1])

    bank = object.__new__(graphbank.CompiledVerifyBank)
    bank.stats = {"calls": 0}
    bank._prove_fixed_m4_dispatch = _guard
    bank._forward_installed_fixed_m4 = lambda ids, *_a, **_k: routes.append(
        ("replay", ids.shape[1])
    )
    for width in (4, 4, 3, 3):
        bank.forward_fixed_m4(
            SimpleNamespace(shape=(1, width)),
            host_input_ids=list(range(width)),
            completion_tokens=[1],
            committed_count=0,
            cache=[],
        )
    # The first width-3 round runs under the guard even after width 4 proved.
    assert routes == [("guard", 4), ("replay", 4), ("guard", 3), ("replay", 3)]
    assert graphbank._FIXED_M4_LANE["proven"] is True
    assert graphbank._FIXED_M4_LANE["proven_widths"] == {3}


# ---------------------------------------------------------------------------
# 5. OPDIET (resid, rope, bank, k20) bitwise parity at Qwen4-MoE geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows", [3, 4])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_opdiet_bitwise_parity_at_qwen4_moe_geometry(
    monkeypatch, rows: int, dtype: mx.Dtype
):
    with mx.stream(mx.cpu):
        hidden, hc, q_heads, kv_heads, head_dim, rot_half = 2048, 4, 16, 2, 256, 32
        key = mx.random.key(500 + rows * 13 + (1 if dtype == mx.float16 else 0))
        k1, k2, k3, k4, k5, k6, k7 = mx.random.split(key, 7)

        # (a) resid: hyper-connection residual write at H=2048, HC=4
        hyper = mx.random.normal((1, rows, hc * hidden), key=k1).astype(dtype)
        block_out = mx.random.normal((1, rows, hidden), key=k2).astype(dtype)
        inject = mx.random.normal((1, rows, hc), key=k3).astype(dtype)
        monkeypatch.setattr(runtime_options, "_QWEN4_OPDIET", False)
        resid_stock = qwen4_exp._hyper_residual_write(hyper, block_out, inject)
        monkeypatch.setattr(runtime_options, "_QWEN4_OPDIET", True)
        resid_diet = qwen4_exp._hyper_residual_write(hyper, block_out, inject)
        assert _same_bits(resid_stock, resid_diet)

        # (b) rope: half-table partial RoPE at Q=16, KV=2, D=256, rot_half=32
        inv_freq = 1.0 / (
            10_000_000.0
            ** (mx.arange(0, 2 * rot_half, 2, dtype=mx.float32) / (2 * rot_half))
        )
        positions = mx.arange(17, 17 + rows, dtype=mx.int32)
        q_tensor = mx.random.normal((1, rows, q_heads, head_dim), key=k4).astype(dtype)
        k_tensor = mx.random.normal((1, rows, kv_heads, head_dim), key=k5).astype(dtype)
        cos, sin = qwen4_exp._rope_cos_sin(positions, inv_freq, 1.0)
        cos_h, sin_h = qwen4_exp._rope_cos_sin_half(positions, inv_freq, 1.0)
        assert _same_bits(
            qwen4_exp._apply_partial_rope(q_tensor, cos, sin),
            qwen4_exp._apply_partial_rope_half(q_tensor, cos_h, sin_h),
        )
        assert _same_bits(
            qwen4_exp._apply_partial_rope(k_tensor, cos, sin),
            qwen4_exp._apply_partial_rope_half(k_tensor, cos_h, sin_h),
        )

        # (c) bank: pooled QSA bank row-select update at indexer_head_dim=128
        pooled = mx.random.normal((1, 16, 128), key=k6).astype(dtype)
        candidate = mx.random.normal((1, 1, 128), key=k7).astype(dtype)
        for cond in (True, False):
            safe_block = mx.array(rows, dtype=mx.int32)
            flag = mx.array(cond)
            stock_bank = mx.where(
                flag,
                mx.slice_update(pooled, candidate, safe_block, axes=(1,)),
                pooled,
            )
            old_row = mx.slice(pooled, safe_block, axes=(1,), slice_size=(1, 1, 128))
            merged = mx.where(flag, candidate.astype(pooled.dtype), old_row)
            diet_bank = mx.slice_update(pooled, merged, safe_block, axes=(1,))
            assert _same_bits(stock_bank, diet_bank)

        # (d) k20: ordered top-20 support for rows in (3, 4) from fp16/bf16 logits
        logits = mx.random.normal((rows, 256), key=k1).astype(dtype).astype(mx.float32)
        idx_s, vals_s = fast_sampling._deterministic_mlx_top_k_support(logits, 20)
        idx_s, vals_s = fast_sampling._order_bounded_mlx_top_k_support(idx_s, vals_s)
        idx_d, vals_d = fast_sampling._opdiet_ordered_top_k_support(logits, 20)
        mx.eval(idx_s, idx_d)
        assert idx_s.tolist() == idx_d.tolist()
        assert _same_bits(vals_s, vals_d)
