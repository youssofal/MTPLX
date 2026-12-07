"""Pure-CPU unit tests for Opt-Quality 8-bit moe_draft_row validation, EV priors, and 3-surface parity."""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx import launch_lane as ll
from mtplx import qwen4_m4_stage3 as stage3
from mtplx.backends import descriptors
from mtplx.backends import family_settings as fs
from mtplx.commands import public

ROOT = Path(__file__).resolve().parents[1]
SWIFT_CMD_BUILDER = (
    ROOT
    / "apps"
    / "MTPLXApp"
    / "Sources"
    / "MTPLXAppCore"
    / "Services"
    / "MTPLXCommandBuilder.swift"
)
PROFILES_PATH = ROOT / "mtplx" / "profiles.py"


@pytest.fixture(autouse=True)
def _force_cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(previous)


def _spec(shape: tuple[int, ...], dtype) -> SimpleNamespace:
    return SimpleNamespace(shape=shape, dtype=dtype)


def _proj(
    bits: int,
    group_size: int,
    weight_shape: tuple[int, ...],
    groups_shape: tuple[int, ...],
    *,
    dtype=mx.bfloat16,
    mode: str = "affine",
) -> SimpleNamespace:
    return SimpleNamespace(
        bits=bits,
        group_size=group_size,
        mode=mode,
        weight=_spec(weight_shape, mx.uint32),
        scales=_spec(groups_shape, dtype),
        biases=_spec(groups_shape, dtype),
    )


def _init_stub(cls, **attrs):
    inst = cls.__new__(cls)
    for k, v in attrs.items():
        object.__setattr__(inst, k, v)
    return inst


def _make_stub_moe_block(
    *,
    hidden: int = 2048,
    num_experts: int = 256,
    top_k: int = 8,
    inter: int = 512,
    shared_inter: int = 512,
    routed_bits: int = 4,
    routed_down_bits: int | None = None,
    routed_group: int = 64,
    shared_bits: int = 8,
    shared_group: int = 64,
    dtype=mx.bfloat16,
):
    down_bits = routed_bits if routed_down_bits is None else routed_down_bits
    r_gu_cols = hidden * routed_bits // 32 if routed_bits in (2, 4, 8) else hidden // 4
    r_dn_cols = inter * down_bits // 32 if down_bits in (2, 4, 8) else inter // 4

    routed = _init_stub(
        stage3._FusedGateUpSwitchGLU,
        bits=routed_bits,
        group_size=routed_group,
        mode="affine",
        gu_weight=_spec((num_experts, 2 * inter, r_gu_cols), mx.uint32),
        gu_scales=_spec((num_experts, 2 * inter, hidden // routed_group), dtype),
        gu_biases=_spec((num_experts, 2 * inter, hidden // routed_group), dtype),
        down_proj=_proj(
            down_bits,
            routed_group,
            (num_experts, hidden, r_dn_cols),
            (num_experts, hidden, inter // routed_group),
            dtype=dtype,
        ),
    )

    shared = _init_stub(
        stage3._FusedGateUpMLP,
        bits=shared_bits,
        group_size=shared_group,
        mode="affine",
        gu_weight=_spec((2 * shared_inter, hidden * shared_bits // 32), mx.uint32),
        gu_scales=_spec((2 * shared_inter, hidden // shared_group), dtype),
        gu_biases=_spec((2 * shared_inter, hidden // shared_group), dtype),
        down_proj=_proj(
            shared_bits,
            shared_group,
            (hidden, shared_inter * shared_bits // 32),
            (hidden, shared_inter // shared_group),
            dtype=dtype,
        ),
    )

    return _init_stub(
        stage3.SparseMoeBlock,
        num_experts=num_experts,
        top_k=top_k,
        norm_topk_prob=True,
        sharding_group=None,
        gate=_proj(8, 64, (num_experts, hidden * 8 // 32), (num_experts, hidden // 64), dtype=dtype),
        shared_expert_gate=_proj(
            shared_bits,
            shared_group,
            (1, hidden * shared_bits // 32),
            (1, hidden // shared_group),
            dtype=dtype,
        ),
        switch_mlp=routed,
        shared_expert=shared,
    )


# ---------------------------------------------------------------------------
# 1. Opt-Quality 8-bit moe_draft_row / stage3 shape math & clean decline
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bits", "expected"),
    [(2, 16), (4, 8), (8, 4), (0, None), (3, None), (5, None), (6, None), (16, None)],
)
def test_packed_elements_per_word(bits: int, expected: int | None) -> None:
    assert stage3._packed_elements_per_word(bits) == expected


@pytest.mark.parametrize(
    ("bits", "hidden", "num_experts", "top_k", "inter"),
    [
        (4, 2048, 256, 8, 512),
        (8, 2048, 256, 8, 512),
        (8, 2560, 512, 10, 640),
        (2, 2048, 256, 8, 512),
    ],
)
def test_block_geometry_derives_hidden_from_actual_bits(
    bits: int, hidden: int, num_experts: int, top_k: int, inter: int
) -> None:
    block = _make_stub_moe_block(
        hidden=hidden,
        num_experts=num_experts,
        top_k=top_k,
        inter=inter,
        shared_inter=inter,
        routed_bits=bits,
    )
    assert stage3._block_geometry(block) == (hidden, num_experts, top_k, inter)


def test_block_geometry_supports_lut4_and_rejects_unaligned_bits() -> None:
    lut4_block = SimpleNamespace(
        num_experts=256,
        top_k=8,
        switch_mlp=SimpleNamespace(gu_lut4_weight=_spec((256, 1024, 256), mx.uint32)),
    )
    assert stage3._block_geometry(lut4_block) == (2048, 256, 8, 512)

    bad_block = SimpleNamespace(
        num_experts=256,
        top_k=8,
        switch_mlp=SimpleNamespace(bits=6, gu_weight=_spec((256, 1024, 384), mx.uint32)),
    )
    with pytest.raises(ValueError, match="unsupported packed uint32"):
        stage3._block_geometry(bad_block)


def test_validate_block_contract_accepts_4bit_and_declines_8bit_cleanly() -> None:
    q4_block = _make_stub_moe_block(
        hidden=2048, num_experts=256, top_k=8, inter=512, shared_inter=512, routed_bits=4, routed_group=32
    )
    packing = stage3._validate_block_contract(q4_block, index=0)
    assert (packing.routed_group, packing.shared_bits) == (32, 8)

    # 8-bit Opt-Quality block must compute hidden=2048 (not 4096) and report 4-bit-only GLU kernel,
    # never the bogus "router mismatch" error caused by hardcoded `* 8`.
    q8_block = _make_stub_moe_block(
        hidden=2048, num_experts=256, top_k=8, inter=512, shared_inter=512, routed_bits=8, routed_group=64
    )
    with pytest.raises(ValueError) as exc_info:
        stage3._validate_block_contract(q8_block, index=0)
    msg = str(exc_info.value)
    assert "router mismatch" not in msg
    assert "8-bit weights" in msg
    assert "qwen4_m4_routed_glu supports 4-bit only" in msg
    assert "hidden=2048" in msg

    # Asymmetric 4-bit gate+up with 8-bit down_proj must decline with accurate down reason.
    asym_block = _make_stub_moe_block(
        hidden=2048,
        num_experts=256,
        top_k=8,
        inter=512,
        shared_inter=512,
        routed_bits=4,
        routed_down_bits=8,
        routed_group=64,
    )
    with pytest.raises(ValueError) as asym_exc:
        stage3._validate_block_contract(asym_block, index=0)
    asym_msg = str(asym_exc.value)
    assert "router mismatch" not in asym_msg
    assert "routed down uses 8-bit weights" in asym_msg
    assert "qwen4_m4_routed_down supports 4-bit only" in asym_msg

    # Non-power-of-two bit width declines cleanly before shape multiplication.
    q6_block = _make_stub_moe_block(
        hidden=2048, num_experts=256, top_k=8, inter=512, shared_inter=512, routed_bits=6, routed_group=64
    )
    with pytest.raises(ValueError, match="unsupported 6-bit packing"):
        stage3._validate_block_contract(q6_block, index=0)


# ---------------------------------------------------------------------------
# 2. 3-surface adaptive_policy EV priors & base_depth reconciliation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["qwen4_moe", "qwen4_exp"])
def test_depth_policy_priors_returns_qwen4_moe_table(family: str) -> None:
    priors = ll.depth_policy_priors(family)
    assert priors == fs._EV_PRIORS_QWEN4_MOE
    assert priors["accept_priors"] == (0.90, 0.65, 0.38)
    assert priors["baseline_tok_s"] == 120.0
    assert priors["draft_cost_ms"] == 1.1
    assert priors["verify_extra_cost_ms"] == 0.7
    assert priors["margin"] == 0.08
    assert priors["min_extra_accept"] == 0.15
    assert priors["base_depth"] == 3
    # Fixed default draft depth for qwen4_moe remains 2 (server clamps base_depth to max_depth).
    assert descriptors.QWEN4_MOE_DRAFT_SEMANTICS.default == 2


def test_depth_policy_priors_keeps_27b_table_for_qwen38_and_generic() -> None:
    assert ll.depth_policy_priors("qwen3_8") == fs._EV_PRIORS_27B
    assert ll.depth_policy_priors(None) == fs._EV_PRIORS_27B
    assert ll.depth_policy_priors("qwen4") == fs._EV_PRIORS_27B


@pytest.mark.parametrize("client", ["pi", "hermes"])
@pytest.mark.parametrize("family", ["qwen4_moe", "qwen4_exp"])
def test_cli_start_defaults_and_policy_forwarder_use_family_ev_priors(
    client: str, family: str
) -> None:
    table = ll.cli_start_defaults(client, family=family)
    assert table["adaptive_ev_base_depth"] == 3
    assert table["adaptive_ev_accept_priors"] == "0.9,0.65,0.38"
    assert table["adaptive_ev_draft_cost_s"] == 0.0011
    assert table["adaptive_ev_extra_verify_cost_s"] == 0.0007
    assert table["adaptive_ev_baseline_tok_s"] == 120.0
    assert table["adaptive_ev_safety_margin"] == 0.08
    assert table["adaptive_ev_min_extra_accept_probability"] == 0.15

    generic_table = ll.cli_start_defaults(client)
    assert generic_table["adaptive_ev_baseline_tok_s"] == 40.0
    assert generic_table["adaptive_ev_draft_cost_s"] == 0.002

    forwarded = public._with_server_policy_args(
        SimpleNamespace(), SimpleNamespace(), family=family
    )
    expected_base = 2 if family == "qwen4_moe" else 3
    assert forwarded.adaptive_ev_base_depth == expected_base
    assert forwarded.adaptive_ev_accept_priors == "0.9,0.65,0.38"
    assert forwarded.adaptive_ev_draft_cost_s == 0.0011
    assert forwarded.adaptive_ev_extra_verify_cost_s == 0.0007
    assert forwarded.adaptive_ev_baseline_tok_s == 120.0

    forwarded_generic = public._with_server_policy_args(
        SimpleNamespace(), SimpleNamespace()
    )
    assert forwarded_generic.adaptive_ev_base_depth == 2
    assert forwarded_generic.adaptive_ev_baseline_tok_s == 40.0


@pytest.mark.parametrize(
    ("model_ref", "model_type", "backend"),
    [
        ("Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed", "qwen4_moe", "qwen4_exp"),
        ("Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed", "qwen4_exp", "qwen4_exp"),
    ],
)
def test_apply_backend_serve_defaults_upgrades_unpinned_ev_priors_and_respects_cli_flags(
    model_ref: str, model_type: str, backend: str
) -> None:
    inspection = {
        "recommended_backend": backend,
        "model_family": model_type,
        "model_type": model_type,
        "config": {"model_type": model_type},
    }
    generic_ev = ll.adaptive_ev_cli_defaults(None)
    args = argparse.Namespace(
        model=model_ref,
        _cli_flags={"adaptive-ev-baseline-tok-s"},
        adaptive_policy="expected_value",
        chat_template_profile="local_qwen36",
        **{**generic_ev, "adaptive_ev_baseline_tok_s": 88.0},
    )
    public._apply_backend_serve_defaults(args, inspection)

    # Explicit CLI flag wins.
    assert args.adaptive_ev_baseline_tok_s == 88.0
    # Unpinned 27B defaults upgrade to Qwen4 MoE priors; base_depth caps at family default depth
    # (2 on qwen4_moe to match MTPLXCommandBuilder.swift --adaptive-ev-base-depth 2; 3 on qwen4_exp).
    assert args.adaptive_ev_base_depth == (2 if model_type == "qwen4_moe" else 3)
    assert args.adaptive_ev_accept_priors == "0.9,0.65,0.38"
    assert args.adaptive_ev_draft_cost_s == 0.0011
    assert args.adaptive_ev_extra_verify_cost_s == 0.0007
    assert args.adaptive_ev_safety_margin == 0.08
    assert args.adaptive_ev_min_extra_accept_probability == 0.15
    # Chat template profile rewrites to tokenizer when not explicitly pinned.
    assert args.chat_template_profile == "tokenizer"


def test_qwen4_moe_app_start_serve_adaptive_ev_base_depth_parity() -> None:
    """App argv, mtplx start, and bare mtplx serve resolve identical base_depth=2 on qwen4_moe."""

    inspection = {
        "recommended_backend": "qwen4_exp",
        "model_family": "qwen4_moe",
        "model_type": "qwen4_moe",
        "config": {"model_type": "qwen4_moe"},
    }
    model_ref = "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
    generic_ev = ll.adaptive_ev_cli_defaults(None)

    # 1. Exact Mac App preset argv (pins the 4 structural EV flags incl. base_depth=2).
    app_args = argparse.Namespace(
        model=model_ref,
        depth=3,
        _cli_flags={
            "depth",
            "adaptive-policy",
            "adaptive-min-depth",
            "adaptive-ev-base-depth",
            "adaptive-ev-warmup-full-depth-cycles",
            "adaptive-ev-exploration-interval",
        },
        adaptive_policy="expected_value",
        **generic_ev,
    )
    # 2. Bare `mtplx serve --depth 3 --adaptive-policy expected_value`.
    serve_args = argparse.Namespace(
        model=model_ref,
        depth=3,
        _cli_flags={"depth", "adaptive-policy"},
        adaptive_policy="expected_value",
        **generic_ev,
    )
    # 3. `mtplx start pi` seeded from family cli_start_defaults without pinning base_depth.
    start_args = argparse.Namespace(
        model=model_ref,
        depth=3,
        _cli_flags={"depth", "adaptive-policy"},
        adaptive_policy="expected_value",
        **ll.adaptive_ev_cli_defaults("qwen4_moe"),
    )
    for ns in (app_args, serve_args, start_args):
        public._apply_backend_serve_defaults(ns, inspection)

    for key in generic_ev:
        assert getattr(app_args, key) == getattr(serve_args, key) == getattr(start_args, key), key
    assert app_args.adaptive_ev_base_depth == 2

    # Explicit user --adaptive-ev-base-depth 3 is still honored.
    pinned = argparse.Namespace(
        model=model_ref,
        depth=3,
        _cli_flags={"depth", "adaptive-policy", "adaptive-ev-base-depth"},
        adaptive_policy="expected_value",
        **{**generic_ev, "adaptive_ev_base_depth": 3},
    )
    public._apply_backend_serve_defaults(pinned, inspection)
    assert pinned.adaptive_ev_base_depth == 3


def test_qsa_verify_select_infers_and_accepts_pack_dtype() -> None:
    """P1-5: qsa_verify_select infers FP16/BF16 from indexer weights/scales and accepts dtype."""

    import inspect
    from mtplx.kernels import qsa_verify_select as qvs

    assert "dtype" in inspect.signature(qvs.install).parameters
    assert "dtype" in inspect.signature(qvs.extend).parameters
    assert "dtype" in inspect.signature(qvs._probe_case).parameters

    fp16_idx = SimpleNamespace(
        n_heads=2,
        head_dim=32,
        ratio=4,
        block_topk=8,
        q_proj=SimpleNamespace(scales=mx.ones((2, 1), dtype=mx.float16)),
    )
    bf16_idx = SimpleNamespace(
        n_heads=2,
        head_dim=32,
        ratio=4,
        block_topk=8,
        k_norm=SimpleNamespace(weight=mx.ones((32,), dtype=mx.bfloat16)),
    )
    assert qvs._infer_indexer_dtype(fp16_idx) == mx.float16
    assert qvs._infer_indexer_dtype(bf16_idx) == mx.bfloat16
    assert qvs._infer_indexer_dtype(bf16_idx, mx.float16) == mx.float16
    assert qvs._infer_indexer_dtype(SimpleNamespace()) is None

    q, pooled, raw = qvs._probe_inputs(fp16_idx, 4, 8, 1, False, dtype=mx.float16)
    assert (q.dtype, pooled.dtype, raw.dtype) == (mx.float16, mx.float16, mx.float16)


def test_smode_execution_profile_digest_binds_q8_nax_matmul(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-6: S-Mode execution profile digest changes when MTPLX_NAX_Q8_MATMUL=0 on NAX hosts."""

    from mtplx import nax_detect
    from mtplx.engine.contracts import ComputeMode
    from mtplx.kernels import nax_q8_matmul
    from mtplx.server import openai as srv

    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setattr(nax_detect, "gpu_family_fallback_forced", lambda: False)
    monkeypatch.delenv(nax_q8_matmul.ENV_SMODE_ENABLE, raising=False)

    assert srv._q8_nax_smode_identity_active(ComputeMode.SMODE_STANDARD) is True
    assert srv._q8_nax_smode_identity_active(ComputeMode.LOSSLESS) is False

    smode_on = srv._compute_server_profile_digest(
        model_path="/models/qwen4-35b", backend_id="qwen4_exp", compute_mode="smode_std"
    )
    lossless_on = srv._compute_server_profile_digest(
        model_path="/models/qwen4-35b", backend_id="qwen4_exp", compute_mode="lossless"
    )

    state_smode = SimpleNamespace(
        template_hash="tmpl-0",
        compute_mode="smode_std",
        args=SimpleNamespace(
            tool_prompt_mode="hybrid",
            model="Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed",
            preserve_thinking="auto",
        ),
        runtime=SimpleNamespace(model_type="qwen4_moe", raw_config={"model_type": "qwen4_moe"}),
        backend_descriptor=None,
        mtp_batch_lane=None,
    )
    monkeypatch.setattr(srv, "_model_family_for_state", lambda _st: "qwen4_moe")
    fp_on = srv._trunk_kv_policy_fingerprint(state_smode, thinking_enabled=False)

    monkeypatch.setenv(nax_q8_matmul.ENV_SMODE_ENABLE, "0")
    assert srv._q8_nax_smode_identity_active(ComputeMode.SMODE_STANDARD) is False
    smode_off = srv._compute_server_profile_digest(
        model_path="/models/qwen4-35b", backend_id="qwen4_exp", compute_mode="smode_std"
    )
    lossless_off = srv._compute_server_profile_digest(
        model_path="/models/qwen4-35b", backend_id="qwen4_exp", compute_mode="lossless"
    )
    fp_off = srv._trunk_kv_policy_fingerprint(state_smode, thinking_enabled=False)

    assert smode_on != smode_off
    assert lossless_on == lossless_off
    assert "q8_nax_matmul=on" in fp_on
    assert "q8_nax_matmul=on" not in fp_off
    assert fp_on != fp_off
    state_lossless = SimpleNamespace(**{**state_smode.__dict__, "compute_mode": "lossless"})
    fp_lossless_off = srv._trunk_kv_policy_fingerprint(state_lossless, thinking_enabled=False)
    monkeypatch.delenv(nax_q8_matmul.ENV_SMODE_ENABLE, raising=False)
    fp_lossless_on = srv._trunk_kv_policy_fingerprint(state_lossless, thinking_enabled=False)
    assert fp_lossless_on == fp_lossless_off
    assert "q8_nax_matmul=on" not in fp_lossless_on


# ---------------------------------------------------------------------------
# 3. MTPLXCommandBuilder.swift static check for local_qwen36 gating
# ---------------------------------------------------------------------------


def test_swift_command_builder_gates_local_qwen36_to_qwen35_and_qwen36() -> None:
    src = SWIFT_CMD_BUILDER.read_text(encoding="utf-8")
    assert 'let usesLocalQwen36Template = modelFamily == "qwen3_5" || modelFamily == "qwen3_6"' in src
    assert re.search(
        r'if\s+preset\.chatTemplateProfile\s*==\s*"local_qwen36"\s*,\s*!usesLocalQwen36Template\s*\{\s*chatTemplateProfile\s*=\s*nil\s*\}\s*else\s*\{\s*chatTemplateProfile\s*=\s*preset\.chatTemplateProfile\s*\}',
        src,
    ), "ResolvedDaemonArgs must clear local_qwen36 for non-Qwen3.5/3.6 families (incl. Qwen4)"

    # Claude Code / Codex / DeepSeek Harness stay silent on argv chatTemplateProfile.
    m = re.search(
        r"case\s+\.claudeCode,\s*\.codex,\s*\.deepseekHarness:(.*?)case\s+\.other:",
        src,
        flags=re.DOTALL,
    )
    assert m is not None
    assert "chatTemplateProfile:" not in m.group(1)


# ---------------------------------------------------------------------------
# 4. profiles.py duplicate key hygiene
# ---------------------------------------------------------------------------


def test_profiles_has_single_fused_qsa_qkv_override_key() -> None:
    tree = ast.parse(PROFILES_PATH.read_text(encoding="utf-8"))
    found_keys: list[str] | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "MODEL_RUNTIME_ENV_OVERRIDE_KEYS":
                    assert isinstance(node.value, ast.Call)
                    set_node = node.value.args[0]
                    assert isinstance(set_node, ast.Set)
                    found_keys = [
                        elt.value
                        for elt in set_node.elts
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                    ]
    assert found_keys is not None
    assert found_keys.count("MTPLX_FUSED_QSA_QKV") == 1
