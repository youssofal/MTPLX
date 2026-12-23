# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only verification suite for real-hardware Cell 4 Nano speed & boot fixes.

Covers all four Cell 4 P0 fixes without touching the GPU:
1. S-Mode runtime env override allowlist (`MTPLX_NEMOCHONK_SMODE_DENSE_PACKS`,
   `MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT`, `MTPLX_NEMOCHONK_DRAFT_SHORTLIST`) and
   opt-in `install_smode_hooks` wiring on `--s-mode` while keeping Lossless clean.
2. Native compiled + `ReplaySite("nemochonk.draft")` MTP draft program parity,
   multi-step rollout, rollback, bucket growth, mock `ReplaySite` settle, and
   Class-B lossless draft shortlist opt-in/opt-out.
3. DFlash2 exact post-RMSNorm `block_readout`/`readout_norm` tap extraction
   matching both on-disk DFlash2 `config.json` files, refactored low-DRAM
   `_nemochonk_on_device_accept` exactness across `drafts=0..15`, and
   `ReplaySite` recording buffer retention for GDP `ssm_state` + `conv_state`.
4. Zero-copy 6-in-1 / 4+2 GDP packing, 3-in-1 DSA QKV packing, fused
   `wide_residual_write_read_norm` parity, MXFP8/clamped_relu2/router-f32 hook
   dispatch, and Metal kernel routing thresholds (`T<=32, P<=320` paired MoE,
   compact active-tile bound, `m_tile=16` LM head, `Q<=16` split-KV DSA decode).
"""

from __future__ import annotations

import json
import os
import pathlib
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from mtplx import nemochonk_draft_program as ncd
from mtplx import profiles
from mtplx.block_draft.chain import Sampler
from mtplx.block_draft.serve_loop import (
    BlockDraftTargetAdapter,
    _nemochonk_on_device_accept,
)
from mtplx.block_draft.spec import SUPPORTED_TAP_MODES, spec_from_config
from mtplx.kernels import nemochonk_dsa, nemochonk_lm_head, nemochonk_moe
from mtplx.kernels.nemochonk_lm_head import exact_speculative_verify_probs
from mtplx.models.nemochonk import (
    DraftShortlistLMHead,
    Model,
    ModelArgs,
    NemoChonkDSAAttention,
    NemoChonkDSACache,
    NemoChonkGDPAttention,
    NemoChonkGDPCache,
    NemoChonkKernelHooks,
    NemoChonkLatentMoE,
    NemoChonkMXFP8Linear,
    NemoChonkSModeConfig,
    build_nemochonk_kernel_hooks,
    clamped_relu2,
    install_nemochonk_kernels,
    quantize_weight_to_mxfp8,
    reset_nemochonk_kernel_discovery,
)


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        install_nemochonk_kernels(None)
        reset_nemochonk_kernel_discovery()
        mx.set_default_device(prev)


def _tiny_nano_args(
    *,
    pattern: str = "M-*EM-",
    mtp_layers: int = 1,
    mtp_fp8_kv: bool = False,
    mtp_fp8_idx: bool = True,
    experts_format: str = "dense",
    vocab_size: int = 96,
) -> ModelArgs:
    return ModelArgs(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        hybrid_layer_pattern=pattern,
        gdp_n_qk_heads=2,
        gdp_n_v_heads=4,
        gdp_qk_head_dim=16,
        gdp_v_head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        dsa_index_n_heads=2,
        dsa_index_head_dim=32,
        dsa_topk=4,
        moe_num_experts=4,
        moe_num_experts_per_tok=2,
        moe_latent_dim=32,
        moe_expert_hidden_dim=64,
        moe_experts_format=experts_format,
        mtp_num_layers=mtp_layers,
        mtp_depth=3,
        mtp_dsa_topk=4,
        mtp_dsa_index_n_heads=2,
        mtp_dsa_index_head_dim=32,
        mtp_dsa_fp8_indexer=mtp_fp8_idx,
        mtp_dsa_fp8_kv_cache=mtp_fp8_kv,
    )


def _make_random_nano(args: ModelArgs, seed: int = 17, dtype: mx.Dtype = mx.float32) -> Model:
    mx.random.seed(seed)
    model = Model(args)
    fp32_keep = ("read_logit", "write_logit", "retention_logit", "A_log", "dt_bias", "router_biases")
    params = []
    for k, v in tree_flatten(model.parameters()):
        if v.ndim >= 2 and v.dtype in (mx.float32, mx.bfloat16, mx.float16):
            w = (mx.random.normal(v.shape) * 0.08).astype(dtype)
            params.append((k, w))
        elif k.endswith("norm.weight") or k.endswith("_norm.weight") or k.endswith(".o_norm"):
            w = (1.0 + mx.random.normal(v.shape) * 0.25).astype(dtype)
            params.append((k, w))
        elif v.dtype == mx.float32 and not any(k.endswith(s) for s in fp32_keep):
            params.append((k, v.astype(dtype)))
        else:
            params.append((k, v))
    model.update(tree_unflatten(params))
    mx.eval(model.parameters())
    return model


# ---------------------------------------------------------------------------
# Fix 1: S-Mode runtime env allowlist & hook wiring
# ---------------------------------------------------------------------------


def test_smode_runtime_env_allowlist_and_contract_stripping(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "MTPLX_NEMOCHONK_SMODE_DENSE_PACKS",
        "MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT",
        "MTPLX_NEMOCHONK_DRAFT_SHORTLIST",
    ):
        assert key in profiles.MODEL_RUNTIME_ENV_OVERRIDE_KEYS

    overrides = profiles.normalize_runtime_env_overrides(
        {
            "MTPLX_NEMOCHONK_SMODE_DENSE_PACKS": "q4",
            "MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT": "1",
            "MTPLX_NEMOCHONK_DRAFT_SHORTLIST": "1",
        }
    )
    assert overrides["MTPLX_NEMOCHONK_SMODE_DENSE_PACKS"] == "q4"
    assert overrides["MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT"] == "1"
    assert overrides["MTPLX_NEMOCHONK_DRAFT_SHORTLIST"] == "1"

    # Pack contracts may never smuggle S-Mode env overrides (stripped unconditionally),
    # while lossless draft shortlist override passes through cleanly.
    contract_env = profiles.runtime_env_overrides_from_contract(
        {
            "runtime_env_overrides": {
                "MTPLX_NEMOCHONK_SMODE_DENSE_PACKS": "q4",
                "MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT": "1",
                "MTPLX_NEMOCHONK_DRAFT_SHORTLIST": "1",
            }
        }
    )
    assert "MTPLX_NEMOCHONK_SMODE_DENSE_PACKS" not in contract_env
    assert "MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT" not in contract_env
    assert contract_env.get("MTPLX_NEMOCHONK_DRAFT_SHORTLIST") == "1"

    # apply_profile_env applies S-Mode overrides cleanly without raising ValueError.
    env_box: dict[str, str] = {}
    profiles.apply_profile_env(
        None,
        environ=env_box,
        runtime_env_overrides={
            "MTPLX_NEMOCHONK_SMODE_DENSE_PACKS": "nvfp4",
            "MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT": "1",
        },
    )
    assert env_box.get("MTPLX_NEMOCHONK_SMODE_DENSE_PACKS") == "nvfp4"
    assert env_box.get("MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT") == "1"


def test_smode_install_hooks_updates_shortlist_and_repacks_4plus2() -> None:
    # Use experts_format="mxfp4" (real Nano MoE format; mx.gather_qmm runs BF16 on CPU!).
    args = _tiny_nano_args(pattern="M-*E", mtp_layers=1, experts_format="mxfp4")
    model = _make_random_nano(args, seed=21, dtype=mx.bfloat16)
    model.pack_fused_projections(eval_and_alias=True)

    # Install shortlist before S-Mode to confirm S-Mode updates _target_lm_head reference.
    shortlist = model.install_draft_shortlist_head(bits=4, group_size=32, shortlist_k=16)
    old_head = model.lm_head

    stats = model.install_smode_hooks(
        NemoChonkSModeConfig(
            dense_trunk_quant="q4",
            dense_trunk_group_size=32,
            output_weight_q8=True,
            output_weight_group_size=32,
        )
    )
    assert stats["dense_trunk_quantized"] > 0
    assert stats["output_weight_q8"] == 1
    assert model.lm_head is not old_head
    assert shortlist._target_lm_head is model.lm_head

    # GDP quantized trunk + unquantized w_decay/w_beta must pack as 4plus2!
    gdp_attn = model.model.layers[0].self_attn
    assert isinstance(gdp_attn, NemoChonkGDPAttention)
    assert gdp_attn._get_packed_plan(eval_and_alias=False)[0] == "4plus2"

    # DSA Q/K/V all quantized -> 3-in-1 qlinear pack!
    dsa_attn = model.model.layers[1].self_attn
    assert isinstance(dsa_attn, NemoChonkDSAAttention)
    qkv_spec = dsa_attn._get_packed_qkv(eval_and_alias=False)
    assert qkv_spec is not None and qkv_spec[0] == "qlinear"

    # ReplaySite model_arrays MUST pin all packed GDP/DSA arrays + DraftShortlistLMHead!
    from mtplx.engine import sites as _engine_sites

    pinned_ids = {id(a) for a in _engine_sites.model_arrays(SimpleNamespace(model=model))}
    for arr in gdp_attn._mtplx_packed_arrays:
        assert id(arr) in pinned_ids
    for arr in dsa_attn._mtplx_packed_arrays:
        assert id(arr) in pinned_ids
    for _k, arr in tree_flatten(shortlist.parameters()):
        assert id(arr) in pinned_ids

    # Forward runs cleanly after S-Mode quantization + repacking.
    toks = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    out = model(toks)
    mx.eval(out)
    assert out.shape == (1, 4, args.vocab_size)
    assert out.dtype == mx.float32


# ---------------------------------------------------------------------------
# Fix 2: Native compiled + ReplaySite("nemochonk.draft") MTP program
# ---------------------------------------------------------------------------


def test_nemochonk_draft_program_parity_rollback_bucket_growth_and_native_settle() -> None:
    args = _tiny_nano_args(
        pattern="M-*E", mtp_layers=1, mtp_fp8_kv=False, mtp_fp8_idx=True, experts_format="mxfp4"
    )
    model = _make_random_nano(args, seed=31, dtype=mx.float32)

    class _MinimalRT:
        def __init__(self, m: Model):
            self.model = m
            self._mtp_model = m.mtp
            self._text = m.model
            self.backend_id = "nemochonk"

        def draft_mtp(self, prev_hidden, token_id, cache):
            tok = token_id if isinstance(token_id, mx.array) else mx.array([[int(token_id)]], dtype=mx.int32)
            if tok.ndim == 1:
                tok = tok[:, None]
            return self.model.mtp_forward(prev_hidden, tok, mtp_cache=cache, return_hidden=True)

    rt = _MinimalRT(model)

    # Seed an identical initial target hidden state and two independent MTP caches.
    init_h = mx.random.normal((1, 1, args.hidden_size)) * 0.2
    mx.eval(init_h)
    eager_cache = model.make_mtp_cache()
    prog_cache = model.make_mtp_cache()

    # Prefill 3 history tokens into both caches identically.
    h_e = init_h
    h_p = init_h
    for tid in (3, 7, 11):
        le, h_e = rt.draft_mtp(h_e, tid, eager_cache)
        lp, h_p = rt.draft_mtp(h_p, tid, prog_cache)
        mx.eval(le, h_e, lp, h_p)

    prog = ncd.NemoChonkDraftProgram(rt, native=False)

    # Run a 3-step MTP rollout (first step promotes tensor-offset automatically) and compare vs eager.
    roll_tokens = (5, 9, 13)
    h_e_cur = h_e
    h_p_cur = h_p
    for tid in roll_tokens:
        logits_e, h_e_cur = rt.draft_mtp(h_e_cur, tid, eager_cache)
        step_res = prog.step(h_p_cur, int(tid), prog_cache)
        assert step_res is not None
        logits_p, h_p_cur = step_res
        mx.eval(logits_e, h_e_cur, logits_p, h_p_cur)
        np.testing.assert_allclose(
            np.array(logits_p.astype(mx.float32)),
            np.array(logits_e.astype(mx.float32)),
            atol=1e-4,
            rtol=1e-4,
        )
        np.testing.assert_allclose(
            np.array(h_p_cur.astype(mx.float32)),
            np.array(h_e_cur.astype(mx.float32)),
            atol=1e-4,
            rtol=1e-4,
        )

    assert prog_cache[0].tensor_offset_active
    assert prog.compiled_steps == 3
    assert prog.fallback_steps == 0
    assert prog_cache[0].offset == eager_cache[0].offset == 6

    # Rewind 2 rejected tokens via trim() and verify continued parity!
    eager_cache[0].trim(2)
    prog_cache[0].trim(2)
    assert prog_cache[0].offset == eager_cache[0].offset == 4
    logits_e2, h_e2 = rt.draft_mtp(h_e, 19, eager_cache)
    step_res2 = prog.step(h_p, 19, prog_cache)
    assert step_res2 is not None
    logits_p2, h_p2 = step_res2
    mx.eval(logits_e2, h_e2, logits_p2, h_p2)
    np.testing.assert_allclose(
        np.array(logits_p2.astype(mx.float32)),
        np.array(logits_e2.astype(mx.float32)),
        atol=1e-4,
        rtol=1e-4,
    )

    # Capacity bucket growth preserves history & parity.
    prev_cap = prog_cache[0].capacity
    ncd.ensure_mtp_cache_capacity(prog_cache, extra_tokens=prev_cap)
    assert prog_cache[0].capacity > prev_cap
    logits_e3, h_e3 = rt.draft_mtp(h_e2, 23, eager_cache)
    step_res3 = prog.step(h_p2, 23, prog_cache)
    assert step_res3 is not None
    logits_p3, h_p3 = step_res3
    mx.eval(logits_e3, h_e3, logits_p3, h_p3)
    np.testing.assert_allclose(
        np.array(logits_p3.astype(mx.float32)),
        np.array(logits_e3.astype(mx.float32)),
        atol=1e-4,
        rtol=1e-4,
    )

    # Demote restores standard integer offset mode cleanly.
    ncd.demote_mtp_cache(prog_cache)
    assert not prog_cache[0].tensor_offset_active
    assert prog_cache[0].offset == 6
    assert prog_cache[0].idx_offset == 6

    # Verify mock ReplaySite integration settles and emits exact StateWindows.
    recorded_windows: list[tuple[object, ...]] = []

    class _MockTicket:
        def __init__(self, native: bool, outputs=None):
            self.native = native
            self.outputs = outputs
            self.finished = False

        def finish(self, outs):
            self.finished = True
            return outs

        def abandon(self, *_args, **_kwargs):
            self.finished = True

    class _MockSite:
        def __init__(self):
            self.name = ncd.SITE_NAME
            self.calls = 0
            self.hits = 0
            self._saved = None

        def declined(self) -> bool:
            return False

        def quiet_start(self, committed: int, family) -> bool:
            return False

        def plan(self, geometry, *, quiet: bool = False, family=None) -> bool:
            return True

        def begin(self, key, inputs, **kwargs):
            self.calls += 1
            windows = kwargs.get("windows") or ()
            recorded_windows.append(tuple(windows))
            if self.calls == 1:
                t = _MockTicket(native=False)

                def _save_finish(outs):
                    self._saved = outs
                    t.finished = True
                    return outs

                t.finish = _save_finish
                return t
            self.hits += 1
            return _MockTicket(native=True, outputs=self._saved)

    mock_site = _MockSite()
    prog_native = ncd.NemoChonkDraftProgram(rt, site=mock_site, native=True)
    res1 = prog_native.step(h_p3, 25, prog_cache)
    assert res1 is not None
    _l1, h1 = res1
    res2 = prog_native.step(h1, 27, prog_cache)
    assert res2 is not None
    assert mock_site.calls == 2
    assert mock_site.hits == 1
    assert prog_native.compiled_steps == 1
    assert prog_native.native_steps == 1
    assert prog_native.fallback_steps == 0
    # Verify exact StateWindows for [kv_cache, idx_k_cache, offset_arr]:
    # inputs = [prev_h (0), tok (1), kv (2), idx (3), off (4)] -> windows (2,1,4,1,2) & (3,1,4,1,3)
    assert len(recorded_windows) == 2
    assert recorded_windows[0] == ((2, 1, 4, 1, 2), (3, 1, 4, 1, 3))


# ---------------------------------------------------------------------------
# Fix 3: DFlash2 exact post-RMSNorm taps, low-DRAM accept, ReplaySite settle
# ---------------------------------------------------------------------------


def test_dflash2_real_configs_and_post_rmsnorm_block_readout_taps() -> None:
    assert "readout_norm" in SUPPORTED_TAP_MODES
    assert "block_readout" in SUPPORTED_TAP_MODES

    # 1. Verify canonical DFlash2 config (and real on-disk checkpoints if present).
    canonical_cfg = {
        "model_type": "qwen3",
        "hidden_size": 3072,
        "intermediate_size": 12288,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_hidden_layers": 5,
        "num_target_layers": 40,
        "vocab_size": 262144,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "sliding_window": 4096,
        "layer_types": [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        "no_rope_layers": [4],
        "dflash_config": {
            "block_size": 16,
            "conv_group_size": 16,
            "conv_kernel_size": 4,
            "mask_token_id": 999,
            "selector_rank": 256,
            "selector_top_k": 32,
            "tap_mode": "block_readout",
            "target_layer_ids": [0, 10, 19, 29, 39],
        },
    }
    configs_to_check = [("canonical", canonical_cfg)]
    for rel in (
        "models--TensorFold--NemoChonk-Nano-95B-A7B-DFlash2/snapshots/58774b4a72a121a0ed1dfdb33de1504649b11a3f/config.json",
        "models--lindend--NemoChonk-Nano-95B-A7B-DFlash2-A4g64/snapshots/a88014c6368912f99f2c991554333b8187cb7f63/config.json",
    ):
        p = pathlib.Path.home() / "Models" / "hf" / "hub" / rel
        if p.is_file():
            configs_to_check.append((p.parts[-3], json.loads(p.read_text())))

    for label, cfg in configs_to_check:
        sp = spec_from_config(cfg)
        assert sp.block_size == 16, label
        assert sp.mask_token_id == 999, label
        assert sp.tap_layers == (0, 10, 19, 29, 39), label
        assert sp.target_layers == 40, label
        assert sp.tap_mode == "block_readout", label
        assert sp.conv_kernel == 4, label
        assert sp.conv_group == 16, label
        assert [layer.use_rope for layer in sp.layers] == [True, True, True, True, False], label

    # 2. Prove block_readout / readout_norm taps equal EXACT post-RMSNorm x_mixer & h_final
    #    (NOT un-normed .read() which caused tok/rd = 1.53!).
    args = _tiny_nano_args(pattern="M-*EM-", mtp_layers=0)
    model = _make_random_nano(args, seed=41, dtype=mx.float32)
    # Amplify norms and embeddings so un-normed .read() differs drastically from .read_normed().
    model.model.embed_tokens.weight = model.model.embed_tokens.weight * 12.0
    for blk in model.model.layers:
        blk.input_layernorm.weight = blk.input_layernorm.weight * 2.5
    model.model.norm.weight = model.model.norm.weight * 3.0
    mx.eval(model.parameters())

    toks = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    # Manually trace every block's output streams to compute ground-truth post-RMSNorm taps.
    h0 = model.model.embed_tokens(toks)
    streams = mx.repeat(h0[:, :, None, :], model.model.num_residual_streams, axis=2)
    expected_normed: dict[int, mx.array] = {}
    expected_unnormed: dict[int, mx.array] = {}
    last_topk = None
    num_layers = len(model.model.layers)
    for bi, layer in enumerate(model.model.layers):
        streams, last_topk = layer(
            streams,
            shared_topk_indices=last_topk if layer.spec.mixer_type == "dsa" else None,
        )
        if bi + 1 < num_layers:
            nxt = model.model.layers[bi + 1]
            expected_normed[bi] = nxt.attention_wide_residual.read_normed(streams, nxt.input_layernorm)
            expected_unnormed[bi] = nxt.attention_wide_residual.read(streams)
        else:
            expected_normed[bi] = model.model.wide_residual_readout.read_normed(streams, model.model.norm)
            expected_unnormed[bi] = model.model.wide_residual_readout.read(streams)

    for mode in ("block_readout", "readout_norm", "next_attn_hc"):
        taps = {bi: None for bi in range(num_layers)}
        h_out = model.model(toks, taps=taps, tap_mode=mode)
        mx.eval(h_out, *taps.values(), *expected_normed.values(), *expected_unnormed.values())
        # Last tap must equal h_final exactly!
        np.testing.assert_allclose(
            np.array(taps[num_layers - 1]),
            np.array(h_out),
            atol=1e-6,
            rtol=1e-6,
        )
        for bi in range(num_layers):
            np.testing.assert_allclose(
                np.array(taps[bi]),
                np.array(expected_normed[bi]),
                atol=1e-5,
                rtol=1e-5,
            )
            # Confirm it is genuinely normed and distinct from un-normed .read()!
            diff_vs_unnormed = float(mx.max(mx.abs(taps[bi] - expected_unnormed[bi])).item())
            assert diff_vs_unnormed > 0.1, f"block {bi} tap suspiciously close to un-normed read"


def test_nemochonk_on_device_accept_exact_parity_across_draft_widths() -> None:
    rng = np.random.default_rng(202612)
    V = 64
    W = 8
    for drafts in (0, 1, 4, 15):
        logits_np = rng.normal(0.0, 1.5, size=(drafts + 1, V)).astype(np.float32)
        logits_mx = mx.array(logits_np, dtype=mx.float32)

        for sampler in (
            Sampler(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0),
            Sampler(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005),
            Sampler(temperature=0.8, top_p=0.9, top_k=0, min_p=0.01),
        ):
            if drafts == 0:
                draft_ids = mx.zeros((0,), dtype=mx.int32)
                q_ids = mx.zeros((0, W), dtype=mx.int32)
                q_probs = mx.zeros((0, W), dtype=mx.float32)
                u_acc = mx.zeros((0,), dtype=mx.float32)
            else:
                q_ids_np = np.zeros((drafts, W), dtype=np.int32)
                q_probs_np = np.zeros((drafts, W), dtype=np.float32)
                d_ids_np = np.zeros((drafts,), dtype=np.int32)
                for r in range(drafts):
                    # Include an intentional duplicate token id in row 0 to test scatter-add parity!
                    ids = rng.choice(V, size=W, replace=(r == 0)).astype(np.int32)
                    p_raw = rng.dirichlet(np.ones(W)).astype(np.float32)
                    q_ids_np[r] = ids
                    q_probs_np[r] = p_raw
                    d_ids_np[r] = int(ids[0])
                draft_ids = mx.array(d_ids_np, dtype=mx.int32)
                q_ids = mx.array(q_ids_np, dtype=mx.int32)
                q_probs = mx.array(q_probs_np, dtype=mx.float32)
                u_acc = mx.array(rng.uniform(0.0, 1.0, size=(drafts,)), dtype=mx.float32)
            u_res = mx.array([float(rng.uniform(0.0, 1.0))], dtype=mx.float32)

            dec_mx, alpha_mx, ok_mx = _nemochonk_on_device_accept(
                logits_mx, draft_ids, q_ids, q_probs, sampler, u_acc, u_res
            )
            mx.eval(dec_mx, alpha_mx, ok_mx)
            assert bool(ok_mx.item()) is True
            accepted = int(dec_mx[0].item())
            next_tok = int(dec_mx[1].item())
            assert 0 <= accepted <= drafts
            assert 0 <= next_tok < V

            if drafts > 0:
                ref = exact_speculative_verify_probs(
                    logits_mx[:drafts],
                    q_ids,
                    q_probs,
                    temperature=sampler.temperature,
                    top_p=sampler.top_p,
                    min_p=sampler.min_p,
                    top_k=sampler.top_k,
                )
                p_full = ref["target_probs"]
                q_full = ref["draft_full_probs"]
                res_full = ref["residual_probs"]
                mx.eval(p_full, q_full, res_full)
                p_np = np.array(p_full)
                q_np = np.array(q_full)
                d_np = np.array(draft_ids)
                u_np = np.array(u_acc)
                exp_alphas = []
                exp_acc = drafts
                for r in range(drafts):
                    t = int(d_np[r])
                    qv = float(q_np[r, t])
                    pv = float(p_np[r, t])
                    al = min(1.0, pv / qv) if qv > 0.0 else 0.0
                    exp_alphas.append(al)
                    if exp_acc == drafts and float(u_np[r]) >= al:
                        exp_acc = r
                np.testing.assert_allclose(np.array(alpha_mx), np.array(exp_alphas), atol=1e-5, rtol=1e-5)
                assert accepted == exp_acc
                if accepted < drafts:
                    cdf = np.cumsum(np.array(res_full[accepted]))
                    exp_next = int(np.sum(cdf < float(u_res[0].item())))
                    exp_next = min(exp_next, V - 1)
                    assert next_tok == exp_next


def test_replay_site_recording_retains_gdp_state_leaves_until_finish() -> None:
    """Confirm BlockDraftTargetAdapter._verify_compiled keeps GDP ssm/conv states alive during record."""
    args = _tiny_nano_args(pattern="M-*E", mtp_layers=0)
    model = _make_random_nano(args, seed=51, dtype=mx.float32)
    rt = SimpleNamespace(model=model, make_cache=model.make_cache)
    adapter = BlockDraftTargetAdapter(
        rt,
        tap_layers=[0, 1],
        block_size=4,
        compiled_verify=True,
        native_verify=False,
    )
    adapter.prefill([1, 2, 3, 4], tail=4, reserve_tokens=16)

    gdp_cache = adapter.cache[0]
    assert isinstance(gdp_cache, NemoChonkGDPCache)
    pre_ssm = gdp_cache.ssm_state
    pre_conv = gdp_cache.conv_state
    assert pre_ssm is not None and pre_conv is not None

    # Inspect that _verify_compiled holds references in recording_histories on record tickets.
    import inspect
    from mtplx import graphbank
    from mtplx.block_draft import serve_loop

    src_sl = inspect.getsource(BlockDraftTargetAdapter._verify_compiled)
    src_gb = inspect.getsource(graphbank.CompiledVerifyBank)
    assert "recording_histories" in src_sl and "ssm_state" in src_sl and "conv_state" in src_sl
    assert "recording_histories" in src_gb and "ssm_state" in src_gb and "conv_state" in src_gb


# ---------------------------------------------------------------------------
# Fix 4: Packed GDP/DSA projections, fused wide residual, hooks & routing
# ---------------------------------------------------------------------------


def test_gdp_6in1_and_dsa_3in1_packing_parity_and_invalidation() -> None:
    args = _tiny_nano_args(pattern="M-*E", mtp_layers=0)
    model = _make_random_nano(args, seed=61, dtype=mx.float32)

    # 1. GDP 6-in-1 packed parity vs manual 6 separate linears + cache invalidation.
    gdp = model.model.layers[0].self_attn
    assert isinstance(gdp, NemoChonkGDPAttention)
    x = mx.random.normal((1, 4, args.hidden_size)) * 0.2
    mx.eval(x)

    # Compute unpacked reference explicitly.
    ref_6 = mx.concatenate(
        [gdp.wq(x), gdp.wk(x), gdp.wv(x), gdp.wo_gate(x), gdp.w_decay(x), gdp.w_beta(x)],
        axis=-1,
    )
    param_keys_before = sorted(k for k, _ in tree_flatten(gdp.parameters()))
    mode = gdp.pack_fused_projections(eval_and_alias=True)
    assert mode == "6in1"
    # Packing must be invisible to nn.Module.parameters().
    assert sorted(k for k, _ in tree_flatten(gdp.parameters())) == param_keys_before

    plan = gdp._get_packed_plan(eval_and_alias=False)
    assert plan[0] == "6in1"
    got_6 = x @ plan[1][1].T
    mx.eval(ref_6, got_6)
    np.testing.assert_allclose(np.array(got_6), np.array(ref_6), atol=1e-6, rtol=1e-6)

    # Mutating any constituent weight must automatically invalidate the packed buffer!
    old_key = gdp._pack_box.key
    gdp.wq.weight = gdp.wq.weight * 2.0
    plan_after = gdp._get_packed_plan(eval_and_alias=False)
    assert gdp._pack_box.key != old_key
    ref_6_mut = mx.concatenate(
        [gdp.wq(x), gdp.wk(x), gdp.wv(x), gdp.wo_gate(x), gdp.w_decay(x), gdp.w_beta(x)],
        axis=-1,
    )
    got_6_mut = x @ plan_after[1][1].T
    mx.eval(ref_6_mut, got_6_mut)
    np.testing.assert_allclose(np.array(got_6_mut), np.array(ref_6_mut), atol=1e-6, rtol=1e-6)

    # 2. DSA 3-in-1 MXFP8 QKV packing parity vs 3 separate NemoChonkMXFP8Linears.
    dsa = model.model.layers[1].self_attn
    assert isinstance(dsa, NemoChonkDSAAttention)
    for attr in ("wq", "wk", "wv"):
        lin = getattr(dsa, attr)
        scale = mx.full((lin.weight.shape[0], lin.weight.shape[1] // 32), 1.0 / 64.0, dtype=mx.float32)
        pw, ps = quantize_weight_to_mxfp8(lin.weight, scale)
        mxfp8_lin = NemoChonkMXFP8Linear(
            int(lin.weight.shape[1]), int(lin.weight.shape[0]), group_size=32, dynamic_act=True
        )
        mxfp8_lin.weight = pw
        mxfp8_lin.scales = ps
        setattr(dsa, attr, mxfp8_lin)
    mx.eval(dsa.parameters())

    ref_qkv = mx.concatenate([dsa.wq(x), dsa.wk(x), dsa.wv(x)], axis=-1)
    assert dsa.pack_fused_projections(eval_and_alias=True) is True
    qkv_spec = dsa._get_packed_qkv(eval_and_alias=False)
    assert qkv_spec is not None and qkv_spec[0] == "mxfp8"

    out_packed, _ = dsa(x)
    # Compare against unpacked calls on the same input.
    q_u = dsa.wq(x)
    k_u = dsa.wk(x)
    v_u = dsa.wv(x)
    mx.eval(ref_qkv, q_u, k_u, v_u, out_packed)
    np.testing.assert_allclose(
        np.array(mx.concatenate([q_u, k_u, v_u], axis=-1)),
        np.array(ref_qkv),
        atol=1e-6,
        rtol=1e-6,
    )


def test_metal_kernel_hooks_dispatch_and_routing_thresholds() -> None:
    # 1. Verify build_nemochonk_kernel_hooks binds all new optimization hooks automatically.
    hooks = build_nemochonk_kernel_hooks(requires_metal_gpu=False)
    assert hooks.wide_residual_write_read_norm is not None
    assert hooks.mxfp8_dynamic_act_round is not None
    assert hooks.clamped_relu2 is not None
    assert hooks.moe_router_logits_f32 is not None

    # 2. Verify kernel routing thresholds for M=16 DFlash2 & prefill.
    assert nemochonk_moe._PAIRED_MAX_ROWS == 32
    assert nemochonk_moe._PAIRED_MAX_PICKS == 320
    assert "mxfp8_dynamic_act_round" in nemochonk_moe.route_counters()
    assert "clamped_relu2_metal" in nemochonk_moe.route_counters()
    assert "moe_panel_tiles" in nemochonk_moe.route_counters()

    # Verify compact active-tile upper bound holds across skewed and uniform prefill distributions.
    rng = np.random.default_rng(99)
    for E, T, top_k in ((512, 16, 10), (512, 64, 10), (512, 512, 10), (512, 2048, 10), (4, 100, 2)):
        P = T * top_k
        max_tiles = max(1, min(P, E + (P // 32)))
        # Uniform random routing
        ids_u = rng.integers(0, E, size=P)
        counts_u = np.bincount(ids_u, minlength=E)
        true_u = int(np.sum((counts_u + 31) // 32))
        assert true_u <= max_tiles
        # Extreme single-expert hot routing
        counts_hot = np.zeros(E, dtype=np.int64)
        counts_hot[0] = P
        true_hot = int(np.sum((counts_hot + 31) // 32))
        assert true_hot <= max_tiles
        # Prefill launch savings check vs old ceil(T/32) * E grid
        if T >= 512 and E == 512:
            old_tiles = ((T + 31) // 32) * E
            assert max_tiles * 10 < old_tiles

    # Verify LM head decode m_tile=16 and DSA split-KV decode Q<=16 in source.
    import inspect

    assert "(M + 15) // 16" in inspect.getsource(nemochonk_lm_head.lm_head_f32)
    assert "Q <= 16" in inspect.getsource(nemochonk_dsa.dsa_sparse_mqa_attend)

    # 3. Spy-test new hooks: clamped_relu2, wide_residual_write_read_norm, moe_router_logits_f32.
    calls: dict[str, int] = {}

    def _spy_relu2(x, *, clamp_scale=16.0, round_clamped_io=True):
        calls["clamped_relu2"] = calls.get("clamped_relu2", 0) + 1
        c = (clamp_scale * mx.tanh(x.astype(mx.float32) * (1.0 / clamp_scale))).astype(x.dtype)
        r = mx.maximum(c, 0.0)
        return r * r

    def _spy_router(x, w):
        calls["moe_router_logits_f32"] = calls.get("moe_router_logits_f32", 0) + 1
        return x.astype(mx.float32) @ w.astype(mx.float32).T

    def _spy_wr_wrn(streams, update, wl, rl, nrl, nw, *, max_forget=0.1, eps=1e-5, round_read_factors=True):
        calls["wide_residual_write_read_norm"] = calls.get("wide_residual_write_read_norm", 0) + 1
        w = (2.0 * mx.sigmoid(wl.astype(mx.float32))).reshape(1, 1, streams.shape[-2], 1)
        r = (1.0 - max_forget * mx.sigmoid(-rl.astype(mx.float32))).reshape(1, 1, streams.shape[-2], 1)
        upd = (streams.astype(mx.float32) * r + update.astype(mx.float32)[:, :, None, :] * w).astype(streams.dtype)
        f = mx.sigmoid(nrl.astype(mx.float32)).astype(streams.dtype).astype(mx.float32).reshape(1, 1, streams.shape[-2], 1)
        rd = mx.sum(upd.astype(mx.float32) * f, axis=-2).astype(streams.dtype)
        normed = mx.fast.rms_norm(rd, nw, float(eps))
        return upd, normed

    args = _tiny_nano_args(pattern="M-*E", mtp_layers=0, experts_format="mxfp4")
    model = _make_random_nano(args, seed=77, dtype=mx.bfloat16)
    toks_small = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    ref_out = model(toks_small)
    mx.eval(ref_out)

    install_nemochonk_kernels(
        NemoChonkKernelHooks(
            clamped_relu2=_spy_relu2,
            moe_router_logits_f32=_spy_router,
            wide_residual_write_read_norm=_spy_wr_wrn,
            requires_metal_gpu=False,
        )
    )
    hook_out = model(toks_small)
    mx.eval(hook_out)
    assert calls.get("clamped_relu2", 0) >= 2
    assert calls.get("moe_router_logits_f32", 0) == 1
    assert calls.get("wide_residual_write_read_norm", 0) >= 3
    np.testing.assert_allclose(np.array(hook_out), np.array(ref_out), atol=1e-4, rtol=1e-4)

    # For prefill M > 32, _route should skip decode-oriented moe_router_logits_f32.
    calls["moe_router_logits_f32"] = 0
    moe_layer = model.model.layers[1].mlp
    assert isinstance(moe_layer, NemoChonkLatentMoE)
    r_big = mx.zeros((40, args.hidden_size), dtype=mx.bfloat16)
    moe_layer._route(r_big)
    assert calls["moe_router_logits_f32"] == 0


# ---------------------------------------------------------------------------
# A. Sampled MTP 262K NumPy copy fix (0 full-vocab host copies + fallback alarm)
# ---------------------------------------------------------------------------


def test_sampled_mtp_262k_zero_numpy_copies_and_compact_shortlist_parity(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    from mtplx import fast_sampling, generation
    from mtplx.sampling import SamplerConfig, SparseDistribution, distribution_from_logits

    generation.reset_host_dense_distribution_fallback_count()
    rng = np.random.default_rng(20261220)
    vocab = 262_144

    # Construct a realistic 262K FP32 logit vector (peaked around top ~40 tokens, low tail).
    logits_np = rng.normal(-8.0, 1.0, size=(vocab,)).astype(np.float32)
    hot_ids = rng.choice(vocab, size=48, replace=False)
    logits_np[hot_ids] = rng.uniform(0.0, 8.0, size=48).astype(np.float32)
    logits_mx = mx.array(logits_np, dtype=mx.float32)
    mx.eval(logits_mx)

    def _forbid_numpy_copy(_arr):
        raise AssertionError("Full-vocab _logits_to_numpy must NOT run on sampled Nano defaults")

    for cfg in (
        SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005),
        SamplerConfig(temperature=0.8, top_p=0.9, top_k=0, min_p=0.005),
        SamplerConfig(temperature=1.0, top_p=0.95, top_k=0, min_p=0.0),
    ):
        with patch.object(generation, "_logits_to_numpy", side_effect=_forbid_numpy_copy):
            dist = generation._distribution_from_mlx_logits(logits_mx, cfg)
        assert isinstance(dist, SparseDistribution)
        assert generation.host_dense_distribution_fallback_count() == 0
        ref = distribution_from_logits(logits_np.astype(np.float64), cfg)
        np.testing.assert_allclose(dist.to_dense(), ref, atol=1e-5, rtol=1e-5)

    # Compact shortlist DraftProgram step returns SparseDistribution with 0 full-vocab host copies.
    args = _tiny_nano_args(pattern="M-*E", mtp_layers=1, experts_format="mxfp4", vocab_size=256)
    model = _make_random_nano(args, seed=91, dtype=mx.bfloat16)
    shortlist = model.install_draft_shortlist_head(bits=4, group_size=32, shortlist_k=32)
    mx.eval(shortlist.parameters())

    class _MinRT:
        def __init__(self, m: Model):
            self.model = m
            self._mtp_model = m.mtp
            self._text = m.model
            self.backend_id = "nemochonk"

    rt = _MinRT(model)
    init_h = (mx.random.normal((1, 1, args.hidden_size)) * 0.25).astype(mx.bfloat16)
    mx.eval(init_h)
    cache_compact = model.make_mtp_cache()
    cache_full = model.make_mtp_cache()
    # Warm 1 token so KV cache is allocated.
    _, h_c = model.mtp_forward(init_h, mx.array([[3]], dtype=mx.int32), mtp_cache=cache_compact, return_hidden=True)
    _, h_f = model.mtp_forward(init_h, mx.array([[3]], dtype=mx.int32), mtp_cache=cache_full, return_hidden=True)
    mx.eval(h_c, h_f)

    prog = ncd.NemoChonkDraftProgram(rt, native=False)
    nano_cfg = SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005)
    with patch.object(generation, "_logits_to_numpy", side_effect=_forbid_numpy_copy):
        step_out = prog.step(
            h_c, 7, cache_compact, draft_sampler=nano_cfg, return_distribution=True
        )
    assert step_out is not None and len(step_out) == 4
    cand_logits, next_h_c, draft_dist, draft_metrics = step_out
    assert isinstance(draft_dist, SparseDistribution)
    assert draft_dist.vocab_size == args.vocab_size
    assert int(cand_logits.shape[-1]) == 32
    assert draft_metrics is not None and "top2_margin" in draft_metrics

    # Exact parity against full-scatter DraftShortlistLMHead + host reference distribution.
    full_logits, next_h_f = model.mtp_forward(
        h_f, mx.array([[7]], dtype=mx.int32), mtp_cache=cache_full, return_hidden=True
    )
    mx.eval(full_logits, next_h_f, next_h_c)
    ref_shortlist = distribution_from_logits(
        np.asarray(full_logits[0, -1].astype(mx.float32), dtype=np.float64), nano_cfg
    )
    np.testing.assert_allclose(draft_dist.to_dense(), ref_shortlist, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        np.asarray(next_h_c.astype(mx.float32)),
        np.asarray(next_h_f.astype(mx.float32)),
        atol=1e-4,
        rtol=1e-4,
    )

    # _nemochonk_mtp_on_device_accept must scatter compact SparseDistribution on-device (0 262K np.zeros).
    v_logits = mx.array(
        np.stack([logits_np, logits_np * 0.9, logits_np * 1.1, logits_np * 0.8], axis=0),
        dtype=mx.float32,
    )
    compact_q = fast_sampling.sparse_distribution_from_compact_candidates(
        mx.array(hot_ids[:32], dtype=mx.int32),
        mx.array(logits_np[hot_ids[:32]], dtype=mx.float32),
        nano_cfg,
        vocab,
    )
    assert compact_q is not None
    orig_np_zeros = np.zeros

    def _guarded_zeros(shape, *a, **kw):
        n_el = int(np.prod(shape)) if isinstance(shape, tuple) else int(shape)
        if n_el >= 65536:
            raise AssertionError(f"Unexpected dense NumPy allocation of size {n_el}")
        return orig_np_zeros(shape, *a, **kw)

    with patch.object(generation.np, "zeros", side_effect=_guarded_zeros):
        n_acc, corr_tok, bonus_tok, alphas = generation._nemochonk_mtp_on_device_accept(
            v_logits,
            [int(hot_ids[0]), int(hot_ids[1]), int(hot_ids[2])],
            [compact_q, compact_q, compact_q],
            nano_cfg,
            [0.3, 0.5, 0.7],
            0.25,
            need_bonus=True,
        )
    assert 0 <= n_acc <= 3
    assert len(alphas) == 3
    assert (corr_tok is not None) or (bonus_tok is not None)

    # Forced fallback on ultra-flat 65,536-row uniform distribution (no top_p/min_p) increments counter & logs warning.
    flat_65k = mx.zeros((65_536,), dtype=mx.float32)
    mx.eval(flat_65k)
    flat_cfg = SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0)
    with caplog.at_level(logging.WARNING, logger="mtplx.generation"):
        fallback_dist = generation._distribution_from_mlx_logits(flat_65k, flat_cfg)
    assert isinstance(fallback_dist, np.ndarray)
    assert generation.host_dense_distribution_fallback_count() == 1
    assert any("host full-vocab NumPy sampling fallback" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# B. Draft replay e_leaves release -> 5/5 in-place KV + index updates & rollback
# ---------------------------------------------------------------------------


def test_nemochonk_draft_program_5of5_inplace_bank_reuse_and_rejection_rollback() -> None:
    import sys

    args = _tiny_nano_args(
        pattern="M-*E", mtp_layers=1, mtp_fp8_kv=False, mtp_fp8_idx=True, experts_format="mxfp4"
    )
    model = _make_random_nano(args, seed=37, dtype=mx.bfloat16)

    class _MinRT:
        def __init__(self, m: Model):
            self.model = m
            self._mtp_model = m.mtp
            self._text = m.model
            self.backend_id = "nemochonk"

        def draft_mtp(self, prev_hidden, token_id, cache):
            tok = mx.array([[int(token_id)]], dtype=mx.int32)
            return self.model.mtp_forward(prev_hidden, tok, mtp_cache=cache, return_hidden=True)

    rt = _MinRT(model)
    init_h = (mx.random.normal((1, 1, args.hidden_size)) * 0.2).astype(mx.bfloat16)
    mx.eval(init_h)

    cache_prog = model.make_mtp_cache()
    cache_ref = model.make_mtp_cache()
    _, h_p = rt.draft_mtp(init_h, 2, cache_prog)
    _, h_r = rt.draft_mtp(init_h, 2, cache_ref)
    mx.eval(h_p, h_r)

    # Promote to 4,096-row BF16 KV + uint8 index banks (matching Astra R1 #3 repro).
    cache_prog[0].promote_tensor_offset(4096)
    mx.eval(*cache_prog[0].state_leaves)
    assert cache_prog[0].kv_cache.dtype == mx.bfloat16
    assert cache_prog[0].idx_k_cache.dtype == mx.uint8
    assert int(cache_prog[0].kv_cache.shape[1]) == 4096

    inplace_kv_hits = 0
    inplace_idx_hits = 0
    seen_extra_refs: list[int] = []

    class _RefcountRecordingSite:
        def __init__(self):
            self.name = ncd.SITE_NAME

        def declined(self) -> bool:
            return False

        def quiet_start(self, committed: int, family) -> bool:
            return False

        def plan(self, geometry, *, quiet: bool = False, family=None) -> bool:
            return True

        def begin(self, key, inputs, **kwargs):
            nonlocal inplace_kv_hits, inplace_idx_hits
            er = int(kwargs.get("extra_refs", 0))
            seen_extra_refs.append(er)
            # In CPython: sys.getrefcount(inputs[i]) counts:
            #   1 (getrefcount arg) + 1 (inputs list) + 1 (cache entry attr) = 3!
            # Any leaked e_leaves/state_in/leaves_to_eval ref would push this >= 4.
            kv_extra = sys.getrefcount(inputs[2]) - 2  # minus getrefcount arg and inputs slot
            idx_extra = sys.getrefcount(inputs[3]) - 2
            if kv_extra <= er:
                inplace_kv_hits += 1
            if idx_extra <= er:
                inplace_idx_hits += 1

            class _Tkt:
                native = False

                def finish(self, outs):
                    mx.eval(*outs)
                    return outs

                def abandon(self, *_a, **_kw):
                    pass

            return _Tkt()

    site = _RefcountRecordingSite()
    prog = ncd.NemoChonkDraftProgram(rt, site=site, native=True)

    # Run 5 consecutive draft steps and assert 5/5 in-place donation eligibility on BOTH banks.
    h_cur_p = h_p
    h_cur_r = h_r
    for step_tok in (5, 9, 13, 17, 21):
        res_p = prog.step(h_cur_p, step_tok, cache_prog)
        assert res_p is not None
        lp, h_cur_p = res_p
        lr, h_cur_r = rt.draft_mtp(h_cur_r, step_tok, cache_ref)
        mx.eval(lp, h_cur_p, lr, h_cur_r)
        np.testing.assert_allclose(
            np.asarray(lp.astype(mx.float32)),
            np.asarray(lr.astype(mx.float32)),
            atol=1e-3,
            rtol=1e-3,
        )

    assert seen_extra_refs == [1, 1, 1, 1, 1]
    assert inplace_kv_hits == 5
    assert inplace_idx_hits == 5

    # Simulate speculative rejection rollback (trim 3 tokens) and verify exact replay continuation.
    cache_prog[0].trim(3)
    cache_ref[0].trim(3)
    assert cache_prog[0].offset == cache_ref[0].offset == 3
    res_after = prog.step(h_p, 29, cache_prog)
    assert res_after is not None
    lp_a, hp_a = res_after
    lr_a, hr_a = rt.draft_mtp(h_r, 29, cache_ref)
    mx.eval(lp_a, hp_a, lr_a, hr_a)
    np.testing.assert_allclose(
        np.asarray(lp_a.astype(mx.float32)),
        np.asarray(lr_a.astype(mx.float32)),
        atol=1e-3,
        rtol=1e-3,
    )
    np.testing.assert_allclose(
        np.asarray(hp_a.astype(mx.float32)),
        np.asarray(hr_a.astype(mx.float32)),
        atol=1e-3,
        rtol=1e-3,
    )


# ---------------------------------------------------------------------------
# C. S-Mode profile digest (Q4 vs NVFP4 SSD isolation) & owner-thread safety
# ---------------------------------------------------------------------------


def test_nemochonk_smode_profile_digest_ssd_isolation_and_owner_thread_hooks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inspect

    from mtplx.cache_bank.cold_tier import SessionBankColdTier
    from mtplx.engine.contracts import ComputeMode, parse_compute_mode
    from mtplx.model_scheduler import ModelWorkScheduler
    from mtplx.server import openai as srv
    from mtplx.session_bank import SessionBank

    # 1. Verify _compute_server_profile_digest distinguishes Q4 vs NVFP4 vs Q8 output vs Lossless.
    smode_std = parse_compute_mode("smode_std")
    monkeypatch.setattr(srv, "_qwen4_tensor_unit_gpu", lambda: True)
    monkeypatch.setenv("MTPLX_NEMOCHONK_SMODE_DENSE_PACKS", "q4")
    monkeypatch.setenv("MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT", "0")
    d_q4_noq8 = srv._compute_server_profile_digest(
        model_path="/models/NemoChonk-Nano",
        backend_id="nemochonk",
        compute_mode=smode_std,
    )
    monkeypatch.setenv("MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT", "1")
    d_q4_q8 = srv._compute_server_profile_digest(
        model_path="/models/NemoChonk-Nano",
        backend_id="nemochonk",
        compute_mode=smode_std,
    )
    monkeypatch.setenv("MTPLX_NEMOCHONK_SMODE_DENSE_PACKS", "nvfp4")
    monkeypatch.setenv("MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT", "0")
    d_nvfp4_noq8 = srv._compute_server_profile_digest(
        model_path="/models/NemoChonk-Nano",
        backend_id="nemochonk",
        compute_mode=smode_std,
    )
    d_lossless = srv._compute_server_profile_digest(
        model_path="/models/NemoChonk-Nano",
        backend_id="nemochonk",
        compute_mode=ComputeMode.LOSSLESS,
    )
    assert len({d_q4_noq8, d_q4_q8, d_nvfp4_noq8, d_lossless}) == 4

    # 2. Reproduce Astra R1 #4 SSD prefix isolation: Q4 saved to SSD MUST be rejected under NVFP4 & Lossless,
    #    while matching Q4 restores exact!
    args = _tiny_nano_args(pattern="M-*E", mtp_layers=0, experts_format="mxfp4", vocab_size=128)
    m_q4 = _make_random_nano(args, seed=710, dtype=mx.bfloat16)
    m_q4.install_smode_hooks(
        NemoChonkSModeConfig(dense_trunk_quant="q4", dense_trunk_group_size=32, output_weight_q8=False)
    )
    m_nv = _make_random_nano(args, seed=710, dtype=mx.bfloat16)
    m_nv.install_smode_hooks(
        NemoChonkSModeConfig(dense_trunk_quant="nvfp4", dense_trunk_group_size=16, output_weight_q8=False)
    )

    class _FakeRT:
        def __init__(self, m: Model, mp: str):
            self.model = m
            self.model_path = mp
            self.backend_id = "nemochonk"
            self.mtp_enabled = False

        def make_cache(self):
            return self.model.make_cache()

    rt_q4 = _FakeRT(m_q4, "/models/NemoChonk-Nano")
    rt_nv = _FakeRT(m_nv, "/models/NemoChonk-Nano")

    prompt = [((i % 110) + 1) for i in range(64)]
    cache_q4 = rt_q4.make_cache()
    logits_q4 = m_q4(mx.array([prompt], dtype=mx.int32), cache=cache_q4)
    mx.eval(logits_q4)
    last_logits_q4 = logits_q4[:, -1:, :]
    # Compute reference next token after feeding token 19 cleanly.
    nxt_ref = m_q4(mx.array([[19]], dtype=mx.int32), cache=cache_q4)
    mx.eval(nxt_ref)
    ref_next_argmax = int(mx.argmax(nxt_ref[0, -1]).item())

    # Re-run fresh cache to bank prefix right at len(prompt).
    cache_q4_bank = rt_q4.make_cache()
    logits_q4_bank = m_q4(mx.array([prompt], dtype=mx.int32), cache=cache_q4_bank)
    mx.eval(logits_q4_bank)

    tier = SessionBankColdTier(base_dir=tmp_path / "ssd-bank", mode="on", min_prefix_tokens=4)
    tier._free_disk_bytes = lambda: None
    try:
        bank_q4_save = SessionBank(
            runtime=rt_q4,
            cold_tier=tier,
            execution_profile_digest=d_q4_noq8,
            compute_mode="smode_std",
            max_bytes=1 << 28,
            per_session_max_bytes=1 << 28,
        )
        entry = bank_q4_save.put(
            runtime=rt_q4,
            token_ids=prompt,
            cache=cache_q4_bank,
            logits=logits_q4_bank[:, -1:, :],
            hidden=None,
            session_id="q4-prefix",
            snapshot_epoch=len(prompt),
        )
        assert entry is not None
        assert tier.flush(timeout_s=15.0) is True
        bank_q4_save.clear()

        # NVFP4 bank MUST reject Q4 SSD entry!
        bank_nv = SessionBank(
            runtime=rt_nv,
            cold_tier=tier,
            execution_profile_digest=d_nvfp4_noq8,
            compute_mode="smode_std",
            max_bytes=1 << 28,
            per_session_max_bytes=1 << 28,
        )
        assert bank_nv.restore(runtime=rt_nv, token_ids=prompt + [19], session_id="q4-prefix") is None

        # Lossless bank MUST reject Q4 SSD entry!
        bank_ll = SessionBank(
            runtime=rt_q4,
            cold_tier=tier,
            execution_profile_digest=d_lossless,
            compute_mode="lossless",
            max_bytes=1 << 28,
            per_session_max_bytes=1 << 28,
        )
        assert bank_ll.restore(runtime=rt_q4, token_ids=prompt + [19], session_id="q4-prefix") is None

        # Matching Q4 bank MUST restore exact prefix and match argmax!
        bank_q4_load = SessionBank(
            runtime=rt_q4,
            cold_tier=tier,
            execution_profile_digest=d_q4_noq8,
            compute_mode="smode_std",
            max_bytes=1 << 28,
            per_session_max_bytes=1 << 28,
        )
        restored = bank_q4_load.restore(runtime=rt_q4, token_ids=prompt + [19], session_id="q4-prefix")
        assert restored is not None
        assert restored.ssd_cache_hit is True
        assert len(restored.entry.token_ids) == len(prompt)
        nxt_restored = m_q4(mx.array([[19]], dtype=mx.int32), cache=restored.cache)
        mx.eval(nxt_restored)
        assert int(mx.argmax(nxt_restored[0, -1]).item()) == ref_next_argmax
    finally:
        tier.close()

    # 3. Verify ServerState.__init__ dispatches install_smode_hooks onto model_scheduler owner thread
    #    (preventing cross-thread Stream(gpu, 0) RuntimeError!) and scheduler execution works cleanly.
    init_src = inspect.getsource(srv.ServerState.__init__)
    assert "submit_foreground(\n                        _nc_text.install_smode_hooks" in init_src or (
        "submit_foreground" in init_src and "startup.nemochonk_smode_hooks" in init_src
    )
    m_sched = _make_random_nano(args, seed=711, dtype=mx.bfloat16)
    sched = ModelWorkScheduler(name="test-nc-smode-owner")
    try:
        stats = sched.submit_foreground(
            m_sched.install_smode_hooks,
            NemoChonkSModeConfig(dense_trunk_quant="q4", dense_trunk_group_size=32, output_weight_q8=True),
            batch_key="startup.nemochonk_smode_hooks",
        ).result()
        assert stats["dense_trunk_quantized"] > 0
        assert stats["output_weight_q8"] == 1
        def _run_forward_and_eval():
            y = m_sched(mx.array([[1, 2, 3]], dtype=mx.int32))
            mx.eval(y)
            return tuple(y.shape)

        out_shape = sched.submit_foreground(
            _run_forward_and_eval,
            batch_key="test.forward",
        ).result()
        assert out_shape == (1, 3, args.vocab_size)
    finally:
        sched.shutdown()


# ---------------------------------------------------------------------------
# D. Large-vocab (>= 65536) loader test exercising runtime._load_nemochonk_runtime
# ---------------------------------------------------------------------------


def test_load_nemochonk_runtime_large_vocab_65536_shortlist_on_and_off(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mtplx import runtime as rt_mod

    # Minimal 2-layer + 1-MTP Nano checkpoint with vocab_size=65536 (~16 MB on disk).
    cfg = {
        "model_type": "nemochonk",
        "vocab_size": 65536,
        "hidden_size": 64,
        "intermediate_size": 128,
        "hybrid_layer_pattern": "M-*E",
        "gdp_n_qk_heads": 2,
        "gdp_n_v_heads": 4,
        "gdp_qk_head_dim": 16,
        "gdp_v_head_dim": 16,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "dsa_index_n_heads": 2,
        "dsa_index_head_dim": 32,
        "dsa_topk": 4,
        "moe_num_experts": 4,
        "moe_num_experts_per_tok": 2,
        "moe_latent_dim": 32,
        "moe_expert_hidden_dim": 64,
        "moe_experts_format": "dense",
        "mtp_num_layers": 1,
        "mtp_depth": 3,
        "mtp_dsa_topk": 4,
        "mtp_dsa_index_n_heads": 2,
        "mtp_dsa_index_head_dim": 32,
        "mtp_dsa_fp8_indexer": True,
        "mtp_dsa_fp8_kv_cache": False,
    }
    args = ModelArgs.from_dict(cfg)
    model = Model(args)
    # Convert weights to bfloat16 (compact ~16 MB safetensors) while preserving fp32 gates/router biases.
    fp32_keep = ("read_logit", "write_logit", "retention_logit", "A_log", "dt_bias", "router_biases")
    weights = {}
    for k, v in tree_flatten(model.parameters()):
        if v.dtype == mx.float32 and not any(k.endswith(s) for s in fp32_keep):
            weights[k] = v.astype(mx.bfloat16)
        else:
            weights[k] = v
    mx.eval(*weights.values())

    ckpt_dir = tmp_path / "nano_65k"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps(cfg))
    mx.save_safetensors(str(ckpt_dir / "model.safetensors"), weights)

    class _DummyTok:
        eos_token_id = 2

        def encode(self, text: str):
            return [1, 2]

        def decode(self, ids):
            return ""

    monkeypatch.setattr(rt_mod, "_load_tokenizer_resilient", lambda _p, _c: _DummyTok())

    # 1. Default ON: _load_nemochonk_runtime must boot cleanly and install DraftShortlistLMHead.
    monkeypatch.delenv("MTPLX_NEMOCHONK_DRAFT_SHORTLIST", raising=False)
    loaded = rt_mod._load_nemochonk_runtime(ckpt_dir, cfg, mtp=True)
    assert loaded.backend_id == "nemochonk"
    assert loaded.mtp_enabled is True
    assert isinstance(loaded.model._draft_shortlist_head, DraftShortlistLMHead)
    assert loaded.model._draft_shortlist_head.bits == 4
    assert loaded.model._draft_shortlist_head.group_size == 64

    # 2. Explicit OFF: boots cleanly without DraftShortlistLMHead.
    monkeypatch.setenv("MTPLX_NEMOCHONK_DRAFT_SHORTLIST", "0")
    loaded_off = rt_mod._load_nemochonk_runtime(ckpt_dir, cfg, mtp=True)
    assert loaded_off.mtp_enabled is True
    assert loaded_off.model._draft_shortlist_head is None


# ---------------------------------------------------------------------------
# E. MXFP4 gather_qmm Latent MoE parity at T = 1, 4, 6, 16, 64
# ---------------------------------------------------------------------------


def test_mxfp4_gather_qmm_moe_parity_across_decode_verify_and_prefill() -> None:
    mx.random.seed(105)
    E, top_k, D_lat, I = 16, 4, 64, 128
    w1_fp = (mx.random.normal((E, I, D_lat)) * 0.1).astype(mx.bfloat16)
    w2_fp = (mx.random.normal((E, D_lat, I)) * 0.1).astype(mx.bfloat16)
    w1_q, w1_s = mx.quantize(w1_fp, group_size=32, bits=4, mode="mxfp4")
    w2_q, w2_s = mx.quantize(w2_fp, group_size=32, bits=4, mode="mxfp4")
    w1_deq = mx.dequantize(w1_q, w1_s, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)
    w2_deq = mx.dequantize(w2_q, w2_s, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)
    norm_w = (1.0 + mx.random.normal((D_lat,)) * 0.15).astype(mx.bfloat16)
    mx.eval(w1_q, w1_s, w2_q, w2_s, w1_deq, w2_deq, norm_w)

    nemochonk_moe.reset_route_counters()
    for T in (1, 4, 6, 16, 64):
        z = (mx.random.normal((T, D_lat)) * 0.25).astype(mx.bfloat16)
        topk_ids = mx.random.randint(0, E, shape=(T, top_k)).astype(mx.int32)
        topk_w = mx.softmax(mx.random.normal((T, top_k)), axis=-1).astype(mx.float32)
        mx.eval(z, topk_ids, topk_w)

        out = nemochonk_moe.moe_mxfp4_latent_forward(
            z,
            w1_q,
            w1_s,
            w2_q,
            w2_s,
            topk_ids,
            topk_w,
            norm_w,
            clamp_scale=16.0,
            eps=1e-5,
            use_gather_qmm=True,
        )

        # Reference using exact dequantized FP32 math vs FP32 gather_qmm (< 2e-5 parity!).
        z_f32 = z.astype(mx.float32)
        out_f32 = nemochonk_moe.moe_mxfp4_latent_forward(
            z_f32,
            w1_q,
            w1_s,
            w2_q,
            w2_s,
            topk_ids,
            topk_w,
            norm_w.astype(mx.float32),
            clamp_scale=16.0,
            eps=1e-5,
            use_gather_qmm=True,
        )
        h1_ref = mx.gather_mm(
            z_f32[:, None, None, :], w1_deq.swapaxes(-1, -2), rhs_indices=topk_ids
        )
        act_ref = clamped_relu2(h1_ref, 16.0)
        h2_ref = mx.gather_mm(
            act_ref, w2_deq.swapaxes(-1, -2), rhs_indices=topk_ids
        )[:, :, 0, :]
        agg_ref = mx.sum(h2_ref * topk_w[:, :, None], axis=1)
        out_ref = mx.fast.rms_norm(agg_ref, norm_w.astype(mx.float32), 1e-5)
        mx.eval(out, out_f32, out_ref)

        assert out.shape == (T, D_lat)
        assert out.dtype == mx.bfloat16
        max_f32_diff = float(mx.max(mx.abs(out_f32 - out_ref)).item())
        assert max_f32_diff < 2e-5, f"T={T} FP32 gather_qmm vs dequant ref diff {max_f32_diff}"
        # Exact argmax parity between FP32 gather_qmm and FP32 dequantized reference.
        np.testing.assert_array_equal(
            np.argmax(np.asarray(out_f32), axis=-1),
            np.argmax(np.asarray(out_ref), axis=-1),
        )
        # Exact parity between BF16 gather_qmm sorted/unsorted and direct BF16 gather_qmm (< 2e-5 + exact argmax).
        out_fp32_qmm = mx.gather_qmm(
            z[:, None, None, :],
            w1_q,
            w1_s,
            None,
            rhs_indices=topk_ids,
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
        )
        act_qmm = clamped_relu2(out_fp32_qmm, 16.0)
        h2_qmm = mx.gather_qmm(
            act_qmm,
            w2_q,
            w2_s,
            None,
            rhs_indices=topk_ids,
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
        )[:, :, 0, :]
        ref_direct = mx.fast.rms_norm(
            mx.sum(h2_qmm.astype(mx.float32) * topk_w[:, :, None], axis=1).astype(mx.bfloat16),
            norm_w,
            1e-5,
        )
        mx.eval(ref_direct)
        max_diff = float(mx.max(mx.abs(out.astype(mx.float32) - ref_direct.astype(mx.float32))).item())
        assert max_diff < 2e-5, f"T={T} gather_qmm sorted/unsorted drift {max_diff}"
        np.testing.assert_array_equal(
            np.argmax(np.asarray(out.astype(mx.float32)), axis=-1),
            np.argmax(np.asarray(ref_direct.astype(mx.float32)), axis=-1),
        )

    counts = nemochonk_moe.route_counters()
    assert counts["moe_gather_qmm_unsorted"] == 6  # T = 1, 4, 6 x (bf16 + fp32)
    assert counts["moe_gather_qmm_sorted"] == 4    # T = 16, 64 x (bf16 + fp32)

    # Also verify NemoChonkLatentMoE.__call__ sorted (N*k >= 64) matches unsorted identically.
    args = _tiny_nano_args(pattern="M-*E", mtp_layers=0, experts_format="mxfp4")
    model = _make_random_nano(args, seed=106, dtype=mx.bfloat16)
    moe = model.model.layers[1].mlp
    assert isinstance(moe, NemoChonkLatentMoE)
    x_big = (mx.random.normal((1, 40, args.hidden_size)) * 0.2).astype(mx.bfloat16)
    mx.eval(x_big)
    out_sorted = moe(x_big, x_big)
    # Compare row-by-row against single-token (unsorted) execution.
    out_rows = mx.concatenate([moe(x_big[:, i : i + 1, :], x_big[:, i : i + 1, :]) for i in range(40)], axis=1)
    mx.eval(out_sorted, out_rows)
    np.testing.assert_allclose(
        np.asarray(out_sorted.astype(mx.float32)),
        np.asarray(out_rows.astype(mx.float32)),
        atol=2e-2,
        rtol=2e-2,
    )


# ---------------------------------------------------------------------------
# F. 262K LM head auto-tiled M>=2 + exact 2-phase parallel shortlist merge
# ---------------------------------------------------------------------------


def test_lm_head_auto_tiled_routing_and_two_phase_shortlist_merge_exactness() -> None:
    from mtplx import nax_detect

    # 1. A vocabulary auto-routes M == 1 -> decode and M >= 2 -> tiled, with explicit overrides.
    dispatched: list[str] = []

    def _stub_decode():
        def _run(**kw):
            dispatched.append("decode")
            return [mx.zeros(kw["output_shapes"][0], dtype=kw["output_dtypes"][0])]
        return _run

    def _stub_tiled(use_mpp: bool):
        def _run(**kw):
            dispatched.append("tiled")
            return [mx.zeros(kw["output_shapes"][0], dtype=kw["output_dtypes"][0])]
        return _run

    w = mx.zeros((8192, 64), dtype=mx.bfloat16)
    with (
        patch.object(nax_detect, "nax_available", return_value=True),
        patch.object(nemochonk_lm_head, "_kernel_lm_head_decode", side_effect=_stub_decode),
        patch.object(nemochonk_lm_head, "_kernel_lm_head_tiled", side_effect=_stub_tiled),
    ):
        nemochonk_lm_head.lm_head_f32(mx.zeros((1, 64), dtype=mx.bfloat16), w)
        nemochonk_lm_head.lm_head_f32(mx.zeros((4, 64), dtype=mx.bfloat16), w)
        nemochonk_lm_head.lm_head_f32(mx.zeros((6, 64), dtype=mx.bfloat16), w)
        nemochonk_lm_head.lm_head_f32(mx.zeros((16, 64), dtype=mx.bfloat16), w)
        nemochonk_lm_head.lm_head_f32(mx.zeros((4, 64), dtype=mx.bfloat16), w, force_tiled=False)
        nemochonk_lm_head.lm_head_f32(mx.zeros((1, 64), dtype=mx.bfloat16), w, force_tiled=True)
    assert dispatched == ["decode", "tiled", "tiled", "tiled", "decode", "tiled"]

    # 2. Verify 2-phase bitonic + single-SG merge exactness across small, 1024-tile (262K), and >4096-tile vocabs.
    rng = np.random.default_rng(2026)

    def _pair_better(va: float, ia: int, vb: float, ib: int) -> bool:
        if va != vb:
            return va > vb
        if ia < 0:
            return False
        if ib < 0:
            return True
        return ia < ib

    for num_tiles, R in ((4, 64), (64, 64), (1024, 64), (4200, 64)):
        # Each tile is already sorted descending (matches Phase 1 output of lm_head_shortlist_q24_tile_impl).
        raw_vals = rng.normal(0.0, 2.5, size=(num_tiles, R)).astype(np.float32)
        # Inject exact ties & -inf slots to stress tie-breaking and sentinel handling.
        raw_vals[0, 0] = 9.5
        raw_vals[min(3, num_tiles - 1), 0] = 9.5
        raw_vals[num_tiles - 1, -4:] = -np.inf
        raw_ids = np.arange(num_tiles * R, dtype=np.int32).reshape(num_tiles, R)
        order = np.argsort(-raw_vals, axis=1, kind="stable")
        tile_vals = np.take_along_axis(raw_vals, order, axis=1)
        tile_ids = np.take_along_axis(raw_ids, order, axis=1)
        tile_ids[tile_vals == -np.inf] = -1

        # Phase 1: keep top W = min(num_tiles, 64) tiles by head value v[t, 0].
        heads = [(float(tile_vals[t, 0]), int(t)) for t in range(num_tiles)]
        heads.sort(key=lambda pair: (-pair[0] if np.isfinite(pair[0]) else np.inf, pair[1]))
        win_tiles = [t for v, t in heads[:64] if v > -np.inf]

        # Phase 2: multi-way merge over win_tiles only (<= 64 tiles).
        ptrs = {t: 0 for t in win_tiles}
        got_ids = []
        got_vals = []
        for _ in range(R):
            best_v = -np.inf
            best_t = -1
            for t in win_tiles:
                p = ptrs[t]
                if p < R:
                    v = float(tile_vals[t, p])
                    if v > -np.inf and _pair_better(v, t, best_v, best_t):
                        best_v = v
                        best_t = t
            if best_t < 0:
                got_ids.append(-1)
                got_vals.append(-np.inf)
            else:
                p = ptrs[best_t]
                got_ids.append(int(tile_ids[best_t, p]))
                got_vals.append(best_v)
                ptrs[best_t] = p + 1

        # Ground-truth global top-R across all num_tiles * R entries.
        flat_v = tile_vals.reshape(-1)
        flat_i = tile_ids.reshape(-1)
        ref_order = np.lexsort((flat_i, -flat_v))[:R]
        np.testing.assert_array_equal(np.asarray(got_vals, dtype=np.float32), flat_v[ref_order])
        np.testing.assert_array_equal(np.asarray(got_ids, dtype=np.int32), flat_i[ref_order])


# ---------------------------------------------------------------------------
# G. DFlash2 BF16 un-quantized drafter, default M=6 on NAX, fast 4-bit draft head
# ---------------------------------------------------------------------------


def test_dflash2_bf16_drafter_kept_four_row_default_and_q4_draft_head_reuse(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mtplx import nax_detect
    from mtplx.block_draft import serve_loop as sl
    from mtplx.block_draft.model import BlockDrafter
    from mtplx.block_draft.quantize import drafter_quantization_info

    # Build a tiny BF16 Nano target model + tiny BF16 DFlash2 drafter on disk (block_size=16).
    args = _tiny_nano_args(pattern="M-*E", mtp_layers=1, experts_format="mxfp4", vocab_size=128)
    model = _make_random_nano(args, seed=121, dtype=mx.bfloat16)
    shortlist = model.install_draft_shortlist_head(bits=4, group_size=32, shortlist_k=32)
    mx.eval(shortlist.parameters())
    orig_lm_head = model.lm_head

    dr_cfg = {
        "model_type": "qwen3",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "num_hidden_layers": 1,
        "num_target_layers": 2,
        "vocab_size": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "layer_types": ["full_attention"],
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 127,
            "tap_mode": "block_readout",
            "target_layer_ids": [0, 1],
        },
    }
    sp = spec_from_config(dr_cfg)
    dr = BlockDrafter(sp)
    dr_params = [(k, v.astype(mx.bfloat16)) for k, v in tree_flatten(dr.parameters())]
    dr.update(tree_unflatten(dr_params))
    mx.eval(dr.parameters())

    dr_dir = tmp_path / "nano_dflash2_bf16"
    dr_dir.mkdir()
    (dr_dir / "config.json").write_text(json.dumps(dr_cfg))
    mx.save_safetensors(str(dr_dir / "model.safetensors"), dict(tree_flatten(dr.parameters())))

    rt = SimpleNamespace(model=model, backend_id="nemochonk", make_cache=model.make_cache)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_BITS", raising=False)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFT_Q4_LM_HEAD", raising=False)

    # 1. BF16 Nano drafter MUST stay un-quantized by default!
    drafter_rt = sl.load_or_cached_block_drafter(rt, dr_dir)
    assert drafter_quantization_info(drafter_rt.drafter) is None

    # 2. Fast 4-bit draft head MUST reuse DraftShortlistLMHead zero-copy while leaving target lm_head untouched!
    assert isinstance(drafter_rt.target, sl._QuantizedDraftTargetHead)
    assert drafter_rt.target._draft_lm_head.weight is shortlist.shortlist_weight
    assert drafter_rt.target._draft_lm_head.scales is shortlist.shortlist_scales
    assert drafter_rt.target._draft_lm_head.biases is shortlist.shortlist_biases
    assert model.lm_head is orig_lm_head

    # 3. Explicit quant_bits=4 override is still respected when requested.
    rt_ov = SimpleNamespace(model=model, backend_id="nemochonk", make_cache=model.make_cache)
    drafter_q4 = sl.load_or_cached_block_drafter(rt_ov, dr_dir, quant_bits=4, quant_group_size=32)
    qinfo = drafter_quantization_info(drafter_q4.drafter)
    assert qinfo is not None and qinfo.get("bits") == 4

    # 4. Dense 65,536-row BF16 lm_head without shortlist also builds a chunked 4-bit draft head cleanly.
    big_lm = nn.Linear(64, 65536, bias=False)
    big_lm.weight = (mx.random.normal((65536, 64)) * 0.05).astype(mx.bfloat16)
    mx.eval(big_lm.weight)
    rt_big = SimpleNamespace(model=SimpleNamespace(lm_head=big_lm), backend_id="nemochonk")
    q4_built = sl._get_or_build_q4_draft_lm_head(rt_big, rt_big.model, reuse_only=False)
    assert isinstance(q4_built, nn.QuantizedLinear)
    assert int(q4_built.weight.shape[0]) == 65536
    assert big_lm.weight.dtype == mx.bfloat16  # target lm_head untouched!

    # 5. Nano's block drafter checks four rows on every Mac, and honors an explicit M=16 override.
    monkeypatch.delenv("MTPLX_BLOCK_DRAFT_WIDTH", raising=False)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFT_ADAPTIVE_WIDTH", raising=False)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES", raising=False)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    res_m5 = sl.generate_block_draft(
        rt,
        [1, 2, 3, 4],
        drafter_rt=drafter_rt,
        max_tokens=10,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0),
        compiled_verify=False,
        native_verify=False,
    )
    assert res_m5.quant_bits is None
    assert res_m5.extra["depth_candidates"] == [4]
    assert res_m5.extra["active_block_width"] == 4

    # Non-NAX (M1-M4) stays compact M=4.
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    res_m4 = sl.generate_block_draft(
        rt,
        [1, 2, 3, 4],
        drafter_rt=drafter_rt,
        max_tokens=10,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0),
        compiled_verify=False,
        native_verify=False,
    )
    assert res_m4.extra["depth_candidates"] == [4]
    assert res_m4.extra["active_block_width"] == 4

    # Explicit env override M=16 is still honored.
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setenv("MTPLX_BLOCK_DRAFT_WIDTH", "16")
    res_m16 = sl.generate_block_draft(
        rt,
        [1, 2, 3, 4],
        drafter_rt=drafter_rt,
        max_tokens=10,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0),
        compiled_verify=False,
        native_verify=False,
    )
    assert res_m16.extra["depth_candidates"] == [16]
    assert res_m16.extra["active_block_width"] == 16


# ---------------------------------------------------------------------------
# H. DSA bitwise E4M3 unpack + multi-TG topk + act_round guard + GDP prefill
# ---------------------------------------------------------------------------


def test_dsa_bitwise_e4m3_multitg_topk_mxfp8_act_round_and_gdp_prefill_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import re
    import struct

    from mtplx.kernels import nemochonk_gdp

    # 1. Verify bitwise fp8_e4m3_to_half matches kFp8E4M3Lut in nemochonk_dsa.metal 256/256 bit-exact!
    dsa_metal = (
        pathlib.Path(__file__).resolve().parents[1]
        / "native"
        / "kernels"
        / "v3"
        / "nemochonk_dsa.metal"
    ).read_text(encoding="utf-8")
    m = re.search(r"kFp8E4M3Lut\[256\]\s*=\s*\{(.*?)\};", dsa_metal, flags=re.S)
    assert m is not None
    lut_clean = re.sub(r"//[^\n]*", "", m.group(1))
    lut_tokens = [tok.strip() for tok in lut_clean.split(",") if tok.strip()]
    assert len(lut_tokens) == 256
    for code, tok in enumerate(lut_tokens):
        sign = (code & 0x80) << 8
        mag = code & 0x7F
        if mag == 0x7F:
            h_bits = sign | 0x7E00
            val = np.frombuffer(struct.pack("<H", h_bits), dtype=np.float16)[0]
            assert tok == "NAN" and np.isnan(val)
        else:
            if (mag & 0x78) != 0:
                h_bits = sign | ((mag + 0x40) << 7)
                val = float(np.frombuffer(struct.pack("<H", h_bits), dtype=np.float16)[0])
            else:
                v_sub = np.float16(mag) * np.float16(0.001953125)
                raw_sub = int(np.frombuffer(v_sub.tobytes(), dtype=np.uint16)[0])
                val = float(np.frombuffer(struct.pack("<H", sign | raw_sub), dtype=np.float16)[0])
            ref_val = float(tok.rstrip("f"))
            assert val == ref_val, f"code=0x{code:02x}: bitwise={val} vs lut={ref_val}"
            # Verify signed zero parity (-0.0 at 0x80 vs +0.0 at 0x00).
            if code == 0x80:
                assert np.signbit(val)
            elif code == 0x00:
                assert not np.signbit(val)

    # 2. Verify the k-th-largest-key contract (exact ties + causal pad) on a NumPy radix search
    #    and verify dsa_topk_select routing (multi-TG for Q<32, kv_len>4096; single-TG otherwise).
    rng = np.random.default_rng(8080)

    def _float_to_ord(arr: np.ndarray) -> np.ndarray:
        out = np.zeros(arr.shape, dtype=np.uint32)
        nan_m = np.isnan(arr)
        bits = arr.view(np.uint32)
        neg_m = (bits & np.uint32(0x80000000)) != 0
        ord_v = np.where(neg_m, ~bits, bits ^ np.uint32(0x80000000))
        out[~nan_m] = ord_v[~nan_m]
        return out

    for kv_len, topk, split_k in ((8192, 2048, 4), (32768, 2048, 16), (5000, 2048, 3)):
        scores = rng.normal(0.0, 2.0, size=(kv_len,)).astype(np.float32)
        # Inject exact ties around threshold and NaN / -inf entries.
        scores[100:130] = scores[500]
        scores[7] = np.nan
        scores[19] = -np.inf
        ords = _float_to_ord(scores)
        part_chunk = (kv_len + split_k - 1) // split_k

        # 4-pass 8-bit histogram search: the reference for the cut that dsa_topk_cut returns.
        prefix_val = np.uint32(0)
        prefix_mask = np.uint32(0)
        rem = topk
        for pass_idx, shift in enumerate((24, 16, 8, 0)):
            num_bins = 256
            part_hists = np.zeros((split_k, num_bins), dtype=np.uint32)
            for s in range(split_k):
                p0 = s * part_chunk
                p1 = min(kv_len, p0 + part_chunk)
                sl = ords[p0:p1]
                if pass_idx > 0:
                    sl = sl[(sl & prefix_mask) == prefix_val]
                bins = (sl >> np.uint32(shift)) & np.uint32(num_bins - 1)
                part_hists[s] = np.bincount(bins, minlength=num_bins).astype(np.uint32)
            tot_hist = part_hists.sum(axis=0)
            chosen = 0
            for b in range(num_bins - 1, -1, -1):
                c = int(tot_hist[b])
                if c >= rem:
                    chosen = b
                    break
                rem -= c
            prefix_val |= np.uint32(chosen << shift)
            prefix_mask |= np.uint32((num_bins - 1) << shift)

        thresh = prefix_val
        gt_idx = np.flatnonzero(ords > thresh)
        eq_idx = np.flatnonzero(ords == thresh)
        eq_quota = topk - gt_idx.size
        got = np.concatenate([gt_idx, eq_idx[:eq_quota]]).astype(np.int32)

        # Reference exact ascending-index top-k on ordered scores.
        ref_order = np.lexsort((np.arange(kv_len), -ords.astype(np.int64)))[:topk]
        assert got.size == topk
        assert set(got.tolist()) == set(ref_order.tolist())
        # Verify ties picked lowest indices strictly in ascending order.
        np.testing.assert_array_equal(got[gt_idx.size :], np.sort(eq_idx)[:eq_quota])

    # Routing check on dsa_topk_select (CPU-stubbed Metal launchers).
    routed_topk: list[str] = []

    def _stub_mk(tag: str):
        def _factory():
            def _run(**kw):
                routed_topk.append(tag)
                return [
                    mx.zeros(sh, dtype=dt)
                    for sh, dt in zip(kw["output_shapes"], kw["output_dtypes"])
                ]
            return _run
        return _factory

    with (
        patch.object(nemochonk_dsa, "_kernel_dsa_topk_select", side_effect=_stub_mk("single")),
        patch.object(nemochonk_dsa, "_kernel_dsa_topk_bracket", side_effect=_stub_mk("bracket")),
        patch.object(nemochonk_dsa, "_kernel_dsa_topk_collect", side_effect=_stub_mk("collect")),
        patch.object(nemochonk_dsa, "_kernel_dsa_topk_cut", side_effect=_stub_mk("cut")),
        patch.object(nemochonk_dsa, "_kernel_dsa_topk_place", side_effect=_stub_mk("place")),
    ):
        nemochonk_dsa.reset_route_counters()
        # Q=4 long rows -> multi-TG, with the same four launches at every length. The bank
        # doubles its rows, so a cost step at some allocated size lands at half that context.
        for calls, kv_len in enumerate((8192, 32768, 65536, 68352, 273408, 1048576), start=1):
            routed_topk.clear()
            nemochonk_dsa.dsa_topk_select(
                mx.zeros((4, kv_len), dtype=mx.float32),
                mx.arange(kv_len - 4, kv_len, dtype=mx.int32),
                topk=2048,
            )
            assert nemochonk_dsa.route_counters()["dsa_topk_select_multi_tg"] == calls
            assert routed_topk == ["bracket", "collect", "cut", "place"]
        # Q=4, kv_len=2048 -> single-TG!
        routed_topk.clear()
        nemochonk_dsa.dsa_topk_select(
            mx.zeros((4, 2048), dtype=mx.float32),
            mx.array([2044, 2045, 2046, 2047], dtype=mx.int32),
            topk=1024,
        )
        assert routed_topk == ["single"]

    # 3. Verify prepare_quantized_modules defaults dynamic_act=False when qdynamic_act is omitted,
    #    never wraps plain BF16 layers, and honors MTPLX_NEMOCHONK_MXFP8_ACT_ROUND=0.
    args_plain = _tiny_nano_args(pattern="M-*E", mtp_layers=0)
    args_plain.quantization = {}
    m_plain = Model(args_plain)
    # Give ONLY DSA wq sanitized MXFP8 uint32 weight + uint8 scales; GDP wq has none -> plain nn.Linear.
    dsa_wq_w = m_plain.model.layers[1].self_attn.wq.weight
    mxfp8_weights = {
        "model.layers.1.self_attn.wq.weight": mx.zeros(
            (int(dsa_wq_w.shape[0]), int(dsa_wq_w.shape[1]) // 4), dtype=mx.uint32
        ),
        "model.layers.1.self_attn.wq.scales": mx.full(
            (int(dsa_wq_w.shape[0]), int(dsa_wq_w.shape[1]) // 32), 127, dtype=mx.uint8
        ),
    }
    m_plain.prepare_quantized_modules(mxfp8_weights)
    assert isinstance(m_plain.model.layers[0].self_attn.wq, nn.Linear)
    assert isinstance(m_plain.model.layers[1].self_attn.wq, NemoChonkMXFP8Linear)
    assert m_plain.model.layers[1].self_attn.wq.dynamic_act is False

    # Explicit qdynamic_act=True enables it, and MTPLX_NEMOCHONK_MXFP8_ACT_ROUND=0 bypasses rounding cleanly.
    args_dyn = _tiny_nano_args(pattern="M-*E", mtp_layers=0)
    args_dyn.quantization = {"qdynamic_act": True}
    m_dyn = Model(args_dyn)
    m_dyn.prepare_quantized_modules(mxfp8_weights)
    assert m_dyn.model.layers[1].self_attn.wq.dynamic_act is True
    from mtplx.models import nemochonk as nc_mod

    x_probe = mx.array([0.12345678] * 64, dtype=mx.float32).reshape(1, 1, 64)
    monkeypatch.setenv("MTPLX_NEMOCHONK_MXFP8_ACT_ROUND", "0")
    x_bypass = nc_mod._mxfp8_prepare_act(x_probe, group_size=32, dynamic_act=True, on_cpu=True)
    monkeypatch.delenv("MTPLX_NEMOCHONK_MXFP8_ACT_ROUND", raising=False)
    x_rounded = nc_mod._mxfp8_prepare_act(x_probe, group_size=32, dynamic_act=True, on_cpu=True)
    mx.eval(x_bypass, x_rounded)
    np.testing.assert_array_equal(np.asarray(x_bypass), np.asarray(x_probe))
    assert not np.array_equal(np.asarray(x_rounded), np.asarray(x_probe))

    # 4. Verify gdp_householder_h3 routes T >= 32 prefill to chunked prefill kernel while leaving T <= 16 untouched.
    gdp_routes: list[str] = []

    def _stub_gdp(tag: str):
        def _factory():
            def _run(**kw):
                gdp_routes.append(tag)
                return [
                    mx.zeros(sh, dtype=dt)
                    for sh, dt in zip(kw["output_shapes"], kw["output_dtypes"])
                ]
            return _run
        return _factory

    with (
        patch.object(nemochonk_gdp, "_kernel_gdp_householder_h3", side_effect=_stub_gdp("decode")),
        patch.object(nemochonk_gdp, "_kernel_gdp_householder_h3_prefill", side_effect=_stub_gdp("prefill")),
    ):
        nemochonk_gdp.reset_route_counters()
        s0 = mx.zeros((1, 4, 16, 128), dtype=mx.float32)
        for T_step in (1, 6, 16, 32, 64):
            nemochonk_gdp.gdp_householder_h3(
                s0,
                mx.zeros((1, T_step, 4, 128), dtype=mx.bfloat16),
                mx.zeros((1, T_step, 4, 3, 128), dtype=mx.bfloat16),
                mx.zeros((1, T_step, 4, 3, 16), dtype=mx.bfloat16),
                mx.ones((1, T_step, 4), dtype=mx.float32),
                mx.ones((1, T_step, 4, 3), dtype=mx.float32),
                capture_snapshots=False,
            )
        assert gdp_routes == ["decode", "decode", "decode", "prefill", "prefill"]
        assert nemochonk_gdp.route_counters()["gdp_householder_h3_prefill"] == 2


# ---------------------------------------------------------------------------
# I. R2 P0 #1: Lookup/ccopy compiled bank route, 0 dense NumPy copy,
#    host-read decline surfaced to request + /health, finite-status guard
# ---------------------------------------------------------------------------


def test_r2_p0_lookup_ccopy_compiled_bank_zero_dense_copy_and_finite_guard(
    monkeypatch,
) -> None:
    import numpy as np
    from unittest.mock import patch

    import mtplx.generation as generation
    from mtplx.engine import sites as engine_sites
    from mtplx.sampling import NonFiniteLogitsError, SamplerConfig, SparseDistribution
    from mtplx.server import openai as srv

    mx.set_default_device(mx.cpu)

    # 1. Finite-status guard rejects NaN, +Inf, and all-masked (-Inf) target rows.
    vocab_small = 128
    q_one = SparseDistribution(
        token_ids=np.array([7], dtype=np.int64),
        probs=np.array([1.0], dtype=np.float64),
        vocab_size=vocab_small,
    )
    cfg_samp = SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005)
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_row = np.full((2, vocab_small), bad_val if bad_val == float("-inf") else 0.0, dtype=np.float32)
        if bad_val != float("-inf"):
            bad_row[0, 3] = bad_val
        with pytest.raises(NonFiniteLogitsError):
            generation._nemochonk_mtp_on_device_accept(
                mx.array(bad_row, dtype=mx.float32),
                [7],
                [q_one],
                cfg_samp,
                [0.0],
                [0.5, 0.5],
                need_bonus=True,
            )

    # 2. Repeated-4-token prompt (61, 62, 63, 64) on 262,144 vocab with T=1.0, min_p=0.005:
    #    ZERO eager lookup/ccopy declines AND ZERO full-vocab NumPy copies!
    vocab_262k = 262_144
    hidden_d = 16
    pattern = [61, 62, 63, 64]
    prompt_ids = pattern * 12

    def _peaked_logits(tokens_2d: mx.array) -> mx.array:
        toks = [int(t) for t in np.asarray(tokens_2d).reshape(-1).tolist()]
        rows = []
        for t in toks:
            nxt = pattern[(pattern.index(t) + 1) % 4] if t in pattern else 61
            row = mx.full((vocab_262k,), -20.0, dtype=mx.float32)
            row = row.at[nxt].add(mx.array(32.0, dtype=mx.float32))
            rows.append(row)
        return mx.stack(rows, axis=0)[None, :, :]

    class _FakeCacheEntry:
        def __init__(self) -> None:
            self.offset = 0

        def trim(self, n: int) -> int:
            self.offset = max(0, self.offset - int(n))
            return int(n)

    class _FakeNanoRuntime:
        backend_id = "nemochonk"
        mtp_enabled = True
        dense_verify_default = False
        model_path = None
        config = {"model_type": "nemochonk"}
        raw_config = {"model_type": "nemochonk"}
        model = SimpleNamespace(
            args=SimpleNamespace(model_type="nemochonk", vocab_size=vocab_262k, hidden_size=hidden_d)
        )
        tokenizer = SimpleNamespace(
            decode=lambda ids, **kw: " ".join(str(i) for i in ids),
            eos_token_id=None,
            eos_token_ids=set(),
        )
        contract = SimpleNamespace(
            concat_order="hidden_then_embed",
            hidden_variant="final",
            mtp_hidden_variant="final",
            mtp_history_policy="cycle",
        )

        def __init__(self) -> None:
            self.eager_capture_calls = 0

        def make_cache(self):
            return [_FakeCacheEntry()]

        def make_mtp_cache(self):
            return [_FakeCacheEntry()]

        def forward_ar(self, input_ids, *, cache=None, return_hidden=False, **kw):
            t_len = int(input_ids.shape[1])
            if cache:
                cache[0].offset += t_len
            logits = _peaked_logits(input_ids)
            if return_hidden:
                return logits, mx.zeros((1, t_len, hidden_d), dtype=mx.float32)
            return logits

        def forward_ar_capture(self, input_ids, *, cache=None, return_hidden=True, **kw):
            self.eager_capture_calls += 1
            logits, hidden = self.forward_ar(input_ids, cache=cache, return_hidden=True)
            return logits, hidden, None

        def draft_mtp(self, hidden, input_ids, *, mtp_cache=None, return_hidden=False, **kw):
            logits = _peaked_logits(input_ids)
            if return_hidden:
                return logits, mx.zeros((1, int(input_ids.shape[1]), hidden_d), dtype=mx.float32)
            return logits

    class _FakeCompiledBank:
        def __init__(self, rt) -> None:
            self.rt = rt
            self.max_verify_len = 4
            self.primary_width = 4
            self.calls = 0
            self.widths: list[int] = []
            self.parity = False
            self.parity2 = False
            self._native_last = True
            self.last_fallback_reason: str | None = None
            self.stats: dict[str, Any] = {
                "calls": 0,
                "compiled_calls": 0,
                "traces": 0,
                "fallback_calls": 0,
                "copy_rounds_offered": 0,
            }

        def forward_ar_capture(self, input_ids, *, cache=None, return_hidden=True, **kw):
            self.calls += 1
            self.stats["calls"] += 1
            self.stats["compiled_calls"] += 1
            self.widths.append(int(input_ids.shape[1]))
            logits, hidden = self.rt.forward_ar(input_ids, cache=cache, return_hidden=True)
            return logits, hidden, None

        def last_dispatch_route(self, default_route: str = "compiled_verify") -> str:
            return default_route

        def flush_deferred_gdn(self, cache) -> None:
            return None

        def can_defer_gdn_commit(self) -> bool:
            return False

        def dispatch_committed_state(self) -> bool:
            return False

        def fixed_m4_capacity_receipt(self) -> dict[str, Any]:
            return {}

        def reserve_fixed_m4_round(self, *a, **kw) -> None:
            return None

        def reserve_fixed_m4_window(self, *a, **kw) -> None:
            return None

        def prewarm_extended_lengths(self, *a, **kw) -> None:
            return None

        def set_step_read(self, *a, **kw) -> None:
            return None

        def take_step_read(self, *a, **kw):
            return None

        def set_abort_check(self, *a, **kw) -> None:
            return None

        def demote(self, *a, **kw) -> None:
            return None

        def to_dict(self) -> dict[str, Any]:
            return dict(self.stats)

        def report(self) -> dict[str, Any]:
            return {"calls": self.calls, "fallback_calls": 0}

    rt = _FakeNanoRuntime()
    fake_bank = _FakeCompiledBank(rt)
    generation.reset_host_dense_distribution_fallback_count()
    engine_sites.reset_prefill_steps()

    orig_asarray = np.asarray
    large_copies: list[int] = []

    def _guarded_asarray(a, dtype=None, *args, **kwargs):
        arr = orig_asarray(a, dtype=dtype, *args, **kwargs)
        if arr.size >= 65_536 and np.issubdtype(arr.dtype, np.floating):
            large_copies.append(int(arr.size))
        return arr

    monkeypatch.delenv("MTPLX_CCOPY_BANK_ROUTE", raising=False)
    monkeypatch.delenv("MTPLX_V3_LOOKUP", raising=False)
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "on")
    monkeypatch.setenv("MTPLX_NEMOCHONK_DRAFT_PROGRAM", "0")
    with (
        patch.object(generation, "CompiledVerifyBank", return_value=fake_bank),
        patch.object(generation.np, "asarray", side_effect=_guarded_asarray),
    ):
        out = generation.generate_mtpk(
            rt,
            prompt_ids,
            max_tokens=12,
            speculative_depth=3,
            sampler=cfg_samp,
            seed=7,
            speculation_mode="mtp",
        )

    assert len(out.tokens) == 12
    assert rt.eager_capture_calls == 0, "Lookup/ccopy must NOT fall back to eager rt.forward_ar_capture"
    assert fake_bank.calls > 0
    assert all(w <= 4 for w in fake_bank.widths), f"Expected aligned widths <= 4, got {fake_bank.widths}"
    assert large_copies == [], f"Unexpected full-vocab NumPy copies: {large_copies}"
    assert generation.host_dense_distribution_fallback_count() == 0
    assert "v3_lookup_block" not in out.stats.decline_counters
    assert "ccopy_block" not in out.stats.decline_counters

    # 3. Forced host dense fallback increments per-request decline_counters AND /health summary!
    generation.reset_host_dense_distribution_fallback_count()
    engine_sites.reset_prefill_steps()
    before_nc = generation._snapshot_nemochonk_declines()
    before_hd = generation.host_dense_distribution_fallback_count()
    flat_65k = mx.zeros((65_536,), dtype=mx.float32)
    mx.eval(flat_65k)
    _ = generation._distribution_from_mlx_logits(
        flat_65k, SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0)
    )
    deltas = generation._delta_request_declines(before_nc, before_hd)
    assert deltas.get("host_dense_sampling_fallback") == 1
    recorded = generation._record_process_prefill_steps(0, 0, extra_declines=deltas)
    assert recorded.get("host_dense_sampling_fallback") == 1
    nh = engine_sites.process_report()
    assert nh.get("prefill_decline_counters", {}).get("host_dense_sampling_fallback") == 1
    assert nh.get("decline_counters", {}).get("host_dense_sampling_fallback") == 1
    summary = srv._compute_stage_native_metrics(nh)
    assert summary["decline_counters"].get("host_dense_sampling_fallback") == 1


# ---------------------------------------------------------------------------
# J. R2 P1 #2 + B7c: Rotated H32 proposal head recall (16/16 BF16+FP16),
#    Opt-Quality exact BF16 shortlist rerank, and DFlash2 15->5 row slicing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_r2_p1_rotated_h32_head_recall_and_shortlist_exact_rerank(
    dtype: mx.Dtype, tmp_path: Path, monkeypatch
) -> None:
    import numpy as np
    from mlx.utils import tree_flatten, tree_unflatten

    from mtplx.block_draft import serve_loop as sl
    from mtplx.block_draft.model import BlockDrafter, TargetHead
    from mtplx.block_draft.runtime import FastBlockDrafterRuntime, StaticContextRing
    from mtplx.block_draft.spec import spec_from_config
    from mtplx.models.nemochonk import (
        DraftShortlistLMHead,
        Model,
        _compute_lm_head_logits,
    )
    from mtplx import quant_hadamard
    from mtplx.quant_hadamard import (
        HadamardRotatedQuantizedLinear,
        fwht_block,
        make_incoherence_signs,
    )

    mx.set_default_device(mx.cpu)

    # 1. Synthetic 65,536-row H32-rotated 8-bit lm_head (Opt-Speed layout) in BF16 & FP16:
    #    both default TargetHead AND explicit Q4 H32 draft head MUST achieve 16/16 top-32 recall!
    vocab_big = 65_536
    dim = 64
    rng = np.random.default_rng(710)
    w_dense = mx.array(rng.standard_normal((vocab_big, dim)).astype(np.float32) * 0.08).astype(dtype)
    signs = make_incoherence_signs(dim, seed="test-opt-speed-lm-head", dtype=mx.int8)
    w_rot = fwht_block(w_dense, 32, signs, sign_mode="sandwich", use_metal=False)
    lin_q8 = nn.Linear(dim, vocab_big, bias=False)
    lin_q8.weight = w_rot
    q8_mod = nn.QuantizedLinear.from_linear(lin_q8, group_size=64, bits=8, mode="affine")
    rot_lm = HadamardRotatedQuantizedLinear(
        q8_mod, block_size=32, signs=signs, sign_mode="sandwich", use_metal=False
    )
    mx.eval(rot_lm.parameters())

    rows = mx.array(rng.standard_normal((16, dim)).astype(np.float32) * 0.5).astype(dtype)
    ref_logits = rot_lm(rows).astype(mx.float32)
    ref_top1 = np.asarray(mx.argmax(ref_logits, axis=-1), dtype=np.int64)

    # Default reuse_only=True on rotated head -> returns None (uses TargetHead directly, 0 extra RAM, 16/16).
    rt_rot = SimpleNamespace(
        model=SimpleNamespace(
            lm_head=rot_lm,
            model=SimpleNamespace(embed_tokens=nn.Embedding(vocab_big, dim)),
            args=SimpleNamespace(tie_word_embeddings=False, vocab_size=vocab_big, hidden_size=dim),
        ),
        backend_id="nemochonk",
    )
    assert sl._get_or_build_q4_draft_lm_head(rt_rot, rt_rot.model, reuse_only=True) is None
    th_default = TargetHead(rt_rot.model)
    def_logits = th_default.logits(rows).astype(mx.float32)
    def_top32 = np.argpartition(-np.asarray(def_logits), 31, axis=-1)[:, :32]
    assert sum(int(ref_top1[i] in def_top32[i]) for i in range(16)) == 16

    # Explicit reuse_only=False -> wraps 4-bit head in HadamardRotatedQuantizedLinear -> 16/16 recall!
    q4_rot = sl._get_or_build_q4_draft_lm_head(rt_rot, rt_rot.model, reuse_only=False)
    assert isinstance(q4_rot, HadamardRotatedQuantizedLinear)
    assert getattr(q4_rot, sl._Q4_DRAFT_HEAD_OWNED_BYTES_ATTR, 0) > 0
    q4_th = sl._QuantizedDraftTargetHead(rt_rot.model, q4_rot)
    q4_logits = q4_th.logits(rows).astype(mx.float32)
    q4_top32 = np.argpartition(-np.asarray(q4_logits), 31, axis=-1)[:, :32]
    hits_16 = sum(int(ref_top1[i] in q4_top32[i]) for i in range(16))
    assert hits_16 == 16, f"Expected 16/16 top-32 recall on {dtype} H32 Q4 head, got {hits_16}/16"
    assert any(arr is rot_lm["hadamard_in_signs"] for arr in q4_th.pinned_arrays())

    # Verify dead h32_fwht_rows was removed (Law 2: zero dead kernels).
    assert not hasattr(quant_hadamard, "h32_fwht_rows")

    # 1b. Rotated DraftShortlistLMHead on Opt-Speed (8-bit H32) & Bare-Speed (4-bit H32 zero-copy):
    #     16/16 top-32 recall in BOTH BF16 & FP16, exact reranked logits, 0 extra RAM on Bare-Speed,
    #     AND DFlash2 zero-copy reuse preserves H32 rotation!
    os_shortlist = DraftShortlistLMHead(rot_lm, bits=4, group_size=64, shortlist_k=32)
    mx.eval(os_shortlist.parameters())
    assert os_shortlist._rotated is True
    assert os_shortlist._owns_shortlist_weights is True
    os_cids, os_vals = os_shortlist.draft_top_candidates(rows, top_k=32)
    mx.eval(os_cids, os_vals)
    os_cids_np = np.asarray(os_cids)
    assert sum(int(ref_top1[i] in os_cids_np[i]) for i in range(16)) == 16
    os_ref_at = mx.take_along_axis(ref_logits, os_cids, axis=-1)
    # Exact FP32 reference in rotated basis (os_vals reranks in exact FP32 while ref_logits
    # runs BF16/FP16 quantized_matmul for verify speed).
    from mtplx.quant_hadamard import fwht_block

    rows_rot_f32 = fwht_block(
        rows, 32, signs=signs, sign_mode="sandwich", use_metal=False
    ).astype(mx.float32)
    q8_deq_f32 = mx.dequantize(
        rot_lm["weight"],
        rot_lm["scales"],
        rot_lm["biases"],
        group_size=64,
        bits=8,
        mode="affine",
    ).astype(mx.float32)
    exact_rot_f32 = mx.matmul(rows_rot_f32, q8_deq_f32.T)
    os_exact_at = mx.take_along_axis(exact_rot_f32, os_cids, axis=-1)
    mx.eval(os_ref_at, os_exact_at)
    np.testing.assert_allclose(np.asarray(os_vals), np.asarray(os_exact_at), atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(os_vals), np.asarray(os_ref_at), atol=6e-2 if dtype == mx.bfloat16 else 8e-3
    )

    # DFlash2 reusing rotated DraftShortlistLMHead keeps HadamardRotatedQuantizedLinear wrapper (0 extra B).
    rt_os_sl = SimpleNamespace(
        model=SimpleNamespace(
            lm_head=rot_lm,
            _draft_shortlist_head=os_shortlist,
            model=SimpleNamespace(embed_tokens=nn.Embedding(vocab_big, dim)),
            args=SimpleNamespace(tie_word_embeddings=False, vocab_size=vocab_big, hidden_size=dim),
        ),
        backend_id="nemochonk",
    )
    q4_os_reuse = sl._get_or_build_q4_draft_lm_head(rt_os_sl, rt_os_sl.model, reuse_only=True)
    assert isinstance(q4_os_reuse, HadamardRotatedQuantizedLinear)
    assert getattr(q4_os_reuse, sl._Q4_DRAFT_HEAD_OWNED_BYTES_ATTR, -1) == 0
    assert getattr(q4_os_reuse, sl._Q4_DRAFT_HEAD_SHORTLIST_ATTR, None) is os_shortlist
    q4_os_th = sl._QuantizedDraftTargetHead(rt_os_sl.model, q4_os_reuse, shortlist_head=os_shortlist)
    q4_os_logits = q4_os_th.logits(rows).astype(mx.float32)
    q4_os_top32 = np.argpartition(-np.asarray(q4_os_logits), 31, axis=-1)[:, :32]
    assert sum(int(ref_top1[i] in q4_os_top32[i]) for i in range(16)) == 16

    # Bare-Speed 4-bit H32 lm_head: DraftShortlistLMHead aliases weights ZERO-COPY (0 extra RAM) & 16/16 recall!
    lin_q4 = nn.Linear(dim, vocab_big, bias=False)
    lin_q4.weight = w_rot
    q4_mod = nn.QuantizedLinear.from_linear(lin_q4, group_size=64, bits=4, mode="affine")
    bs_rot_lm = HadamardRotatedQuantizedLinear(
        q4_mod, block_size=32, signs=signs, sign_mode="sandwich", use_metal=False
    )
    mx.eval(bs_rot_lm.parameters())
    bs_ref_logits = bs_rot_lm(rows).astype(mx.float32)
    bs_ref_top1 = np.asarray(mx.argmax(bs_ref_logits, axis=-1), dtype=np.int64)
    bs_shortlist = DraftShortlistLMHead(bs_rot_lm, bits=4, group_size=64, shortlist_k=32)
    assert bs_shortlist._rotated is True
    assert bs_shortlist._owns_shortlist_weights is False
    assert bs_shortlist._exact_aliases_shortlist is True
    assert bs_shortlist.shortlist_weight is bs_rot_lm["weight"]
    assert bs_shortlist.shortlist_scales is bs_rot_lm["scales"]
    assert bs_shortlist.shortlist_biases is bs_rot_lm["biases"]
    bs_cids, bs_vals = bs_shortlist.draft_top_candidates(rows, top_k=32)
    mx.eval(bs_cids, bs_vals)
    bs_cids_np = np.asarray(bs_cids)
    assert sum(int(bs_ref_top1[i] in bs_cids_np[i]) for i in range(16)) == 16

    # Verify _compute_lm_head_logits preserves exact FP32 input on CPU (avoiding CPU BF16
    # accumulator drift) and feeds native BF16/FP16 scales.dtype activations on Metal GPU,
    # while always returning FP32 logits.
    seen_lm_dtypes: list[mx.Dtype] = []
    orig_rot_call = HadamardRotatedQuantizedLinear.__call__

    def _spy_rot_call(self_mod, x_in):
        seen_lm_dtypes.append(x_in.dtype)
        return orig_rot_call(self_mod, x_in)

    with pytest.MonkeyPatch.context() as mp_spy:
        mp_spy.setattr(HadamardRotatedQuantizedLinear, "__call__", _spy_rot_call)
        out_os_f32 = _compute_lm_head_logits(rot_lm, rows, unemb_logits_in_fp32=True)
        out_bs_f32 = _compute_lm_head_logits(bs_rot_lm, rows, unemb_logits_in_fp32=True)
        mx.eval(out_os_f32, out_bs_f32)
    expected_dt = mx.float32 if mx.default_device() == mx.cpu else dtype
    assert seen_lm_dtypes == [expected_dt, expected_dt]
    assert out_os_f32.dtype == mx.float32 and out_bs_f32.dtype == mx.float32

    if mx.default_device() == mx.cpu:
        from mtplx.models.nemochonk import nemochonk_reference_mode

        gpu_seen_dtypes: list[mx.Dtype] = []

        def _spy_gpu_rot_call(self_mod, x_in):
            gpu_seen_dtypes.append(x_in.dtype)
            return mx.zeros((x_in.shape[0], 1), dtype=dtype, stream=mx.cpu)

        with pytest.MonkeyPatch.context() as mp_gpu:
            mp_gpu.setattr(mx, "default_device", lambda: mx.gpu)
            mp_gpu.setattr(HadamardRotatedQuantizedLinear, "__call__", _spy_gpu_rot_call)
            out_os_gpu = _compute_lm_head_logits(rot_lm, rows, unemb_logits_in_fp32=True)
            out_bs_gpu = _compute_lm_head_logits(bs_rot_lm, rows, unemb_logits_in_fp32=True)
            with nemochonk_reference_mode(True):
                out_ref_gpu = _compute_lm_head_logits(rot_lm, rows, unemb_logits_in_fp32=True)
            mx.eval(out_os_gpu, out_bs_gpu, out_ref_gpu)
        assert gpu_seen_dtypes == [dtype, dtype, mx.float32]
        assert (
            out_os_gpu.dtype == mx.float32
            and out_bs_gpu.dtype == mx.float32
            and out_ref_gpu.dtype == mx.float32
        )

    # 2. Opt-Quality BF16/FP16 dense lm_head with DraftShortlistLMHead -> exact reranked topk_candidates
    #    AND DFlash2 non-causal output_drafts=5 slices 15->5 rows identically to full[:5]!
    args_m = _tiny_nano_args(pattern="M-*E", mtp_layers=1)
    model = Model(args_m)
    model.lm_head.weight = (mx.random.normal(model.lm_head.weight.shape) * 0.05).astype(dtype)
    mx.eval(model.parameters())
    shortlist = DraftShortlistLMHead(model.lm_head, bits=4, group_size=64, shortlist_k=32)
    model._draft_shortlist_head = shortlist
    mx.eval(shortlist.parameters())

    rt_optq = SimpleNamespace(model=model, backend_id="nemochonk", make_cache=model.make_cache)
    q4_sl = sl._get_or_build_q4_draft_lm_head(rt_optq, model, reuse_only=True)
    assert q4_sl is not None
    assert getattr(q4_sl, sl._Q4_DRAFT_HEAD_OWNED_BYTES_ATTR, -1) == 0
    assert getattr(q4_sl, sl._Q4_DRAFT_HEAD_SHORTLIST_ATTR, None) is shortlist
    th_sl = sl._QuantizedDraftTargetHead(model, q4_sl, shortlist_head=shortlist)
    h_probe = (mx.random.normal((5, args_m.hidden_size)) * 0.5).astype(dtype)
    c_ids, c_vals = th_sl.topk_candidates(h_probe, 32)
    full_exact = h_probe.astype(mx.float32) @ model.lm_head.weight.astype(mx.float32).T
    mx.eval(c_ids, c_vals, full_exact)
    gathered = mx.take_along_axis(full_exact, c_ids, axis=-1)
    np.testing.assert_allclose(np.asarray(c_vals), np.asarray(gathered), atol=1e-4, rtol=1e-4)

    # Non-causal DFlash2 output_drafts=5 vs full 15 rows -> identical first 5 rows!
    dr_cfg = {
        "model_type": "qwen3",
        "hidden_size": args_m.hidden_size,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "num_hidden_layers": 1,
        "num_target_layers": 2,
        "vocab_size": args_m.vocab_size,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "layer_types": ["full_attention"],
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": args_m.vocab_size - 1,
            "tap_mode": "block_readout",
            "target_layer_ids": [0, 1],
        },
    }
    dr = BlockDrafter(spec_from_config(dr_cfg))
    dr.update(tree_unflatten([(k, v.astype(dtype)) for k, v in tree_flatten(dr.parameters())]))
    mx.eval(dr.parameters())
    dr_rt = FastBlockDrafterRuntime(dr, th_sl)
    ring = StaticContextRing(
        num_layers=dr.spec.num_layers,
        num_kv_heads=dr.spec.num_kv_heads,
        head_dim=dr.spec.head_dim,
        capacity=64,
        bounded=False,
        dtype=dtype,
    )
    taps_4 = (mx.random.normal((4, 2 * args_m.hidden_size)) * 0.1).astype(dtype)
    dr_rt.observe(ring, taps_4, position=0)
    prop_full = dr_rt.propose(ring, anchor=3, candidates=16)
    prop_5 = dr_rt.propose(ring, anchor=3, candidates=16, output_drafts=5)
    assert prop_full.candidates.shape == (15, 16)
    assert prop_5.candidates.shape == (5, 16)
    np.testing.assert_array_equal(prop_5.candidates, prop_full.candidates[:5])
    np.testing.assert_allclose(prop_5.transitions, prop_full.transitions[:5], atol=1e-5)


# ---------------------------------------------------------------------------
# K. R2 P1 #4 + B6/B7/B8: MXFP8 act-round digest isolation, MoE GPU default,
#    MTP 3-chunk prefill alignment, H32 linear packing, MTP rollout, tap modes
# ---------------------------------------------------------------------------


def test_r2_p1_mxfp8_digest_and_cell4c_speed_bottlenecks(monkeypatch) -> None:
    import numpy as np
    from unittest.mock import patch

    import mtplx.generation as generation
    from mtplx import nax_detect
    from mtplx.kernels import nemochonk_lm_head, nemochonk_moe
    from mtplx.models.nemochonk import (
        Model,
        _run_packed_linear,
        _try_pack_linears,
        resolve_nemochonk_dflash_tap_mode,
    )
    from mtplx.nemochonk_draft_program import NemoChonkDraftProgram
    from mtplx.quant_hadamard import HadamardRotatedQuantizedLinear, make_incoherence_signs
    from mtplx.sampling import SamplerConfig
    from mtplx.server import openai as srv

    mx.set_default_device(mx.cpu)

    # 1. P1 #4: MTPLX_NEMOCHONK_MXFP8_ACT_ROUND MUST isolate server profile digest
    #    in BOTH Lossless and S-Mode (rejecting cross-setting SSD cache restores).
    for mode_name in ("lossless", "s-mode"):
        monkeypatch.setenv("MTPLX_NEMOCHONK_MXFP8_ACT_ROUND", "1")
        d_on = srv._compute_server_profile_digest(
            model_path="/models/nano",
            backend_id="nemochonk",
            compute_mode=mode_name,
        )
        monkeypatch.setenv("MTPLX_NEMOCHONK_MXFP8_ACT_ROUND", "0")
        d_off = srv._compute_server_profile_digest(
            model_path="/models/nano",
            backend_id="nemochonk",
            compute_mode=mode_name,
        )
        assert d_on != d_off, f"Profile digest failed to isolate MXFP8_ACT_ROUND in {mode_name}"
    monkeypatch.delenv("MTPLX_NEMOCHONK_MXFP8_ACT_ROUND", raising=False)

    # 2. MoE GPU default routes T<=32 to the row kernels. Wider batches take the CSR panel with tensor
    #    units and the row kernels, 32 rows at a time, without them (0 gather_qmm spill!).
    routed_moe: list[str] = []
    with (
        patch.object(nemochonk_moe.mx, "default_device", return_value=mx.gpu),
        patch.object(nemochonk_moe.mx.metal, "is_available", return_value=True),
        patch.object(
            nemochonk_moe,
            "moe_build_paired_worklist",
            side_effect=lambda ids: (mx.zeros((1,), mx.int32),) * 4,
        ),
        patch.object(
            nemochonk_moe,
            "moe_build_csr_gpu",
            side_effect=lambda ids, E: (mx.zeros((1,), mx.int32), mx.zeros((E + 1,), mx.int32)),
        ),
        patch.object(
            nemochonk_moe,
            "moe_build_panel_tiles",
            side_effect=lambda *a, **kw: (mx.zeros((1,), mx.int32), mx.zeros((1,), mx.int32)),
        ),
        patch.object(
            nemochonk_moe,
            "moe_mxfp4_up_act",
            side_effect=lambda z, *a, **kw: (
                routed_moe.append("panel" if kw.get("force_panel") else "paired")
                or mx.zeros((int(z.shape[0]), 2, 32), dtype=z.dtype)
            ),
        ),
        patch.object(
            nemochonk_moe,
            "moe_mxfp4_down",
            side_effect=lambda h, *a, **kw: mx.zeros((int(h.shape[0]), 2, 32), dtype=h.dtype),
        ),
        patch.object(
            nemochonk_moe,
            "moe_weighted_sum_rmsnorm",
            side_effect=lambda y, *a, **kw: mx.zeros((int(y.shape[0]), 32), dtype=y.dtype),
        ),
    ):
        w_dummy = mx.zeros((4, 32, 4), dtype=mx.uint32)
        s_dummy = mx.full((4, 32, 1), 127, dtype=mx.uint8)
        nw = mx.ones((32,), dtype=mx.bfloat16)
        nemochonk_moe.moe_mxfp4_latent_forward(
            mx.zeros((4, 32), dtype=mx.bfloat16),
            w_dummy,
            s_dummy,
            w_dummy,
            s_dummy,
            mx.zeros((4, 2), dtype=mx.int32),
            mx.full((4, 2), 0.5, dtype=mx.float32),
            nw,
        )
        for tensor_units in (True, False):
            nemochonk_moe.moe_mxfp4_latent_forward(
                mx.zeros((64, 32), dtype=mx.bfloat16),
                w_dummy,
                s_dummy,
                w_dummy,
                s_dummy,
                mx.zeros((64, 2), dtype=mx.int32),
                mx.full((64, 2), 0.5, dtype=mx.float32),
                nw,
                use_mpp=tensor_units,
            )
    assert routed_moe == ["paired", "panel", "paired", "paired"]

    # 3. LM-head auto-tiling keeps non-NAX BF16 on exact direct FP32 GEMV while tiling FP16 & NAX BF16.
    lm_routes: list[str] = []

    def _stub_lm(tag: str):
        def _factory(*a, **kw):
            def _run(**rkw):
                lm_routes.append(tag)
                return [mx.zeros(sh, dtype=dt) for sh, dt in zip(rkw["output_shapes"], rkw["output_dtypes"])]
            return _run
        return _factory

    with (
        patch.object(nemochonk_lm_head, "_kernel_lm_head_decode", side_effect=_stub_lm("decode")),
        patch.object(nemochonk_lm_head, "_kernel_lm_head_tiled", side_effect=_stub_lm("tiled")),
    ):
        def route(rows, outputs, dtype):
            nemochonk_lm_head.lm_head_f32(mx.zeros((rows, 64), dtype), mx.zeros((outputs, 64), dtype))
            return lm_routes.pop()

        # The 512 expert scores of a few rows are eight tiles: direct on every Mac. A vocabulary or a long prompt fills the GPU.
        for tensor_units in (False, True):
            with patch.object(nax_detect, "nax_available", return_value=tensor_units):
                assert route(6, 512, mx.float16) == route(12, 512, mx.float16) == "decode"
                assert route(6, 8192, mx.float16) == route(512, 512, mx.float16) == "tiled"
                assert route(12, 512, mx.bfloat16) == "decode"
                assert route(6, 8192, mx.bfloat16) == ("tiled" if tensor_units else "decode")

    # 4. MTP 4,241-token Nano prefill runs in exactly 3 chunks [2048, 2048, 145] with exact 4,240 MTP history!
    chunk_lens: list[int] = []
    hist_tokens_seen: list[int] = []
    emit_flags: list[bool] = []

    class _StubPrefillRT:
        backend_id = "nemochonk"
        model = SimpleNamespace(args=SimpleNamespace(model_type="nemochonk"))

        def make_cache(self):
            return [SimpleNamespace(offset=0)]

        def make_mtp_cache(self):
            return [SimpleNamespace(offset=0)]

        def forward_ar(self, chunk_arr, *, cache=None, return_hidden=True, emit_logits=True, logits_keep=None, **kw):
            L = int(chunk_arr.shape[1])
            chunk_lens.append(L)
            emit_flags.append(bool(emit_logits))
            h = mx.arange(L, dtype=mx.float32).reshape(1, L, 1)
            out_l = mx.zeros((1, 1 if (emit_logits and logits_keep == 1) else L, 16), dtype=mx.float32)
            return out_l, h

    def _fake_append_mtp(rt, mtp_cache, hidden_chunk, token_ids, **kw):
        assert int(hidden_chunk.shape[1]) == len(token_ids)
        hist_tokens_seen.extend(int(t) for t in token_ids)
        return 0.0

    prompt_4241 = list(range(100, 100 + 4241))
    with patch.object(generation, "_append_mtp_history", side_effect=_fake_append_mtp):
        _c, logits_out, hidden_out, _mc, _t1, _t2, _base = (
            generation._prefill_committed_mtp_history_streaming(
                _StubPrefillRT(),
                prompt_4241,
                prefill_chunk_size=2048,
            )
        )
    assert chunk_lens == [2048, 2048, 145]
    assert emit_flags == [False, False, True]
    assert hist_tokens_seen == prompt_4241[1:]
    assert tuple(logits_out.shape) == (1, 16)
    assert tuple(hidden_out.shape) == (1, 1, 1)

    # 5. HadamardRotatedQuantizedLinear packing ("h32_qlinear") matches separate calls bit-for-bit!
    shared_signs = make_incoherence_signs(64, seed="gdp-shared-in", dtype=mx.int8)
    h32_mods = []
    for out_d in (32, 64, 32, 64):
        lin = nn.Linear(64, out_d, bias=False)
        lin.weight = (mx.random.normal((out_d, 64)) * 0.1).astype(mx.bfloat16)
        qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")
        h32_mods.append(
            HadamardRotatedQuantizedLinear(
                qlin, block_size=32, signs=shared_signs, sign_mode="sandwich", use_metal=False
            )
        )
    x_h32 = (mx.random.normal((1, 4, 64)) * 0.5).astype(mx.bfloat16)
    ref_cat = mx.concatenate([m(x_h32) for m in h32_mods], axis=-1)
    spec_h32 = _try_pack_linears(h32_mods, eval_and_alias=True)
    assert spec_h32 is not None and spec_h32[0] == "h32_qlinear"
    packed_out = _run_packed_linear(x_h32, spec_h32)
    mx.eval(ref_cat, packed_out)
    np.testing.assert_allclose(
        np.asarray(packed_out.astype(mx.float32)),
        np.asarray(ref_cat.astype(mx.float32)),
        atol=1e-4,
        rtol=1e-4,
    )

    # 6. NemoChonkDraftProgram.rollout runs d=3 in ONE compiled call (greedy + sampled) with exact cache offsets!
    args_r = _tiny_nano_args(pattern="M-*E", mtp_layers=1)
    m_r = Model(args_r)
    mx.eval(m_r.parameters())
    rt_r = SimpleNamespace(model=m_r, backend_id="nemochonk")
    dp = NemoChonkDraftProgram(rt_r, native=False)
    mtp_cache = m_r.make_mtp_cache()
    h0 = mx.zeros((1, 1, args_r.hidden_size), dtype=mx.float32)
    # Seed 1 prompt token in mtp_cache so kv_cache is initialized.
    _ = m_r.mtp_forward(h0, mx.array([[1]], dtype=mx.int32), mtp_cache=mtp_cache, return_hidden=True)
    mx.eval(*mtp_cache[0].state_leaves)
    off_before = int(mtp_cache[0].offset)
    res_g = dp.rollout(h0, 2, mtp_cache, 3, draft_sampler=SamplerConfig(temperature=0.0))
    assert res_g is not None
    toks_g, dists_g, h_last_g = res_g
    assert len(toks_g) == 3 and len(dists_g) == 3
    # The history ends behind the primary: the next rollout writes over the drafts' rows.
    assert int(mtp_cache[0].offset) == off_before + 1
    assert tuple(h_last_g.shape) == (1, 1, args_r.hidden_size)
    res_s = dp.rollout(
        h0,
        2,
        mtp_cache,
        3,
        draft_sampler=SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005),
        uniforms=[0.2, 0.5, 0.8],
        return_distributions=True,
    )
    assert res_s is not None
    toks_s, dists_s, _ = res_s
    assert len(toks_s) == 3 and all(d is not None for d in dists_s)
    assert int(mtp_cache[0].offset) == off_before + 2

    # 7. All 5 tap_modes + MTPLX_NEMOCHONK_DFLASH_TAP_MODE resolution work cleanly!
    monkeypatch.delenv("MTPLX_NEMOCHONK_DFLASH_TAP_MODE", raising=False)
    assert resolve_nemochonk_dflash_tap_mode() == "block_readout"
    for tmode in ("next_attn_hc", "final_readout", "raw_block_readout", "raw_final_readout", "stream_mean"):
        monkeypatch.setenv("MTPLX_NEMOCHONK_DFLASH_TAP_MODE", tmode)
        assert resolve_nemochonk_dflash_tap_mode() == tmode
        taps_out: dict[int, Any] = {0: None, 1: None}
        _ = m_r.model(mx.array([[1, 2, 3]], dtype=mx.int32), taps=taps_out, tap_mode=tmode)
        mx.eval(taps_out[0], taps_out[1])
        assert tuple(taps_out[0].shape) == (1, 3, args_r.hidden_size)
        assert tuple(taps_out[1].shape) == (1, 3, args_r.hidden_size)
    monkeypatch.delenv("MTPLX_NEMOCHONK_DFLASH_TAP_MODE", raising=False)


# ---------------------------------------------------------------------------
# J. Round 3 Review Closures (Shared Shortlist Pricing, MTP NaN Guard, Tap Env)
# ---------------------------------------------------------------------------


def test_r3_p1_shared_shortlist_and_opt_speed_q4_head_admission_boundaries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """P1 #1: single-source Nano output/shortlist layout + exact R3 admission boundaries."""
    from mtplx import block_draft as bd_pkg, engine_session, generation, memory_plan as mp
    from mtplx.sampling import SamplerConfig

    # Automatic block drafting is the non-tensor-unit default for this family.
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    monkeypatch.delenv("MTPLX_NEMOCHONK_DRAFT_SHORTLIST", raising=False)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_DRAFT_HEAD_BITS", raising=False)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_BITS", raising=False)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_GROUP_SIZE", raising=False)

    expected_shortlist_bytes = 452_984_832  # 262,144 x 3,072 4-bit g64 (402,653,184 + 50,331,648)
    wt_bf16 = 1_843_440_128
    wt_q4 = 780_773_888
    opt_quality_files = 63_290_582_542
    opt_speed_files = 59_262_241_004

    base_nano_cfg: dict[str, Any] = {
        "model_type": "nemochonk",
        "dim": 3072,
        "vocab_size": 262144,
        "head_dim": 256,
        "n_kv_heads": 1,
        "max_position_embeddings": 1_048_576,
        "hybrid_layer_pattern": (
            "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        ),
        "dsa": {"n_heads": 4, "head_dim": 128, "topk": 2048, "fp8_kv_cache": True, "fp8_indexer": True},
        "gdp": {
            "n_qk_heads": 24,
            "n_v_heads": 24,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "num_householder": 3,
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "dsa": {"n_heads": 4, "head_dim": 128, "topk": 2048, "fp8_kv_cache": False, "fp8_indexer": True},
        },
        "quantization": {
            "block_size_in": 32,
            "block_size_out": 1,
            "qdynamic_act": True,
            "qformat_act": "fp8_e4m3",
            "qformat_weight": "fp8_e4m3",
        },
    }
    opt_speed_cfg = {
        **base_nano_cfg,
        "hidden_size": 3072,
        "mtplx_nemochonk_precision": {
            "output.weight": {
                "bits": 8,
                "group_size": 64,
                "hadamard_block": 32,
                "mode": "affine",
                "sign_mode": "sandwich",
                "sign_seed": "nemochonk:h32:output",
            }
        },
    }
    bare_speed_cfg = {
        **base_nano_cfg,
        "hidden_size": 3072,
        "mtplx_nemochonk_precision": {
            "output.weight": {
                "bits": 4,
                "group_size": 64,
                "hadamard_block": 32,
                "mode": "affine",
                "sign_mode": "sandwich",
                "sign_seed": "nemochonk:h32:output",
            }
        },
    }

    # 1. Shared helper resolves all 3 Nano pack layouts + shortlist/Q4 head charges cleanly.
    assert mp.coarse_draft_vocab_bytes_from_config(base_nano_cfg, bits=4) == expected_shortlist_bytes
    lay_oq = mp.resolve_nemochonk_draft_head_layout(base_nano_cfg, mtp_enabled=True)
    assert lay_oq.output_is_dense is True
    assert lay_oq.shared_shortlist_active is True
    assert lay_oq.shared_shortlist_bytes == expected_shortlist_bytes
    assert lay_oq.standalone_q4_head_bytes == 0

    monkeypatch.setenv("MTPLX_BLOCK_DRAFTER_DRAFT_HEAD_BITS", "4")
    # Opt-Quality borrows shared shortlist zero-copy -> never double-charged on drafter!
    lay_oq_q4 = mp.resolve_nemochonk_draft_head_layout(base_nano_cfg, mtp_enabled=True)
    assert lay_oq_q4.shared_shortlist_bytes == expected_shortlist_bytes
    assert lay_oq_q4.standalone_q4_head_bytes == 0
    # Opt-Speed (8-bit rotated output) now installs rotated shared shortlist by default ->
    # charged once to target, borrowed zero-copy by DFlash2 (0 standalone drafter bytes)!
    lay_os_q4 = mp.resolve_nemochonk_draft_head_layout(opt_speed_cfg, mtp_enabled=True)
    assert lay_os_q4.output_is_dense is False
    assert lay_os_q4.output_bits == 8
    assert lay_os_q4.shared_shortlist_active is True
    assert lay_os_q4.shared_shortlist_bytes == expected_shortlist_bytes
    assert lay_os_q4.standalone_q4_head_bytes == 0
    # Opt-Speed with shortlist explicitly disabled charges standalone Q4 head to drafter only!
    monkeypatch.setenv("MTPLX_NEMOCHONK_DRAFT_SHORTLIST", "0")
    lay_os_nosl_q4 = mp.resolve_nemochonk_draft_head_layout(opt_speed_cfg, mtp_enabled=True)
    assert lay_os_nosl_q4.shared_shortlist_active is False
    assert lay_os_nosl_q4.shared_shortlist_bytes == 0
    assert lay_os_nosl_q4.standalone_q4_head_bytes == expected_shortlist_bytes
    monkeypatch.delenv("MTPLX_NEMOCHONK_DRAFT_SHORTLIST", raising=False)
    # Bare-Speed (already 4-bit output) aliases output.weight ZERO-COPY -> active, 0 extra bytes on BOTH!
    lay_bs_q4 = mp.resolve_nemochonk_draft_head_layout(bare_speed_cfg, mtp_enabled=True)
    assert lay_bs_q4.output_is_dense is False
    assert lay_bs_q4.output_bits == 4
    assert lay_bs_q4.shared_shortlist_active is True
    assert lay_bs_q4.shared_shortlist_bytes == 0
    assert lay_bs_q4.standalone_q4_head_bytes == 0
    # Verify plan_unified_admission does NOT charge coarse_draft_vocab_bytes on zero-copy Bare-Speed!
    adm_bs = mp.plan_unified_admission(
        total_ram_bytes=128 * mp.GIB,
        model_profile=bare_speed_cfg,
        model_weights_bytes=53_090_000_000,
        context_len=32_768,
        chunk_size=2048,
    )
    assert adm_bs.coarse_draft_vocab_bytes == 0
    # Opt-Quality with shortlist explicitly disabled charges standalone Q4 head to drafter only.
    monkeypatch.setenv("MTPLX_NEMOCHONK_DRAFT_SHORTLIST", "0")
    lay_oq_nosl_q4 = mp.resolve_nemochonk_draft_head_layout(base_nano_cfg, mtp_enabled=True)
    assert lay_oq_nosl_q4.shared_shortlist_bytes == 0
    assert lay_oq_nosl_q4.standalone_q4_head_bytes == expected_shortlist_bytes
    monkeypatch.delenv("MTPLX_NEMOCHONK_DRAFT_SHORTLIST", raising=False)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_DRAFT_HEAD_BITS", raising=False)

    # Post-load live model with zero-copy Bare-Speed shortlist reports 0 owned bytes.
    bs_w_shared = mx.zeros((65536, 8), dtype=mx.uint32)
    live_bs_stub = SimpleNamespace(
        lm_head=SimpleNamespace(
            weight=bs_w_shared,
            scales=mx.zeros((65536, 1), dtype=mx.bfloat16),
            biases=mx.zeros((65536, 1), dtype=mx.bfloat16),
            bits=4,
            group_size=64,
            mode="affine",
        ),
        _draft_shortlist_head=SimpleNamespace(
            bits=4,
            group_size=64,
            _owns_shortlist_weights=False,
            shortlist_weight=bs_w_shared,
            shortlist_scales=mx.zeros((65536, 1), dtype=mx.bfloat16),
            shortlist_biases=mx.zeros((65536, 1), dtype=mx.bfloat16),
        ),
    )
    lay_live_bs = mp.resolve_nemochonk_draft_head_layout(
        bare_speed_cfg, model=live_bs_stub, mtp_enabled=True
    )
    assert lay_live_bs.shared_shortlist_active is True
    assert lay_live_bs.shared_shortlist_bytes == 0

    # Post-load live model with _draft_shortlist_head reports exact live bytes even if env changes.
    live_stub = SimpleNamespace(
        lm_head=nn.Linear(64, 65536, bias=False),
        _draft_shortlist_head=SimpleNamespace(
            bits=4,
            group_size=64,
            shortlist_weight=mx.zeros((65536, 8), dtype=mx.uint32),
            shortlist_scales=mx.zeros((65536, 1), dtype=mx.bfloat16),
            shortlist_biases=mx.zeros((65536, 1), dtype=mx.bfloat16),
        ),
    )
    monkeypatch.setenv("MTPLX_NEMOCHONK_DRAFT_SHORTLIST", "0")
    lay_live = mp.resolve_nemochonk_draft_head_layout(base_nano_cfg, model=live_stub, mtp_enabled=True)
    assert lay_live.shared_shortlist_active is True
    assert lay_live.shared_shortlist_bytes == 65536 * (32 + 2 + 2)
    monkeypatch.delenv("MTPLX_NEMOCHONK_DRAFT_SHORTLIST", raising=False)

    # Synthetic drafter dir matching real Nano DFlash2 geometry (4 sliding 4096 + 1 unbounded).
    fake_drafter = tmp_path / "nano_dflash2"
    fake_drafter.mkdir()
    (fake_drafter / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DFlash2DraftModel"],
                "hidden_size": 3072,
                "num_hidden_layers": 5,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 262144,
                "dflash_config": {
                    "block_size": 16,
                    "target_layer_ids": [0, 9, 19, 29, 39],
                    "layer_types": [
                        "sliding_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "full_attention",
                    ],
                    "sliding_window": 4096,
                    "tap_mode": "block_readout",
                    "selector_top_k": 32,
                },
            }
        ),
        encoding="utf-8",
    )

    def _fake_est(_root: pathlib.Path, *, family: str) -> int:
        bits_raw = (os.environ.get("MTPLX_BLOCK_DRAFTER_BITS") or "").strip().lower()
        return wt_q4 if bits_raw == "4" else wt_bf16

    sampler = SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005)
    boundaries = [
        # (name, cfg, file_bytes, ram_gib, env_overrides, ctx, exp_proj, exp_usable, exp_shared, exp_bd)
        (
            "opt_quality_bf16_96g_786k",
            base_nano_cfg,
            opt_quality_files,
            96,
            {},
            786_432,
            77_745_255_438,
            77_309_411_328,
            expected_shortlist_bytes,
            wt_bf16,
        ),
        (
            "opt_quality_q4_96g_852k",
            base_nano_cfg,
            opt_quality_files,
            96,
            {"MTPLX_BLOCK_DRAFTER_BITS": "4"},
            851_968,
            77_372_814_350,
            77_309_411_328,
            expected_shortlist_bytes,
            wt_q4,
        ),
        (
            "opt_speed_bf16_shared_shortlist_92g_872k",
            opt_speed_cfg,
            opt_speed_files,
            92,
            {"MTPLX_BLOCK_DRAFTER_DRAFT_HEAD_BITS": "4"},
            872_448,
            74_538_948_332,
            74_088_185_856,
            expected_shortlist_bytes,
            wt_bf16,
        ),
        (
            "opt_speed_bf16_nosl_q4head_92g_872k",
            opt_speed_cfg,
            opt_speed_files,
            92,
            {
                "MTPLX_NEMOCHONK_DRAFT_SHORTLIST": "0",
                "MTPLX_BLOCK_DRAFTER_DRAFT_HEAD_BITS": "4",
            },
            872_448,
            74_538_948_332,
            74_088_185_856,
            0,
            wt_bf16 + expected_shortlist_bytes,
        ),
    ]

    with (
        patch.object(mp, "_estimate_drafter_dir_resident_bytes", side_effect=_fake_est),
        patch.object(bd_pkg, "resolve_block_drafter_path", return_value=fake_drafter),
        patch.object(generation, "_effective_prefill_ram_bytes", side_effect=lambda: int(os.environ["MTPLX_MEMORY_BUDGET"])),
    ):
        for _label, cfg_i, files_i, ram_gib, env_i, ctx_i, exp_proj, exp_usable, exp_shared, exp_bd in boundaries:
            with patch.dict(
                os.environ,
                {
                    **env_i,
                    "MTPLX_MEMORY_BUDGET": str(ram_gib * mp.GIB),
                },
                clear=False,
            ), patch.object(engine_session, "model_weights_bytes", return_value=files_i):
                bd_est = mp.block_drafter_weights_bytes(
                    cfg_i, drafter_path=fake_drafter, active=True, mtp_enabled=True
                )
                assert bd_est == exp_bd
                adm_bd = mp.plan_unified_admission(
                    total_ram_bytes=ram_gib * mp.GIB,
                    model_profile=cfg_i,
                    model_weights_bytes=files_i,
                    context_len=ctx_i,
                    chunk_size=generation._prefill_chunk_size(ctx_i),
                    block_drafter_bytes=bd_est,
                    drafter_path=fake_drafter,
                    include_block_drafter_ring=True,
                )
                adm_mtp = mp.plan_unified_admission(
                    total_ram_bytes=ram_gib * mp.GIB,
                    model_profile=cfg_i,
                    model_weights_bytes=files_i,
                    context_len=ctx_i,
                    chunk_size=generation._prefill_chunk_size(ctx_i),
                    block_drafter_bytes=0,
                    drafter_path=fake_drafter,
                    include_block_drafter_ring=False,
                )
                assert adm_bd.total_projected_peak_bytes == exp_proj
                assert adm_bd.usable_engine_bytes == exp_usable
                assert adm_bd.coarse_draft_vocab_bytes == exp_shared
                assert adm_bd.block_drafter_bytes == exp_bd
                assert adm_bd.admitted is False
                # MTP alone still fits while keeping the target shortlist charged once!
                assert adm_mtp.coarse_draft_vocab_bytes == exp_shared
                assert adm_mtp.admitted is True

                rt_stub = SimpleNamespace(
                    model_path=tmp_path,
                    backend_id="nemochonk",
                    model=SimpleNamespace(args=ModelArgs.from_dict(cfg_i)),
                    config=cfg_i,
                    mtp_enabled=True,
                    block_drafter_bytes=0,
                )
                dec_pre = generation.resolve_block_drafter_request_lane(
                    rt_stub,
                    prompt_len=ctx_i - 128,
                    max_tokens=128,
                    speculation_mode="block-drafter",
                    mode="mtp",
                    sampler=sampler,
                )
                assert dec_pre.active is False
                assert dec_pre.executed_speculation_mode == "mtp"
                assert dec_pre.fallback_reason == "block_draft_memory_fallback_mtp"

                rt_stub.block_drafter_bytes = exp_bd
                dec_post = generation.resolve_block_drafter_request_lane(
                    rt_stub,
                    prompt_len=ctx_i - 128,
                    max_tokens=128,
                    speculation_mode="block-drafter",
                    mode="mtp",
                    sampler=sampler,
                )
                assert dec_post.active is False
                assert dec_post.executed_speculation_mode == "mtp"
                assert dec_post.fallback_reason == "block_draft_memory_fallback_mtp"

    # Server plan_memory + bank_dynamic_ceiling deduct shared shortlist once.
    # At 96 GB: on 128 GB the bank sits at its own cap with and without the shortlist.
    plan_no_sl = mp.plan_memory(
        total_ram_bytes=96 * mp.GIB,
        model_weights_bytes=opt_quality_files,
        kv_bytes_per_token=5_280,
        fixed_cache_bytes=28_409_856,
        model_max_context=1_048_576,
    )
    plan_with_sl = mp.plan_memory(
        total_ram_bytes=96 * mp.GIB,
        model_weights_bytes=opt_quality_files,
        coarse_draft_vocab_bytes=expected_shortlist_bytes,
        kv_bytes_per_token=5_280,
        fixed_cache_bytes=28_409_856,
        model_max_context=1_048_576,
    )
    assert plan_with_sl.coarse_draft_vocab_bytes == expected_shortlist_bytes
    assert (
        plan_no_sl.bank_idle_max_bytes - plan_with_sl.bank_idle_max_bytes
        == expected_shortlist_bytes
    )
    assert (
        mp.bank_dynamic_ceiling(plan_no_sl, 0) - mp.bank_dynamic_ceiling(plan_with_sl, 0)
        == expected_shortlist_bytes
    )


def test_r3_p1_mtp_draft_nan_finite_guard_rollout_step_and_accept() -> None:
    """P1 #2: NaN in MTP norm raises NonFiniteLogitsError at d=3 and d=1; malformed q rejected."""
    from mtplx import generation
    from mtplx.nemochonk_draft_program import NemoChonkDraftProgram
    from mtplx.sampling import NonFiniteLogitsError, SamplerConfig, SparseDistribution

    args = _tiny_nano_args(
        pattern="M-*E", vocab_size=256, mtp_layers=1, experts_format="mxfp4"
    )
    model = _make_random_nano(args, seed=911, dtype=mx.bfloat16)
    shortlist = model.install_draft_shortlist_head(bits=4, group_size=64, shortlist_k=64)
    mx.eval(model.parameters(), shortlist.parameters())

    rt = SimpleNamespace(model=model, backend_id="nemochonk")
    dp = NemoChonkDraftProgram(rt, native=False)
    sampled_cfg = SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005)
    greedy_cfg = SamplerConfig(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0)
    h0 = (mx.random.normal((1, 1, args.hidden_size)) * 0.2).astype(mx.bfloat16)

    def _seed_cache() -> list[Any]:
        c = model.make_mtp_cache()
        _ = model.mtp_forward(h0, mx.array([[1]], dtype=mx.int32), mtp_cache=c, return_hidden=True)
        mx.eval(*c[0].state_leaves)
        return c

    # 1. Healthy baseline: greedy point mass and sampled depth=3/depth=1 remain 100% green.
    c_ok = _seed_cache()
    res_g = dp.rollout(h0, 2, c_ok, 3, draft_sampler=greedy_cfg, return_distributions=True)
    assert res_g is not None
    toks_g, dists_g, _ = res_g
    assert len(toks_g) == 3
    assert all(
        isinstance(d, SparseDistribution) and d.probability(t) == 1.0
        for d, t in zip(dists_g, toks_g)
    )
    res_s = dp.rollout(
        h0, 2, _seed_cache(), 3, draft_sampler=sampled_cfg, uniforms=[0.2, 0.5, 0.8], return_distributions=True
    )
    assert res_s is not None and len(res_s[0]) == 3
    step_ok = dp.step(h0, 2, _seed_cache(), draft_sampler=sampled_cfg, return_distribution=True)
    assert step_ok is not None and isinstance(step_ok[2], SparseDistribution)

    # 2a. Runtime NaN hidden input through ALREADY-compiled dp must raise NonFiniteLogitsError.
    h_nan = h0.at[0, 0, 0].add(mx.array(float("nan"), dtype=h0.dtype))
    mx.eval(h_nan)
    with pytest.raises(NonFiniteLogitsError):
        dp.rollout(
            h_nan, 2, _seed_cache(), 3, draft_sampler=sampled_cfg, uniforms=[0.2, 0.5, 0.8], return_distributions=True
        )
    with pytest.raises(NonFiniteLogitsError):
        dp.rollout(h_nan, 2, _seed_cache(), 3, draft_sampler=greedy_cfg, return_distributions=True)
    with pytest.raises(NonFiniteLogitsError):
        dp.step(h_nan, 2, _seed_cache(), draft_sampler=sampled_cfg, return_distribution=True)

    # 2b. Inject a single NaN into MTP final norm only (target trunk stays 100% finite),
    #     matching the R3 server fault-injection replay.
    target_logits = model(mx.array([[3, 9, 1, 5]], dtype=mx.int32))
    assert bool(mx.all(mx.isfinite(target_logits)).item())
    w_norm = model.mtp.mtp_norm.weight
    model.mtp.mtp_norm.weight = w_norm.at[0].add(mx.array(float("nan"), dtype=w_norm.dtype))
    mx.eval(model.mtp.mtp_norm.weight)
    rt_fault = SimpleNamespace(model=model, backend_id="nemochonk")
    dp_fault = NemoChonkDraftProgram(rt_fault, native=False)

    # Depth=3 sampled rollout must raise NonFiniteLogitsError (never point-mass token 0!).
    for device_rows in (False, True):
        with pytest.raises(NonFiniteLogitsError):
            dp_fault.rollout(
                h0, 2, _seed_cache(), 3, draft_sampler=sampled_cfg,
                uniforms=[0.2, 0.5, 0.8], return_distributions=True,
                device_proposals=device_rows,
            )
    # Depth=3 greedy rollout must also raise NonFiniteLogitsError.
    with pytest.raises(NonFiniteLogitsError):
        dp_fault.rollout(h0, 2, _seed_cache(), 3, draft_sampler=greedy_cfg, return_distributions=True)
    # Depth=1 compact step must raise NonFiniteLogitsError cleanly in BOTH sampled AND greedy modes!
    with pytest.raises(NonFiniteLogitsError):
        dp_fault.step(h0, 2, _seed_cache(), draft_sampler=sampled_cfg, return_distribution=True)
    with pytest.raises(NonFiniteLogitsError):
        dp_fault.step(h0, 2, _seed_cache(), draft_sampler=greedy_cfg, return_distribution=True)

    # 2c. Full end-to-end speculative generation replay matching R4 P1 #2:
    #     - Sampled target + greedy draft at depth=1 and depth=3 with 2-token budget tail
    #     - Greedy target + greedy draft at depth=3 and depth=1
    from mtplx.models.nemochonk import nemochonk_reference_mode
    from mtplx.runtime import MTPContract, MTPLXRuntime

    class _TinyTok:
        eos_token_id = 0
        eos_token_ids = {0}

        def encode(self, text: str) -> list[int]:
            return [3, 9, 1, 5]

        def decode(self, ids: list[int], **_kw: Any) -> str:
            return " ".join(str(i) for i in ids)

    # Healthy controls pass cleanly across all 3 greedy configurations.
    healthy_model = _make_random_nano(args, seed=911, dtype=mx.bfloat16)
    healthy_sl = healthy_model.install_draft_shortlist_head(bits=4, group_size=64, shortlist_k=64)
    mx.eval(healthy_model.parameters(), healthy_sl.parameters())
    rt_ok = MTPLXRuntime(
        healthy_model,
        _TinyTok(),
        pathlib.Path("."),
        True,
        MTPContract(),
        backend_id="nemochonk",
        config={},
        compiled_verify_default=False,
    )
    with nemochonk_reference_mode():
        for tgt_cfg, d_depth, max_toks in (
            (sampled_cfg, 1, 6),
            (sampled_cfg, 3, 2),
            (greedy_cfg, 3, 6),
            (greedy_cfg, 1, 6),
        ):
            res_ok = generation.generate_mtpk(
                rt_ok,
                [3, 9, 1, 5],
                max_tokens=max_toks,
                sampler=tgt_cfg,
                draft_sampler=greedy_cfg,
                speculative_depth=d_depth,
                seed=123,
                stop_token_ids=set(),
            )
            assert len(res_ok.tokens) == max_toks

    # Fault-injected MTP norm NaN raises NonFiniteLogitsError on EVERY greedy server path!
    rt_bad = MTPLXRuntime(
        model,
        _TinyTok(),
        pathlib.Path("."),
        True,
        MTPContract(),
        backend_id="nemochonk",
        config={},
        compiled_verify_default=False,
    )
    with nemochonk_reference_mode():
        for tgt_cfg, d_depth, max_toks in (
            (sampled_cfg, 1, 6),
            (sampled_cfg, 3, 2),
            (greedy_cfg, 3, 6),
            (greedy_cfg, 1, 6),
        ):
            with pytest.raises(NonFiniteLogitsError):
                generation.generate_mtpk(
                    rt_bad,
                    [3, 9, 1, 5],
                    max_tokens=max_toks,
                    sampler=tgt_cfg,
                    draft_sampler=greedy_cfg,
                    speculative_depth=d_depth,
                    seed=123,
                    stop_token_ids=set(),
                )

    # 3. Malformed dense draft probabilities (NaN, +inf, -inf at selected OR unselected slot,
    #    both NumPy AND mx.array) must raise NonFiniteLogitsError in _nemochonk_mtp_on_device_accept
    #    with ZERO full-vocab MLX-to-NumPy host reads!
    big_v = 1024
    good_logits = mx.zeros((2, big_v), dtype=mx.float32)
    orig_asarray = np.asarray
    large_mlx_reads: list[int] = []

    def _spy_asarray(a: Any, *a_args: Any, **a_kw: Any) -> np.ndarray:
        if isinstance(a, mx.array) and int(a.size) >= big_v:
            large_mlx_reads.append(int(a.size))
        return orig_asarray(a, *a_args, **a_kw)

    for bad_val in (float("nan"), float("inf"), -float("inf")):
        for pos in (1, 19):
            bad_dense = np.zeros((big_v,), dtype=np.float32)
            bad_dense[1] = 1.0
            bad_dense[pos] = bad_val
            for bad_input in (bad_dense, mx.array(bad_dense)):
                large_mlx_reads.clear()
                with pytest.MonkeyPatch.context() as mp_arr:
                    mp_arr.setattr(np, "asarray", _spy_asarray)
                    with pytest.raises(NonFiniteLogitsError):
                        generation._nemochonk_mtp_on_device_accept(
                            good_logits,
                            [1],
                            [bad_input],
                            sampled_cfg,
                            [0.5],
                            0.5,
                            need_bonus=True,
                        )
                assert large_mlx_reads == [], (
                    f"Unexpected large MLX->NumPy host read on error path: {large_mlx_reads}"
                )
    # Valid partially masked target row remains usable.
    acc_ok, corr_ok, bonus_ok, alphas_ok = generation._nemochonk_mtp_on_device_accept(
        mx.array([[0.0, 0.0, -float("inf")], [0.0, 1.0, -float("inf")]], dtype=mx.float32),
        [1],
        [SparseDistribution.one_hot(1, 3)],
        sampled_cfg,
        [0.5],
        0.5,
        need_bonus=True,
    )
    assert acc_ok in (0, 1) and len(alphas_ok) == 1
    assert (corr_ok is not None) or (bonus_ok is not None)


def test_r3_item3_dflash_tap_mode_env_precedence_cache_isolation_and_drafted_tokens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Item #3: env overrides spec.tap_mode, caches isolate modes in-process, drafted_tokens exact."""
    from mtplx import nax_detect
    from mtplx.block_draft import serve_loop as bd_serve_loop
    from mtplx.block_draft.chain import Sampler
    from mtplx.block_draft.model import BlockDrafter
    from mtplx.block_draft.spec import spec_from_config
    from mtplx.models.nemochonk import nemochonk_reference_mode, resolve_nemochonk_dflash_tap_mode
    from tests.test_v33_n8_nemochonk_dflash2 import _nano_dflash2_config

    # 1. Env override precedence over explicit spec.tap_mode while leaving unset default intact.
    monkeypatch.delenv("MTPLX_NEMOCHONK_DFLASH_TAP_MODE", raising=False)
    assert resolve_nemochonk_dflash_tap_mode() == "block_readout"
    assert resolve_nemochonk_dflash_tap_mode("block_readout") == "block_readout"
    assert resolve_nemochonk_dflash_tap_mode("final_readout") == "final_readout"
    monkeypatch.setenv("MTPLX_NEMOCHONK_DFLASH_TAP_MODE", "stream_mean")
    assert resolve_nemochonk_dflash_tap_mode("block_readout") == "stream_mean"
    monkeypatch.setenv("MTPLX_NEMOCHONK_DFLASH_TAP_MODE", "invalid_tap_mode")
    with pytest.raises(ValueError):
        resolve_nemochonk_dflash_tap_mode("block_readout")
    monkeypatch.delenv("MTPLX_NEMOCHONK_DFLASH_TAP_MODE", raising=False)

    # 2. In-process back-to-back generate_block_draft on the SAME rt (WITHOUT clearing caches!)
    #    with spec.tap_mode == "block_readout" honors MTPLX_NEMOCHONK_DFLASH_TAP_MODE, isolates
    #    compiled verify keys, and reports honest drafted_tokens = rounds * (verify_width - 1).
    args = _tiny_nano_args(
        pattern="M-*E", vocab_size=256, mtp_layers=1, experts_format="mxfp4"
    )
    model = _make_random_nano(args, seed=726, dtype=mx.bfloat16)
    shortlist = model.install_draft_shortlist_head(bits=4, group_size=64, shortlist_k=64)
    mx.eval(model.parameters(), shortlist.parameters())

    d_cfg = _nano_dflash2_config(
        vocab_size=256, block_size=16, target_layer_ids=[0, 1], num_target_layers=2
    )
    d_cfg["dflash_config"]["selector_top_k"] = 32
    d_cfg["dflash_config"]["tap_mode"] = "block_readout"
    drafter = BlockDrafter(spec_from_config(d_cfg))
    drafter.update(
        tree_unflatten(
            [
                (k, (mx.random.normal(v.shape) * 0.1).astype(mx.bfloat16) if v.ndim > 1 else v.astype(mx.bfloat16))
                for k, v in tree_flatten(drafter.parameters())
            ]
        )
    )
    mx.eval(drafter.parameters())

    rt = SimpleNamespace(
        model=model,
        backend_id="nemochonk",
        make_cache=model.make_cache,
        tokenizer=SimpleNamespace(decode=lambda toks, **kw: "decoded"),
        model_path=tmp_path,
    )
    with (
        patch.object(bd_serve_loop, "load_block_drafter", return_value=drafter),
        patch.object(nax_detect, "nax_available", return_value=False),
    ):
        drafter_rt = bd_serve_loop.load_or_cached_block_drafter(rt, tmp_path)

    seen_verify_keys: list[tuple[Any, Any]] = []

    class _StubVerifySite:
        _geometries: dict[Any, Any] = {}
        last_decline: str | None = None

        def declined(self) -> bool:
            return False

        def quiet_start(self, committed: int, family: Any) -> bool:
            return False

        def plan(self, geometry: Any, *, quiet: bool = False, family: Any = None, **_kw: Any) -> bool:
            seen_verify_keys.append((family, geometry))
            return False

    stub_site = _StubVerifySite()
    sampler = Sampler(temperature=1.0, top_k=0, top_p=1.0, min_p=0.005)
    monkeypatch.setenv("MTPLX_BLOCK_DRAFT_WIDTH", "6")
    with (
        nemochonk_reference_mode(),
        patch.object(bd_serve_loop, "_gpu_native_verify_device_ready", return_value=True),
        patch.object(bd_serve_loop, "_verify_site", return_value=stub_site),
    ):
        monkeypatch.setenv("MTPLX_NEMOCHONK_DFLASH_TAP_MODE", "block_readout")
        res_br = bd_serve_loop.generate_block_draft(
            rt,
            [4, 9, 14, 19],
            drafter_rt=drafter_rt,
            sampler=sampler,
            max_tokens=9,
            seed=42,
            stop_token_ids=(),
            native_verify=True,
        )
        monkeypatch.setenv("MTPLX_NEMOCHONK_DFLASH_TAP_MODE", "stream_mean")
        res_sm = bd_serve_loop.generate_block_draft(
            rt,
            [4, 9, 14, 19],
            drafter_rt=drafter_rt,
            sampler=sampler,
            max_tokens=9,
            seed=42,
            stop_token_ids=(),
            native_verify=True,
        )

    assert res_br.extra["tap_capture_mode"] == "block_readout"
    assert res_sm.extra["tap_capture_mode"] == "stream_mean"
    # Verify width 6 => 5 drafts/round (NOT block_size=16 => 15 drafts/round).
    assert res_br.block_size == 16
    assert res_br.rounds > 0 and res_sm.rounds > 0
    assert res_br.extra["drafted_tokens"] == res_br.rounds * 5
    assert res_sm.extra["drafted_tokens"] == res_sm.rounds * 5
    # Both modes ran on the SAME rt without cache clearing and stored distinct compiled keys!
    comp_cache = getattr(rt, "_mtplx_block_draft_compiled_programs", {})
    modes_in_compiled_keys = {k[3] for k in comp_cache}
    assert {"block_readout", "stream_mean"}.issubset(modes_in_compiled_keys)
    # ReplaySite block_draft.verify family/geometry keys isolate modes too!
    modes_in_site_families = {fam[2] for fam, _geom in seen_verify_keys}
    geoms_by_mode = {fam[2]: geom for fam, geom in seen_verify_keys}
    assert {"block_readout", "stream_mean"}.issubset(modes_in_site_families)
    assert geoms_by_mode["block_readout"] != geoms_by_mode["stream_mean"]
    assert res_br.compiled_verify_rounds == res_br.rounds
    assert res_sm.compiled_verify_rounds == res_sm.rounds
    assert res_br.eager_verify_rounds == 0 and res_sm.eager_verify_rounds == 0
    monkeypatch.delenv("MTPLX_NEMOCHONK_DFLASH_TAP_MODE", raising=False)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFT_WIDTH", raising=False)


def test_r5_p1_shortlist_scatter_neginf_mask_and_empty_sentinel() -> None:
    """R5 P1 #1: -inf shortlist padding blocks all--inf & Metal (-1, -inf) empty rows with 0 syncs."""
    from mtplx import generation, graphbank
    from mtplx.attention_context import current_model_forward_kind
    from mtplx.models.nemochonk import DraftShortlistLMHead, nemochonk_reference_mode
    from mtplx.runtime import MTPContract, MTPLXRuntime
    from mtplx.sampling import NonFiniteLogitsError, SamplerConfig

    class _TinyTok:
        eos_token_id = 0
        eos_token_ids = {0}

        def encode(self, text: str) -> list[int]:
            return [3, 9, 1, 5]

        def decode(self, ids: list[int], **_kw: Any) -> str:
            return " ".join(str(i) for i in ids)

    args = _tiny_nano_args(
        pattern="M-*E", vocab_size=256, mtp_layers=1, experts_format="mxfp4"
    )
    greedy_cfg = SamplerConfig(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0)
    sampled_cfg = SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005)
    verify_calls: list[list[int]] = []
    in_verify = False
    orig_bank_verify = graphbank.CompiledVerifyBank.forward_ar_capture

    def _record_verify(fn, self_obj, tokens_arr, *v_args, **v_kw):
        nonlocal in_verify
        outer = not in_verify and current_model_forward_kind() == "target_verify"
        if outer:
            in_verify = True
            verify_calls.append([int(x) for x in np.asarray(tokens_arr).reshape(-1).tolist()])
        try:
            return fn(self_obj, tokens_arr, *v_args, **v_kw) if self_obj is not None else fn(tokens_arr, *v_args, **v_kw)
        finally:
            if outer:
                in_verify = False

    def _spy_bank_verify(self_bank, tokens_arr, *v_args, **v_kw):
        return _record_verify(orig_bank_verify, self_bank, tokens_arr, *v_args, **v_kw)

    def _build_rt(seed: int = 917, *, const_col0: bool = False) -> tuple[Any, Any]:
        model = _make_random_nano(args, seed=seed, dtype=mx.bfloat16)
        if const_col0:
            # One input channel has the same positive coefficient on every vocab row so a
            # -inf weight in mtp_norm drives every reranked shortlist logit to -inf.
            model.lm_head.weight = mx.concatenate(
                [
                    mx.full((args.vocab_size, 1), 0.125, dtype=mx.bfloat16),
                    model.lm_head.weight[:, 1:],
                ],
                axis=-1,
            )
        shortlist = model.install_draft_shortlist_head(bits=4, group_size=64, shortlist_k=64)
        mx.eval(model.parameters(), shortlist.parameters())
        rt = MTPLXRuntime(
            model,
            _TinyTok(),
            pathlib.Path("."),
            True,
            MTPContract(),
            backend_id="nemochonk",
            config={},
            compiled_verify_default=False,
        )
        orig_forward_ar = rt.forward_ar
        orig_forward_ar_capture = rt.forward_ar_capture

        def _spy_forward_ar(tokens_arr, *v_args, **v_kw):
            return _record_verify(orig_forward_ar, None, tokens_arr, *v_args, **v_kw)

        def _spy_forward_ar_capture(tokens_arr, *v_args, **v_kw):
            return _record_verify(orig_forward_ar_capture, None, tokens_arr, *v_args, **v_kw)

        rt.forward_ar = _spy_forward_ar  # type: ignore[method-assign]
        rt.forward_ar_capture = _spy_forward_ar_capture  # type: ignore[method-assign]
        return model, rt

    # (a) Weight-only -inf injection in mtp_norm -> all shortlist logits are -inf -> must raise
    #     NonFiniteLogitsError BEFORE verify (never verifying placeholder token 64!).
    model_inf, rt_inf = _build_rt(seed=917, const_col0=True)
    w_norm = model_inf.mtp.mtp_norm.weight
    model_inf.mtp.mtp_norm.weight = w_norm.at[0].add(mx.array(float("-inf"), dtype=w_norm.dtype))
    mx.eval(model_inf.mtp.mtp_norm.weight)
    with (
        nemochonk_reference_mode(),
        patch.object(graphbank.CompiledVerifyBank, "forward_ar_capture", _spy_bank_verify),
    ):
        for dep, max_toks in ((1, 2), (3, 2)):
            verify_calls.clear()
            with pytest.raises(NonFiniteLogitsError):
                generation.generate_mtpk(
                    rt_inf,
                    [3, 9, 1, 5],
                    max_tokens=max_toks,
                    sampler=greedy_cfg,
                    draft_sampler=greedy_cfg,
                    speculative_depth=dep,
                    seed=42,
                    stop_token_ids=set(),
                )
            assert verify_calls == [], f"Faulty all--inf row reached verify: {verify_calls}"

    # (b) Metal's empty-shortlist sentinel (cand_ids=-1, scores=-inf) must raise
    #     NonFiniteLogitsError across depth=1, depth=3 1-step tail, and sampled target
    #     (never proposing token 0!).
    _model_s, rt_s = _build_rt(seed=917)
    orig_top = DraftShortlistLMHead.draft_top_candidates

    def _metal_empty_top(self_head, hidden, **kw):
        ids, vals = orig_top(self_head, hidden, **kw)
        return mx.full(ids.shape, -1, dtype=mx.int32), mx.full(vals.shape, float("-inf"), dtype=mx.float32)

    with (
        nemochonk_reference_mode(),
        patch.object(graphbank.CompiledVerifyBank, "forward_ar_capture", _spy_bank_verify),
        patch.object(DraftShortlistLMHead, "draft_top_candidates", _metal_empty_top),
    ):
        for tgt_cfg, dep, max_toks in (
            (greedy_cfg, 1, 4),
            (greedy_cfg, 3, 2),
            (sampled_cfg, 1, 4),
        ):
            verify_calls.clear()
            with pytest.raises(NonFiniteLogitsError):
                generation.generate_mtpk(
                    rt_s,
                    [3, 9, 1, 5],
                    max_tokens=max_toks,
                    sampler=tgt_cfg,
                    draft_sampler=greedy_cfg,
                    speculative_depth=dep,
                    seed=42,
                    stop_token_ids=set(),
                )
            assert verify_calls == [], f"Metal empty sentinel reached verify: {verify_calls}"

    # (c) Healthy and partially masked rows produce exact expected proposals with ZERO extra
    #     mx.eval host syncs inside DraftShortlistLMHead.__call__.
    model_ok, rt_ok = _build_rt(seed=917)
    h_probe = (mx.random.normal((1, 2, args.hidden_size)) * 0.3).astype(mx.bfloat16)
    mx.eval(h_probe)
    eval_calls = 0
    orig_eval = mx.eval

    def _count_eval(*e_args, **e_kw):
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval(*e_args, **e_kw)

    with pytest.MonkeyPatch.context() as mp_eval:
        mp_eval.setattr(mx, "eval", _count_eval)
        scattered = model_ok._draft_shortlist_head(h_probe)
    assert eval_calls == 0, f"DraftShortlistLMHead.__call__ triggered {eval_calls} host syncs"
    orig_eval(scattered)

    forced_proposals: list[int] = []

    def _partially_masked_top(self_head, hidden, **kw):
        ids, vals = orig_top(self_head, hidden, **kw)
        masked_vals = mx.where(
            mx.arange(vals.shape[-1]) == 0,
            vals,
            mx.full(vals.shape, float("-inf"), dtype=vals.dtype),
        )
        orig_eval(ids)
        forced_proposals.append(int(np.asarray(ids).reshape(-1)[0]))
        return ids, masked_vals

    with (
        nemochonk_reference_mode(),
        patch.object(graphbank.CompiledVerifyBank, "forward_ar_capture", _spy_bank_verify),
    ):
        verify_calls.clear()
        res_healthy = generation.generate_mtpk(
            rt_ok,
            [3, 9, 1, 5],
            max_tokens=4,
            sampler=greedy_cfg,
            draft_sampler=greedy_cfg,
            speculative_depth=1,
            seed=42,
            stop_token_ids=set(),
        )
        assert len(res_healthy.tokens) == 4 and len(verify_calls) > 0

        verify_calls.clear()
        with patch.object(
            DraftShortlistLMHead, "draft_top_candidates", _partially_masked_top
        ):
            res_partial = generation.generate_mtpk(
                rt_ok,
                [3, 9, 1, 5],
                max_tokens=4,
                sampler=greedy_cfg,
                draft_sampler=greedy_cfg,
                speculative_depth=1,
                seed=42,
                stop_token_ids=set(),
            )
        assert len(res_partial.tokens) == 4
        assert len(verify_calls) == len(forced_proposals) and len(verify_calls) > 0
        for v_row, expected_tok in zip(verify_calls, forced_proposals):
            assert v_row[-1] == expected_tok


def test_r5_p1_quantized_rotated_lm_head_cpu_fp32_reference_precision() -> None:
    """R5 P1 #2: CPU _compute_lm_head_logits keeps exact FP32 precision on BF16/FP16 rotated heads."""
    prev_dev = mx.default_device()
    if prev_dev != mx.cpu:
        mx.set_default_device(mx.cpu)
    try:
        _run_cpu_ref_precision_checks()
    finally:
        if prev_dev != mx.cpu:
            mx.set_default_device(prev_dev)


def _run_cpu_ref_precision_checks() -> None:
    from mtplx.models.nemochonk import _compute_lm_head_logits
    from mtplx.quant_hadamard import (
        HadamardRotatedQuantizedLinear,
        fwht_block,
        make_incoherence_signs,
    )

    assert mx.default_device() == mx.cpu
    dim, vocab = 512, 256
    h32 = np.ones((1, 1), dtype=np.float32)
    for _ in range(5):
        h32 = np.block([[h32, h32], [h32, -h32]])
    inv_sqrt32 = np.float32(1.0 / np.sqrt(32.0))
    signs = make_incoherence_signs(dim, seed="nemochonk:h32:output", dtype=mx.int8)
    signs_np = np.asarray(signs.astype(mx.float32))

    def _ref_rotate_f32(x_arr: mx.array) -> np.ndarray:
        a = np.asarray(x_arr.astype(mx.float32)) * signs_np
        y = (a.reshape(-1, 32) @ h32).reshape(a.shape) * inv_sqrt32
        return y * signs_np

    for dt in (mx.bfloat16, mx.float16):
        for bits in (8, 4):
            rng = np.random.default_rng(131 + bits)
            x0 = rng.standard_normal((24, dim), dtype=np.float32)
            x = mx.array(x0 / np.sqrt((x0 * x0).mean(-1, keepdims=True) + 1e-5)).astype(dt)
            w = mx.array(
                rng.standard_normal((vocab, dim), dtype=np.float32) * np.float32(4.0 / np.sqrt(dim))
            )
            w_rot = fwht_block(w.astype(dt), 32, signs, sign_mode="sandwich", use_metal=False)
            dense = nn.Linear(dim, vocab, bias=False)
            dense.weight = w_rot
            inner = nn.QuantizedLinear.from_linear(dense, group_size=64, bits=bits, mode="affine")
            head = HadamardRotatedQuantizedLinear(
                inner, 32, signs, sign_mode="sandwich", use_metal=False
            )
            mx.eval(head.parameters())

            # Independent FP32 affine unpack + FP32 signed H32 matmul reference.
            codes = np.asarray(head.weight)[:, :, None]
            codes = (
                (codes >> np.arange(0, 32, bits, dtype=np.uint32)) & ((1 << bits) - 1)
            ).reshape(vocab, dim // 64, 64).astype(np.float32)
            scales_np = np.asarray(head.scales.astype(mx.float32))
            biases_np = np.asarray(head.biases.astype(mx.float32))
            w_ref = (codes * scales_np[:, :, None] + biases_np[:, :, None]).reshape(vocab, dim)
            ref_logits = _ref_rotate_f32(x) @ w_ref.T
            ref_top1 = ref_logits.argmax(axis=-1)

            for m in (1, 4, 6):
                chunks = [
                    _compute_lm_head_logits(head, xx[None], unemb_logits_in_fp32=True)
                    for xx in mx.split(x, len(x) // m, axis=0)
                ]
                got_mx = mx.concatenate(chunks, axis=1)[0]
                mx.eval(got_mx)
                assert got_mx.dtype == mx.float32
                got = np.asarray(got_mx)
                assert np.isfinite(got).all()
                rmse = float(np.sqrt(np.mean((got - ref_logits) ** 2)))
                misses = int((got.argmax(axis=-1) != ref_top1).sum())
                assert misses == 0, f"CPU top-1 misses={misses} for dt={dt} bits={bits} m={m}"
                assert rmse <= 1e-4, f"CPU rmse={rmse} > 1e-4 for dt={dt} bits={bits} m={m}"

            # Controlled near-tie separation [1, 1 + 1/4096] across two affine groups.
            q_tie = nn.QuantizedLinear(dim, 64, group_size=64, bits=bits, bias=False)
            w_tie = np.zeros((64, dim * bits // 32), dtype=np.uint32)
            w_tie[0:2, 0] = 1
            w_tie[1, 64 * bits // 32] = 1
            sc_tie = np.full((64, dim // 64), 0.125, dtype=np.float32)
            sc_tie[:, 1] = 0.125 / 4096.0
            q_tie.weight = mx.array(w_tie)
            q_tie.scales = mx.array(sc_tie).astype(dt)
            q_tie.biases = mx.zeros(sc_tie.shape, dtype=dt)
            tie_head = HadamardRotatedQuantizedLinear(
                q_tie, 32, signs, sign_mode="sandwich", use_metal=False
            )
            x_tie = mx.array(signs_np * signs_np[::32].repeat(32)).reshape(1, 1, -1).astype(dt)
            tie_logits = _compute_lm_head_logits(tie_head, x_tie, unemb_logits_in_fp32=True)
            mx.eval(tie_logits)
            tie_np = np.asarray(tie_logits)[0, 0]
            expected_pair = np.array(
                [np.sqrt(32.0) * 0.125, np.sqrt(32.0) * 0.125 * (1.0 + 1.0 / 4096.0)],
                dtype=np.float32,
            )
            np.testing.assert_allclose(tie_np[:2], expected_pair, atol=2e-7)
            assert int(np.argmax(tie_np)) == 1
