"""Exercise the model-bound launch cuts together on the production hybrid verify bank."""
from dataclasses import replace
import json

import mlx.core as mx
import pytest

from mtplx import graphbank
from mtplx.attention_context import attention_phase
from mtplx.attention_split import configure_split_full_attention
from mtplx.dense_mrope import configure_dense_mrope, dense_mrope_scope
from mtplx.engine import runtime, sites_qwen35
from mtplx.engine.site import compare_structure
from mtplx.kernels import expert_block, launch_cuts, verify_cut
from mtplx.kernels.first_use import ProofCache
from mtplx.mtp_patch import MTPContract
from mtplx.runtime import MTPLXRuntime
from tests import dense_mrope_synth as images
from tests.a3b_tiny_synth import tiny_model_with_draft_head
from test_qwen35_verify_site import FAMILY, GREEDY, SEED, _RoundTap, _Tokenizer, _image_turn


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_four_and_eight_row_image_verifies_make_the_same_program_twice(tmp_path, monkeypatch, dtype):
    if not runtime.available():
        pytest.skip(runtime.unavailable())
    runtime.engine()  # Observe every pipeline, including those compiled during installation.
    monkeypatch.setenv(launch_cuts.ENV, "a," + ",".join((
        "+recurrent_rows", "+residual_norm", "+verify_qk_norm", "+verify_qk_rotary",
        "+verify_attention_projections", "+verify_expert_widths", "+verify_expert_grids",
        "+recurrent_projections", "+verify_wide_attention", "+verify_head_offsets", "+verify_history_rows",
        "+draft_input_norms", "+exact_draft_step", "+exact_proposal_chain", "+verify_token_embedding",
    )))
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY_PREWARM", "0")
    monkeypatch.setattr(graphbank, "_compiled_verify_bits_gate_ok", lambda _: True)
    rope = dict(images.rope_parameters(), mrope_section=[11, 11, 10])
    model = tiny_model_with_draft_head(
        tmp_path, head_dim=256, num_attention_heads=4, num_key_value_heads=1,
        linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=128,
        linear_value_head_dim=128, tie_word_embeddings=False, rope_parameters=rope,
    )
    model.set_dtype(dtype)
    config = json.loads((tmp_path / "config.json").read_text())
    config["vision_config"] = {"spatial_merge_size": 2}
    configure_split_full_attention(model)
    assert configure_dense_mrope(model, config).installed
    rt = MTPLXRuntime(model, _Tokenizer(), tmp_path, True, MTPContract())
    expert_block.install(model, include_draft=True)
    checks = ProofCache(None, None)
    # Exercise each passing arithmetic path independently of this test's timing window.
    decide = checks.decide
    monkeypatch.setattr(checks, "decide", lambda name, shape, prove, *, race=None:
                        decide(name, shape, prove, race=(lambda _: (200, 100)) if race else None))
    verify_cut.install_hybrid(rt, config, tmp_path, proofs=checks)
    site = sites_qwen35.verify_site(rt)
    observe = site._one_program
    compared = set()

    def compare(entry, ir):
        first = entry.ir
        assert [s.kernel_name for s in first.steps] == [s.kernel_name for s in ir.steps]
        assert compare_structure(first, ir) is None
        compared.add(ir.inputs[0].shape[1])
        return observe(entry, ir)

    monkeypatch.setattr(site, "_one_program", compare)
    state = images.position_state()
    with dense_mrope_scope(state):
        cache = rt.make_cache()
        logits, hidden = rt.forward_ar(mx.array([images.PROMPT]), cache=cache, return_hidden=True)
        mx.eval(logits, hidden)
        bank = graphbank.CompiledVerifyBank(rt, max_verify_len=8, request_max_tokens=256,
                                             capture_backend="linear_gdn_from_conv_tape", rope_delta=state.delta)
        with attention_phase("decode_verify"):
            for width in (4, 8):
                for j in range(15):
                    ids = mx.arange(j, j + width).reshape(1, width)
                    result = bank.forward_ar_capture(ids, cache=cache, return_hidden=True,
                                                     hidden_variant="post_norm", committed_count=64)
                    mx.eval(result)
    assert compared == {4, 8}
    assert site.counters["rests"] == 0
    assert site.report()["programs_refused"] == {}
    assert bank.stats["fallback_calls"] == 0
    assert site.counters["native"] > 0

    # Distinct runtimes have distinct compiled traces. Both see the same
    # weights, image features, request seed and recurrent tape contract.
    from mtplx.generation import generate_mtpk
    from mtplx.session_bank import SessionBank

    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "1")
    control = MTPLXRuntime(model, _Tokenizer(), tmp_path, True, MTPContract())
    tap = _RoundTap(monkeypatch)
    prompt, splice = _image_turn()
    follow = [*prompt, 20, 21, 22, 23]

    def turn(runtime, ids, sampler, bank):
        result = generate_mtpk(
            runtime, ids, max_tokens=32, sampler=sampler, draft_sampler=sampler, seed=SEED,
            speculative_depth=3, stop_token_ids=set(), mtp_cache_policy="persistent",
            mtp_history_policy="committed", verify_strategy="capture_commit", verify_core="linear-gdn-from-conv-tape",
            vision_splice=replace(splice, dense_mrope=images.position_state(ids)), session_bank=bank,
            session_id="image", session_template_hash="t", session_draft_head_identity="d",
            session_policy_fingerprint="p", commit_prompt_state_to_bank=True,
        )
        return result, tap.take()

    for sampler in (GREEDY, FAMILY):
        before_bank, after_bank = SessionBank(), SessionBank()
        with monkeypatch.context() as off:
            off.setenv(launch_cuts.ENV, "0")
            off.setenv("MTPLX_NATIVE_ENGINE", "0")
            reference = [turn(control, ids, sampler, before_bank) for ids in (prompt, follow)]
        for ids, (original, stock_rounds) in zip((prompt, follow), reference):
            current, rounds = turn(rt, ids, sampler, after_bank)
            assert current.tokens == original.tokens
            assert rounds == stock_rounds and rounds
            assert current.stats.accepted_by_depth == original.stats.accepted_by_depth
            assert current.stats.cached_tokens == original.stats.cached_tokens == (0 if ids is prompt else len(prompt))
            native = current.stats.graphbank["compiled_verify"]["native_engine"]
            assert native["native"] > 0 and native.get("rests", 0) == 0

    # The diagnostic eager verifier keeps the same greedy result on a cold image.
    with monkeypatch.context() as direct:
        direct.setenv("MTPLX_COMPILED_VERIFY", "0")
        using_cuts, _ = turn(rt, prompt, GREEDY, None)
        direct.setenv(launch_cuts.ENV, "0")
        stock, _ = turn(control, prompt, GREEDY, None)
        assert using_cuts.tokens == stock.tokens
        assert using_cuts.stats.accepted_by_depth == stock.stats.accepted_by_depth
