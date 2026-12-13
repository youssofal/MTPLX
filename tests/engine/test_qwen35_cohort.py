"""Exercise the native owner pump against the ordinary solo generator."""

from types import SimpleNamespace

import pytest

from mtplx.batching.cohort_cache import CohortKV
from mtplx.engine import cohort_qwen35, runtime as engine
from mtplx.generation import generate_mtpk
from mtplx.kernels import expert_block
from mtplx.mtp_patch import MTPContract
from mtplx.runtime import MTPLXRuntime
from mtplx.sampling import SamplerConfig
from mtplx.server.mtp_batch import MTPBatchGenerationService, MTPBatchJob
from tests.a3b_tiny_synth import tiny_model_with_draft_head


@pytest.fixture
def live_memory(monkeypatch):
    from mtplx import system_memory
    # The default suite simulates an unreadable host. These bounded GPU checks must pass real admission.
    monkeypatch.setattr(system_memory, "_reader", system_memory._read_kernel)


@pytest.mark.skipif(not engine.available(), reason="requires the native Metal module")
@pytest.mark.parametrize(("depth", "core", "temperature", "ranked", "group_experts"), [
    (1, "stock", 0.0, False, True),
    (3, "linear-gdn-from-conv-tape", 0.0, False, True),
    (3, "linear-gdn-from-conv-tape", 0.6, False, True),
    pytest.param(3, "linear-gdn-from-conv-tape", 0.6, True, True, id="ranked-proposals"),
    pytest.param(3, "linear-gdn-from-conv-tape", 0.0, False, False, id="independent-experts"),
])
def test_four_streams_keep_their_solo_tokens_and_commit_boundaries(tmp_path, monkeypatch, live_memory,
                                                                 depth, core, temperature, ranked, group_experts):
    import mlx.core as mx
    from mtplx.dense_mrope import configure_dense_mrope
    from mtplx.engine import site
    from mtplx.artifacts import load_config
    from mtplx.kernels import draft_input_norms, launch_cuts, recurrent_rows, residual_norm, token_embedding
    from mtplx.vision.splice import VisionSplice
    from tests import dense_mrope_synth as vision

    shared_cuts = depth == 3 and temperature == 0
    cuts = "a,+cohort_verify,+recurrent_rows"
    if shared_cuts:
        cuts += f",+{draft_input_norms.CUT},+{residual_norm.CUT},+{token_embedding.CUT}"
        cuts += ",+verify_attention_projections,+verify_head_offsets"
    if not group_experts:
        cuts += f",-{expert_block.CUT}"
    monkeypatch.setenv(launch_cuts.ENV, cuts)
    comparisons = []
    structural_check = site.compare_structure
    def check_recordings(first, second, **kwargs):
        reason = structural_check(first, second, **kwargs)
        if first.name.startswith("qwen35.cohort.verify") and first.inputs[0].shape == (4, depth + 1):
            comparisons.append(reason)
        return reason
    monkeypatch.setattr(site, "compare_structure", check_recordings)
    model = tiny_model_with_draft_head(
        tmp_path,
        max_position_embeddings=8192,
        hidden_size=512,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        tie_word_embeddings=False,
        num_attention_heads=8 if shared_cuts and group_experts else 2,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=128, linear_value_head_dim=128,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
    )
    assert configure_dense_mrope(model, vision.pack_config(model_type="qwen3_5_moe")).installed
    if ranked:
        text = model.language_model
        full = text.model.embed_tokens.as_linear if text.args.tie_word_embeddings else text.lm_head
        ids = mx.arange(1, text.args.vocab_size, 2)
        def reduced(hidden):
            return full(hidden)[..., ids]
        text._mtplx_frspec_draft_head = text._mtplx_draft_lm_head = reduced
        text._mtplx_frspec_ids = ids
        text._mtplx_frspec_full_vocab = text.args.vocab_size
    tokenizer = SimpleNamespace(eos_token_id=255, decode=lambda ids: " ".join(map(str, ids)))
    rt = MTPLXRuntime(
        model=model,
        tokenizer=tokenizer,
        model_path=tmp_path,
        mtp_enabled=True,
        contract=MTPContract(),
    )
    expert_block.install(model)
    if shared_cuts:
        from mtplx.attention_split import configure_split_full_attention
        from mtplx.kernels.cohort_verify import install_output_projections

        # Correctness of the selected layout is deterministic. The production
        # store also races the two forms on the user's GPU.
        exact = SimpleNamespace(decide=lambda cut, shape, prove, **options: prove())
        configure_split_full_attention(model)
        install_output_projections(model.language_model, depth + 1, exact)
        draft_input_norms.install(model.language_model.mtp, exact)
        residual_norm.install(model.language_model.model.layers, exact, streams=4, row_widths=(depth+1,))
        token_embedding.install(SimpleNamespace(text=model.language_model, config=load_config(tmp_path), proofs=exact))
    if depth == 3:
        recurrent_rows.install(model)
    lane = cohort_qwen35.install(rt, speculative_depth=depth, capture_backend=core)
    service = MTPBatchGenerationService(SimpleNamespace(), lane=lane, auto_schedule=False)
    sampler = SamplerConfig(temperature=temperature, top_p=.95, top_k=20)
    jobs = [
        MTPBatchJob(
            request_id=str(i),
            prompt_ids=[1, 2, 11 + i] * (4 + i),
            max_tokens=36 + i,
            sampler=sampler,
            draft_sampler=sampler,
            seed=11 + i,
            stop_token_ids=set(),
            token_callback=None,
            compatibility_key="same_model",
            generation_limits={},
            solo_runner=None,
            capture_final_state=True,
            cancel_error=lambda job: RuntimeError("cancelled " + job.request_id),
        )
        for i in range(5 if depth == 1 else 4)
    ]
    invalid = jobs.pop() if depth == 1 else None
    if invalid is not None:
        def invalid_prompt(*args, **kwargs):
            raise ValueError("invalid request prefill")
        invalid.prepare_prompt = invalid_prompt
    jobs[0].request_id = jobs[1].request_id = "retry-hint"
    jobs[3].prompt_ids = [*vision.PROMPT, *jobs[3].prompt_ids]
    jobs[3].vision_splice = VisionSplice(
        image_pad_token_id=vision.PAD,
        embeddings=mx.random.normal((6, 512), key=mx.random.key(519)).astype(mx.bfloat16),
        image_digests=(314,), pad_counts=(6,), image_grids=(vision.GRID,),
        dense_mrope=vision.position_state(jobs[3].prompt_ids),
    )
    solo = [
        generate_mtpk(
            rt,
            job.prompt_ids,
            max_tokens=job.max_tokens,
            sampler=sampler,
            draft_sampler=sampler,
            speculative_depth=depth,
            verify_core=core,
            seed=job.seed,
            mtp_cache_policy="persistent",
            mtp_history_policy="committed",
            verify_strategy="capture_commit",
            stop_token_ids=set(),
            vision_splice=job.vision_splice,
        )
        for job in jobs
    ]
    jobs[3].vision_splice.reset()

    def admit(_tokens):
        if invalid is not None and not invalid.finalize_owner_accepted:
            service.submit(invalid)
        if not jobs[3].finalize_owner_accepted:
            service.submit(jobs[3])

    def cancel(_tokens):
        if len(jobs[1].tokens) == 24:
            jobs[1].cancel_event.set()

    jobs[0].token_callback = admit
    jobs[1].token_callback = cancel
    for job in jobs[:3]:
        service.submit(job)
    assert service.pump_once()
    for i, job in enumerate(jobs):
        if i == 1:
            with pytest.raises(RuntimeError, match="cancelled retry-hint"):
                job.future.result(timeout=5)
            assert job.tokens == solo[i].tokens[:24]
        else:
            result = job.future.result(timeout=5)
            assert result["tokens"] == solo[i].tokens
            for key in ("accepted_drafts", "rejected_drafts", "drafted_tokens"):
                assert result["stats"][key] == getattr(solo[i].stats, key)
            route = result["stats"]["native_cohort"]
            assert route["features"]["verify"]["support_reads_in_program"] > 0
            assert bool(route["features"]["verify"].get("native_grouped_rounds")) == group_experts
            assert route["verify_share"] == route["verify"]["native"] / sum(result["stats"]["native_verify_widths"].values())
            shared_cut = "cohort_verify" if group_experts else residual_norm.CUT
            assert 0 < route["verify_cut_rounds"][shared_cut] <= route["verify"]["native"]
            rounds = sum(result["stats"]["native_verify_widths"].values())
            assert all(count <= rounds for reasons in route.get("verify_cut_refusals", {}).values() for count in reasons.values())
            state = result["_final_state"]
            assert state.safe_to_commit
            offsets = [entry.offset for entry in state.final_trunk_cache if hasattr(entry, "keys")]
            assert offsets and set(offsets) == {len(job.prompt_ids) + len(solo[i].tokens)}
    if invalid is not None:
        with pytest.raises(ValueError, match="invalid request prefill"):
            invalid.future.result(timeout=5)
        assert invalid.request_observability["native_cohort_error_after_tokens"] == 0
    stats = service.snapshot()
    if shared_cuts:
        assert stats["native_phase_features"]["draft"]["native_shared_input_norm_rounds"] > 0
        entries = [e for e in lane.native_programs[0].site._entries.values() if e.native_runs and e.ir.inputs[0].shape == (4, depth+1)]
        assert any(e.cut_dispatches.get(token_embedding.CUT) == 1
                   and e.cut_dispatches.get(residual_norm.CUT) == len(model.language_model.model.layers) for e in entries)
        attention = model.language_model.model.layers[-1].self_attn.o_proj
        attention_bound = depth + 1 in getattr(attention, "_mtplx_cohort_output_rows", {})
        if group_experts:
            assert attention_bound
        elif not attention_bound:
            assert any("cohort_attention_output" in why for why in launch_cuts.report()["verify_attention_projections"]["declined"])
        assert any([e.cut_dispatches.get(name, 0) for name in
                    ("cohort_recurrent_output", "cohort_attention_output", "cohort_vocabulary_output")] == [3, int(attention_bound), 1]
                   for e in entries)
        assert stats["native_verify_cut_launches"]["cohort_recurrent_output"] > 0
    assert stats["native_verify_share"] == stats["native_phase_routes"]["verify"]["native"] / stats["target_verify_cycles"]
    assert sum(stats["native_phase_routes"]["verify"].values()) == stats["target_verify_cycles"]
    assert stats["native_verify_widths"][4] > 0 and stats["admissions_during_decode"] == 1 + (invalid is not None)
    assert stats["pending"] == stats["active"] == 0
    # A real replay must issue one command buffer for all the verified rows.
    report = lane.native_programs[0].site.report()
    assert report["native"] > 0 and report["command_buffers_per_run"] == 1
    assert comparisons and all(reason is None for reason in comparisons), comparisons


def test_shared_sampled_reads_preserve_every_solo_probability_and_draw():
    import mlx.core as mx
    import numpy as np
    from mtplx.batching.mtp_member import read_members
    from mtplx.fast_sampling import sparse_distributions_from_step_read, step_read_plan
    from mtplx.generation import _distribution_from_mlx_logits
    from mtplx.sampling import sample_from_distribution

    config = SamplerConfig(temperature=0.6, top_p=0.95, top_k=20)
    logits = mx.random.normal((4, 4, 512), key=mx.random.key(103)).astype(mx.bfloat16)
    plan = step_read_plan(config)
    assert plan is not None
    arrays = cohort_qwen35._device_read(plan)(logits)
    integrated = sparse_distributions_from_step_read(arrays, plan, logits, config)
    assert integrated is not None
    for stream, reads in enumerate(read_members(logits, config)):
        solo_rng, batch_rng = (np.random.default_rng(7 + stream) for _ in range(2))
        for row, got in enumerate(reads):
            want = _distribution_from_mlx_logits(logits[stream, row], config)
            assert np.array_equal(got.token_ids, want.token_ids)
            assert np.array_equal(got.probs, want.probs)
            assert np.array_equal(integrated[4*stream + row].token_ids, want.token_ids)
            assert np.array_equal(integrated[4*stream + row].probs, want.probs)
            assert sample_from_distribution(got, batch_rng) == sample_from_distribution(want, solo_rng)


@pytest.mark.skipif(not engine.available(), reason="requires the native Metal module")
def test_cohort_proposal_rows_match_ordinary_logits_and_reject_a_changed_hidden(tmp_path, monkeypatch):
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache
    from mtplx.a3b_mtp_batch import A3BMTPBatchInstallError
    from mtplx.attention_context import attention_phase
    from mtplx.batching.cohort_cache import merge_caches
    from mtplx.batching.mtp_member import _advance
    from mtplx.kernels import draft_step
    from mtplx.kernels.expert_block.products import same

    model = tiny_model_with_draft_head(tmp_path, hidden_size=512, head_dim=256)
    rt = MTPLXRuntime(model=model, tokenizer=None, model_path=tmp_path, mtp_enabled=True, contract=MTPContract())
    geometry, _, draft, _ = cohort_qwen35.bind(rt, capture_backend="stock")
    assert draft.draft_row is not None
    stocks, members, hidden = [], [], []
    for length in (32, 270):
        history = [mx.random.normal((1, 1, length, 256), key=mx.random.key(i)).astype(mx.bfloat16) for i in (3, 4)]
        stock, member = KVCache(), KVCache()
        for cache in (stock, member):
            cache.update_and_fetch(*history)
        stocks.append(stock)
        members.append(merge_caches([[member]], geometry))
        hidden.append(mx.random.normal((1, 1, 512), key=mx.random.key(length)).astype(mx.bfloat16))
    with attention_phase("ar_decode"):
        for depth in range(1, 4):
            token = mx.array([[depth + 17]], mx.int32)
            expected = [rt.draft_mtp(h, token, mtp_cache=[c], return_hidden=True, mtp_depth=depth)
                        for h, c in zip(hidden, stocks, strict=True)]
            actual = cohort_qwen35.run_members(draft, [("draft", token, c, h) for c, h in zip(members, hidden, strict=True)])
            for i, ((logits, following), (want_logits, want_hidden)) in enumerate(zip(actual, expected, strict=True)):
                assert same(logits, want_logits) and same(following, want_hidden)
                _advance(members[i], 1, rewind=False)
                assert members[i][0].bounds == [stocks[i].offset]
                hidden[i] = following

    original = draft_step.program
    def changed_hidden(*args, **kwargs):
        logits, following, *state = original(*args, **kwargs)
        return logits, following + 1, *state
    monkeypatch.setattr(draft_step, "program", changed_hidden)
    with pytest.raises(A3BMTPBatchInstallError, match="ordinary draft hidden differ"):
        draft_step.cohort_forward(rt)


@pytest.mark.skipif(not engine.available(), reason="requires the native Metal module")
@pytest.mark.parametrize(("bits", "precision"), [(4, "bfloat16"), (6, "bfloat16"), (4, "float16"), (6, "float16")])
def test_one_native_verify_replays_different_member_widths_together(tmp_path, monkeypatch, live_memory, bits, precision):
    import mlx.core as mx
    from mtplx.attention_context import attention_phase
    from mtplx.batching.cohort_cache import merge_caches, reserve_member_cache
    from mtplx.batching.mtp_member import _advance
    from mtplx.engine.site import compare_outputs
    from mtplx.gdn_capture import commit_captured_prefix
    from mtplx.kernels import launch_cuts

    monkeypatch.setenv(launch_cuts.ENV, "a,+cohort_verify")
    def packing(path, layer):
        if not hasattr(layer, "to_quantized"):
            return False
        if path.endswith(("mlp.gate", "mlp.shared_expert_gate")):
            return {"group_size": 64, "bits": 8}
        return True

    exercise_growth = bits == 4 and precision == "bfloat16"
    core = "linear-gdn-from-conv-tape" if exercise_growth else "stock"
    model = tiny_model_with_draft_head(tmp_path, hidden_size=512, num_hidden_layers=2, full_attention_interval=2,
                                      weight_quantization={"bits": bits, "group_size":64, "class_predicate":packing},
                                      moe_intermediate_size=512,
                                      shared_expert_intermediate_size=512,
                                      linear_num_key_heads=2, linear_num_value_heads=4,
                                      linear_key_head_dim=128, linear_value_head_dim=128,
                                      layer_types=["linear_attention", "full_attention"])
    model.set_dtype(getattr(mx, precision))
    rt = MTPLXRuntime(model=model, tokenizer=None, model_path=tmp_path, mtp_enabled=True, contract=MTPContract())
    expert_block.install(model)
    geometry, verify, _, _ = cohort_qwen35.bind(rt, capture_backend=core)
    solo = cohort_qwen35.CohortProgram(rt, geometry, "verify", capture_backend=core)
    widths, keeps = (2, 4, 3, 2), (1, 3, 2, 2)

    def fresh(i):
        cache = rt.make_cache()
        with attention_phase("prefill"):
            mx.eval(rt.forward_ar(mx.array([[i+2] * (7+i)]), cache=cache))
        return merge_caches([cache], geometry)

    joint_caches, solo_caches = ([fresh(i) for i in range(4)] for _ in range(2))
    live_leaves = set()
    copy = cohort_qwen35.private_copy
    def copy_proof_operand(array):
        assert id(array) not in live_leaves, "the grouping proof copied request state"
        return copy(array)
    monkeypatch.setattr(cohort_qwen35, "private_copy", copy_proof_operand)
    for turn in range(20 if exercise_growth else 7):
        # Seal while every request accepts all drafts, then split their
        # recurrent ownership by rolling back different prefixes.
        accepted_widths = widths if exercise_growth and turn < 8 else keeps
        ids = [mx.array([[11 + i + j + turn for j in range(width)]]) for i, width in enumerate(widths)]
        for i, width in enumerate(widths):
            for cache in (joint_caches[i], solo_caches[i]):
                if exercise_growth and turn == 12 and i == 2:
                    for entry in cache:
                        if isinstance(entry, CohortKV):
                            row = entry.rows[0]
                            row.ensure_capacity(row.keys.shape[2] + 1)
                reserve_member_cache(cache, width)
        live_leaves.clear()
        for cache in joint_caches:
            for entry in cache:
                leaves = entry.rows[0].cache if isinstance(entry, CohortKV) else entry.state
                live_leaves.update(map(id, leaves))
        steps = [("verify", tokens, cache, None) for tokens, cache in zip(ids, joint_caches, strict=True)]
        before = verify.site.snapshot()
        results = cohort_qwen35.run_members(verify, steps)
        measured = verify.site.report(since=before)
        if exercise_growth and 8 <= turn < 12:
            assert measured["native"] == 1, measured
        for i, ((actual_logits, actual_hidden, actual_capture), width, keep) in enumerate(zip(results, widths, accepted_widths, strict=True)):
            expect_logits, expect_hidden, expect_capture = solo(ids[i], solo_caches[i])
            assert compare_outputs([actual_logits, actual_hidden], [expect_logits, expect_hidden]) is None
            for cache, capture, program in ((joint_caches[i], actual_capture, verify), (solo_caches[i], expect_capture, solo)):
                if keep != width:
                    if program.tape:
                        for index, fields in capture.items():
                            fields["gdn_meta"] = program.recurrent_metadata[index]
                    assert commit_captured_prefix(cache, capture, keep, width)
                _advance(cache, keep, rewind=keep != width)
            for actual, expected in zip(joint_caches[i], solo_caches[i], strict=True):
                if isinstance(actual, CohortKV):
                    assert actual.bounds == expected.bounds and compare_outputs(actual.rows[0].cache, expected.rows[0].cache) is None
                else:
                    assert compare_outputs(actual.state, expected.state) is None
    assert measured["native"] == 1 and measured["command_buffers_per_run"] == 1, measured
    assert verify.last_grouped and verify.last_shared_expert_layers == geometry.layers, verify.last_decline
    assert len(verify.choices) == 1
    if exercise_growth:
        entries = [e for e in verify.site._entries.values() if e.native_runs and e.ir.inputs[0].shape == (1, sum(widths))]
        assert len(entries) >= 2 and len({e.kin for e in entries}) == 1
        for entry in entries:
            fields = len(verify.capture_fields)
            for i, width in enumerate(widths):
                start = 2 + i * (fields + int(verify.tape))
                assert all(leaf.shape[:2] == (1, width) for leaf in entry.ir.outputs[start:start+fields])
        assert verify.site.report()["keys_last_minute"] >= 2


@pytest.mark.skipif(not engine.available(), reason="requires the native Metal module")
def test_concurrent_proposals_record_with_a_module_draft_head(tmp_path, monkeypatch, live_memory):
    """A compact proposal head is an underscore attribute the model's parameter list skips. With
    program constants capped below its weight, the cohort's draft programs still record and replay
    natively because its site pins the head like the ordinary draft site, and tokens stay solo's."""
    import mlx.core as mx
    import mlx.nn as nn
    from mtplx.engine import builder, sites
    from mtplx.kernels import launch_cuts, recurrent_rows

    monkeypatch.setenv(launch_cuts.ENV, "a,+cohort_verify,+recurrent_rows")
    model = tiny_model_with_draft_head(
        tmp_path, max_position_embeddings=8192, hidden_size=512, moe_intermediate_size=512,
        shared_expert_intermediate_size=512, tie_word_embeddings=False, num_attention_heads=2,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=128, linear_value_head_dim=128,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
    )
    text = model.language_model
    full = text.lm_head
    head = nn.QuantizedLinear(full.weight.shape[1] * 32 // full.bits, full.weight.shape[0], bias=False,
                              group_size=full.group_size, bits=full.bits)
    head.weight, head.scales, head.biases = full.weight + 0, full.scales * 1, full.biases * 1
    mx.eval(head.parameters())
    text._mtplx_draft_lm_head = head
    assert all(array is not head.weight for array in sites.model_arrays(SimpleNamespace(model=model)))
    # Every other weight is pinned; only an unpinned head would now be refused as a constant.
    monkeypatch.setattr(builder, "CONST_LIMIT", head.weight.nbytes // 2)
    tokenizer = SimpleNamespace(eos_token_id=255, decode=lambda ids: " ".join(map(str, ids)))
    rt = MTPLXRuntime(model=model, tokenizer=tokenizer, model_path=tmp_path, mtp_enabled=True, contract=MTPContract())
    expert_block.install(model)
    recurrent_rows.install(model)
    lane = cohort_qwen35.install(rt, speculative_depth=3, capture_backend="linear-gdn-from-conv-tape")
    service = MTPBatchGenerationService(SimpleNamespace(), lane=lane, auto_schedule=False)
    sampler = SamplerConfig(temperature=0.0, top_p=.95, top_k=20)
    jobs = [MTPBatchJob(request_id=str(i), prompt_ids=[1, 2, 11 + i] * (4 + i), max_tokens=28, sampler=sampler,
                        draft_sampler=sampler, seed=11 + i, stop_token_ids=set(), token_callback=None,
                        compatibility_key="same_model", generation_limits={}, solo_runner=None,
                        capture_final_state=True, cancel_error=lambda job: RuntimeError("cancelled"))
            for i in range(2)]
    solo = [generate_mtpk(rt, job.prompt_ids, max_tokens=job.max_tokens, sampler=sampler, draft_sampler=sampler,
                          speculative_depth=3, verify_core="linear-gdn-from-conv-tape", seed=job.seed,
                          mtp_cache_policy="persistent", mtp_history_policy="committed",
                          verify_strategy="capture_commit", stop_token_ids=set()) for job in jobs]
    for job in jobs:
        service.submit(job)
    assert service.pump_once()
    for job, reference in zip(jobs, solo, strict=True):
        assert job.future.result(timeout=5)["tokens"] == reference.tokens
    draft = service.snapshot()["native_phase_routes"]["draft"]
    assert draft.get("native", 0) > 0, draft
    assert not [reason for reason in draft if "undeclared_external" in reason], draft


@pytest.mark.skipif(not engine.available(), reason="requires the native Metal module")
def test_four_long_histories_keep_every_solo_bit_on_the_packed_stepped_lane(tmp_path, monkeypatch, live_memory):
    """Four distinct ~4K histories, two admitted mid-decode, on the 35B's stepped dense banks with the packed
    verify attention route on (threshold lowered to 4,096 rows so ~4K banks take it): every member's tokens and
    every final KV and recurrent leaf equal its ordinary solo run, at the same bank capacity, so the two lanes
    took the same attention route at every round."""
    import mlx.core as mx
    from mtplx import graphbank
    from mtplx.attention_split import configure_split_full_attention, gqa_packed_route_engaged_counts
    from mtplx.batching import mtp_member
    from mtplx.kernels import launch_cuts, recurrent_rows

    monkeypatch.setenv(launch_cuts.ENV, "a,+cohort_verify,+recurrent_rows")
    stepped = lambda runtime: True  # noqa: E731  (the 35B's native verify site sizes dense KV in steps)
    monkeypatch.setattr(graphbank, "_grows_in_steps", stepped)
    monkeypatch.setattr(mtp_member, "_grows_in_steps", stepped)
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "4096")
    model = tiny_model_with_draft_head(
        tmp_path, max_position_embeddings=16384, hidden_size=512, moe_intermediate_size=512,
        shared_expert_intermediate_size=512, tie_word_embeddings=False, num_attention_heads=2,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=128, linear_value_head_dim=128,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
    )
    configure_split_full_attention(model, packed_verify=True)
    tokenizer = SimpleNamespace(eos_token_id=255, decode=lambda ids: " ".join(map(str, ids)))
    rt = MTPLXRuntime(model=model, tokenizer=tokenizer, model_path=tmp_path, mtp_enabled=True, contract=MTPContract())
    expert_block.install(model)
    recurrent_rows.install(model)
    lane = cohort_qwen35.install(rt, speculative_depth=3, capture_backend="linear-gdn-from-conv-tape")
    sampler = SamplerConfig(temperature=0.0, top_p=.95, top_k=20)
    prompts = [mx.random.randint(1, 250, (4095 + 37 * i,), key=mx.random.key(4095 + i)).tolist() for i in range(4)]
    solo = [generate_mtpk(rt, prompt, max_tokens=48, sampler=sampler, draft_sampler=sampler, speculative_depth=3,
                          verify_core="linear-gdn-from-conv-tape", seed=7 + i, mtp_cache_policy="persistent",
                          mtp_history_policy="committed", verify_strategy="capture_commit", stop_token_ids=set(),
                          capture_final_state=True) for i, prompt in enumerate(prompts)]
    traced = dict(gqa_packed_route_engaged_counts)
    service = MTPBatchGenerationService(SimpleNamespace(), lane=lane, auto_schedule=False)
    jobs = [MTPBatchJob(request_id=str(i), prompt_ids=prompt, max_tokens=48, sampler=sampler, draft_sampler=sampler,
                        seed=7 + i, stop_token_ids=set(), token_callback=None, compatibility_key="same_model",
                        generation_limits={}, solo_runner=None, capture_final_state=True,
                        cancel_error=lambda job: RuntimeError("cancelled")) for i, prompt in enumerate(prompts)]

    def admit(_tokens):
        for later in jobs[2:]:
            if not later.finalize_owner_accepted:
                service.submit(later)

    jobs[0].token_callback = admit
    for job in jobs[:2]:
        service.submit(job)
    assert service.pump_once()
    for job, reference in zip(jobs, solo, strict=True):
        result = job.future.result(timeout=60)
        assert result["tokens"] == reference.tokens
        ours, theirs = result["_final_state"].final_trunk_cache, reference.final_state.final_trunk_cache
        for mine, other in zip(ours, theirs, strict=True):
            if getattr(mine, "keys", None) is not None:
                rows = int(mine.offset.item() if hasattr(mine.offset, "item") else mine.offset)
                assert mine.keys.shape[2] == other.keys.shape[2] >= 4096
                assert mx.array_equal(mine.keys[..., :rows, :], other.keys[..., :rows, :]).item()
                assert mx.array_equal(mine.values[..., :rows, :], other.values[..., :rows, :]).item()
            else:
                leaves = [x for x in (mine.cache if hasattr(mine, "cache") else mine) if hasattr(x, "shape")]
                others = [x for x in (other.cache if hasattr(other, "cache") else other) if hasattr(x, "shape")]
                assert leaves and len(leaves) == len(others)
                assert all(mx.array_equal(a, b).item() for a, b in zip(leaves, others))
        assert max(result["stats"]["native_verify_widths"]) == 4
    # Both lanes traced the packed route.
    assert traced.get("q4_cap4096") and gqa_packed_route_engaged_counts["q4_cap4096"] > traced["q4_cap4096"]
