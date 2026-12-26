import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.cache import KVCache

from mtplx.draft_program import draft_site
from mtplx.engine import runtime as engine
from mtplx.engine.site import private_copy
from mtplx.frspec_draft import _full_vocab_head
from mtplx.kernels import draft_step, launch_cuts
from mtplx.kernels.first_use import ProofCache
from mtplx.mtp_patch import MTPContract
from mtplx.runtime import MTPLXRuntime
from tests.a3b_tiny_synth import tiny_model_with_draft_head


def make_runtime(tmp_path, dtype):
    model = tiny_model_with_draft_head(tmp_path, hidden_size=256, head_dim=128,
                                       num_attention_heads=8, num_key_value_heads=1)
    model.set_dtype(dtype)
    text = model.language_model
    linear = nn.Linear(256, 128, bias=False)
    linear.set_dtype(dtype)
    wrapper = _full_vocab_head(nn.QuantizedLinear.from_linear(linear, group_size=64, bits=4),
                               mx.arange(0, 256, 2, dtype=mx.uint32), 256)
    text._mtplx_draft_lm_head = wrapper
    text._mtplx_frspec_draft_head = wrapper
    wrapper.arm_prescatter_capture(True)
    return wrapper, MTPLXRuntime(model=model, tokenizer=None, model_path=tmp_path, mtp_enabled=True, contract=MTPContract())


def test_an_unfinished_head_check_retries_on_a_new_install_not_at_each_growth(tmp_path, monkeypatch):
    if not engine.available():
        pytest.skip(engine.unavailable())
    monkeypatch.setenv(launch_cuts.ENV, "a,+exact_draft_step,+draft_input_norms,+verify_qk_norm,+residual_norm")
    _, rt = make_runtime(tmp_path, mx.float16)
    hidden = mx.full((1, 1, 256), .125, mx.float16)
    token = mx.array([[7]], mx.int32)
    attempts = []

    def fail(*args):
        attempts.append(True)
        raise RuntimeError("injected Metal allocation failure")

    def step(capacity):
        entry = KVCache()
        entry.keys = mx.zeros((1, 1, capacity, 128), mx.float16)
        entry.values = mx.ones((1, 1, capacity, 128), mx.float16)
        entry.offset = capacity - 4
        mx.eval(entry.keys, entry.values)
        mx.eval(rt.draft_mtp(hidden, token, mtp_cache=[entry], return_hidden=True))

    for i in range(2):
        draft_step.install(rt, ProofCache(None, None))
        monkeypatch.setattr(rt._mtplx_exact_draft, "_qualify", fail)
        step(256)
        step(512)
        assert len(attempts) == i + 1
    assert any("injected Metal allocation failure" in why for why in launch_cuts.report()[draft_step.CUT]["declined"])


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_one_program_preserves_each_compact_row_and_live_history(tmp_path, monkeypatch, dtype):
    monkeypatch.setenv(launch_cuts.ENV, "a,+exact_draft_step,+draft_input_norms,+verify_qk_norm,+verify_qk_rotary,+verify_history_rows,+residual_norm")
    if not engine.available() or not mx.metal.is_available():
        pytest.skip("Metal recording is needed for the draft reduction check")
    wrapper, rt = make_runtime(tmp_path, dtype)
    model = rt.model
    monkeypatch.setattr(draft_step, "gpu_minima", lambda *args, **kwargs: (100, 60))
    proofs = ProofCache(None, None)
    draft_step.install(rt, proofs)
    prior_checks = proofs.checks
    left, right = KVCache(), KVCache()
    left.keys, left.values = [mx.random.normal((1, 1, 256, 128), key=mx.random.key(s)).astype(dtype) for s in (31, 98)]
    right.keys, right.values = private_copy(left.keys), private_copy(left.values)
    left.offset = right.offset = 248
    mx.eval(left.keys, left.values, right.keys, right.values)
    info = launch_cuts.report()[draft_step.CUT]
    initial = info["engaged"]
    for index in range(32):
        hidden = mx.random.normal((1, 1, 256), key=mx.random.key(50 + index)).astype(dtype)
        token = mx.array([[index + 4]], mx.int32)
        old, old_hidden = model.mtp_forward(hidden, token, mtp_cache=[left], return_hidden=True,
                                            mtp_hidden_variant="fc", concat_order="hidden_embedding")
        old_compact = wrapper.take_prescatter_input(old) if index % 2 else wrapper.take_prescatter_row(old)
        new, new_hidden = rt.draft_mtp(hidden, token, mtp_cache=[right], return_hidden=True,
                                       mtp_hidden_variant="fc", concat_order="hidden_embedding")
        new_compact = wrapper.take_prescatter_input(new) if index % 2 else wrapper.take_prescatter_row(new)
        assert new_compact is not None and old_compact is not None
        assert all(launch_cuts.bits_equal(a, b) for a, b in (
            (old, new), (old_hidden, new_hidden), (old_compact, new_compact),
            (left.keys, right.keys), (left.values, right.values)))
        assert left.offset == right.offset == 249 + index
    # Both histories grew from 256 to 512 rows. Buffer capacity changes the
    # recorded program, while the same attention class and bound head keep their proof.
    assert right.keys.shape[2] == 512
    assert proofs.checks == prior_checks + 1
    info = launch_cuts.report()[draft_step.CUT]
    assert info["engaged"] > initial, info["declined"]
    assert any(entry.native_runs for entry in draft_site(rt)._entries.values()), draft_site(rt).counters
    borrowed = right.keys
    rt.draft_mtp(hidden, token, mtp_cache=[right])
    assert right.keys is borrowed and launch_cuts.report()[draft_step.CUT]["declined"]["draft history arrays are borrowed"] > 0


@pytest.mark.parametrize("dtype,drafts", [(mx.bfloat16, 3), (mx.float16, 3), (mx.float16, 1)])
def test_sampled_chain_replays_changed_draws_and_preserves_the_committed_prefix(tmp_path, monkeypatch, dtype, drafts):
    import numpy as np
    from mtplx import qwen4_draft_device_chain as sampling
    from mtplx.kernels import proposal_chain

    monkeypatch.setenv(launch_cuts.ENV, "a,+exact_draft_step,+exact_proposal_chain,+draft_input_norms,+verify_qk_norm,+verify_qk_rotary,+verify_history_rows,+residual_norm")

    if not engine.available():
        pytest.skip(engine.unavailable())
    head, rt = make_runtime(tmp_path, dtype)
    model = rt.model
    ids = head._ids
    plan = sampling.SampledChainPlan(head, np.asarray(ids), ids, 128, 256, 8, 0.6, 0.95)
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
    monkeypatch.setattr(proposal_chain, "gpu_minima", lambda *a, **k: (100, 60))
    draft_step.install(rt, ProofCache(None, None))
    left, right = KVCache(), KVCache()
    left.keys, left.values = [mx.random.normal((1, 1, 256, 128), key=mx.random.key(s)).astype(dtype) for s in (17, 18)]
    right.keys, right.values = private_copy(left.keys), private_copy(left.values)
    left.offset = right.offset = 47
    mx.eval(left.keys, left.values, right.keys, right.values)
    rng = np.random.default_rng(281)
    for i in range(18):
        h = mx.random.normal((1, 1, 256), key=mx.random.key(81 + i)).astype(dtype)
        t = mx.array([[i + 11]], mx.int32)
        draws = list(rng.random(drafts))  # (One: the last round before an answer's limit.)
        rows = proposal_chain.run(rt, plan, h, t, [right], draws, [None] * drafts, "post_norm")
        assert rows is not None, launch_cuts.report()[proposal_chain.CUT]
        for result, u in zip(rows, draws):
            logits, h = model.mtp_forward(h, t, mtp_cache=[left], return_hidden=True,
                                          mtp_hidden_variant="post_norm", concat_order=rt.contract.concat_order)
            support = sampling.device_support(plan, logits)
            t = sampling.device_predict(plan, *support, mx.array(u, mx.float32)).reshape(1, 1).astype(mx.int32)
            assert all(launch_cuts.bits_equal(a, b) for a, b in zip(result, [*support, t, h]))
        assert left.offset == right.offset
        assert launch_cuts.bits_equal(left.keys, right.keys) and launch_cuts.bits_equal(left.values, right.values)
        # Follow a partially accepted round through the same public trim as generation.
        left.trim(i % 3)
        right.trim(i % 3)
    site = draft_site(rt)
    assert any(e.native_runs for e in site._entries.values()), (site.counters, [(e.state, e.refused, e.detail) for e in site._entries.values()])


def test_a_chat_that_grows_past_1024_and_4096_rows_meets_three_sizes(tmp_path, monkeypatch):
    """A program is recorded for the rows it reads. A chain that crosses into another attention class reads the later
    one's rows for all its words, so no round has a size of its own; the first proof of a class waits for a round inside it."""
    import numpy as np
    from mtplx import qwen4_draft_device_chain as sampling
    from mtplx.kernels import proposal_chain

    monkeypatch.setenv(launch_cuts.ENV, "a,+exact_draft_step,+exact_proposal_chain,+draft_input_norms,+verify_qk_norm,+verify_qk_rotary,+verify_history_rows,+residual_norm")
    if not engine.available():
        pytest.skip(engine.unavailable())
    head, rt = make_runtime(tmp_path, mx.float16)
    plan = sampling.SampledChainPlan(head, np.asarray(head._ids), head._ids, 128, 256, 8, 0.6, 0.95)
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
    monkeypatch.setattr(draft_step, "_room_for", lambda nbytes: True)
    draft_step.install(rt, ProofCache(None, None))
    chat, library = KVCache(), KVCache()
    chat.keys, chat.values = [mx.random.normal((1, 1, 4100, 128), key=mx.random.key(s)).astype(mx.float16)[:, :, :1012] for s in (17, 18)]
    chat.offset = 1012
    library.keys, library.values, library.offset = private_copy(chat.keys), private_copy(chat.values), 1012
    mx.eval(chat.keys, chat.values)
    refused = []

    def step(cache, hidden, token):
        """The answer loop's single step, through the library's own; its compact row is taken, as a reader does."""
        logits, after = rt.model.mtp_forward(hidden, token, mtp_cache=[cache], return_hidden=True,
                                             mtp_hidden_variant="post_norm", concat_order=rt.contract.concat_order)
        assert head.take_prescatter_row(logits) is not None
        mx.eval(logits, after)

    def grow_to(rows):
        """Rounds of two drafts, one or two of them kept, beside the library's own steps."""
        i = 0
        while chat.offset < rows:
            draft_step.reserve_draft_history([chat], chat.offset + 2)
            h = mx.random.normal((1, 1, 256), key=mx.random.key(chat.offset)).astype(mx.float16)
            t = mx.array([[chat.offset % 97]], mx.int32)
            start = chat.offset
            chain = proposal_chain.run(rt, plan, h, t, [chat], [0.3, 0.7], [None] * 2, "post_norm")
            if chain is None:
                refused.append(start)
                step(chat, h, t)
            step(library, h, t)
            if chain is not None:
                step(library, chain[0][4], chain[0][3].reshape(1, 1))
            assert chat.offset == library.offset
            assert launch_cuts.bits_equal(chat.keys[:, :, start:chat.offset], library.keys[:, :, start:chat.offset])
            assert launch_cuts.bits_equal(chat.values[:, :, start:chat.offset], library.values[:, :, start:chat.offset])
            chat.trim(i % 2 if chat.offset - start > 1 else 0)
            library.trim(library.offset - chat.offset)
            i += 1

    grow_to(1040)
    # The class of 1,025 to 4,095 rows is not proven at 1,023, where the chain's first word still belongs to the one before.
    assert refused and all(1021 <= start <= 1023 for start in refused)
    chat.keys, chat.values = [mx.concatenate([a, mx.random.normal((1, 1, 4100, 128), key=mx.random.key(9)).astype(mx.float16)], axis=2)[:, :, :4096]
                              for a in (chat.keys[:, :, :chat.offset], chat.values[:, :, :chat.offset])]
    chat.offset = library.offset = 4085
    library.keys, library.values = private_copy(chat.keys), private_copy(chat.values)
    mx.eval(chat.keys, chat.values)
    grow_to(4110)
    met = {key[1:] for key in rt._mtplx_exact_draft.chains}
    assert met == {(4096, (1023, 1023)), (4096, (4095, 4095)), (8192, (8192, 8192))}, met


@pytest.mark.parametrize("first", ["the full head first", "the table first"])
@pytest.mark.parametrize("tied", [False, True], ids=["own head", "tied embedding"])
def test_a_request_the_guard_moved_off_the_table_drafts_from_the_full_head(tmp_path, monkeypatch, tied, first):
    """Chinese, Japanese or Russian text drafts from the full vocabulary (``compact_vocab_guard``). The compiled step
    reads the head the model's own step reads, whichever of the two it met first, and stays compiled on both."""
    import numpy as np
    from mtplx import compact_vocab_guard, qwen4_draft_device_chain as sampling
    from mtplx.draft_lm_head import _make_embedding_as_linear_head
    from mtplx.kernels import proposal_chain
    from mtplx.sampling import SamplerConfig

    monkeypatch.setenv(launch_cuts.ENV, "a,+exact_draft_step,+exact_proposal_chain,+draft_input_norms,+verify_qk_norm,+verify_qk_rotary,+verify_history_rows,+residual_norm")
    if not engine.available():
        pytest.skip(engine.unavailable())
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
    table, rt = make_runtime(tmp_path, mx.float16)
    source = nn.Embedding(256, 256) if tied else nn.Linear(256, 256, bias=False)
    source.set_dtype(mx.float16)
    if tied:  # as the 4B's install does it
        full, _ = _make_embedding_as_linear_head(nn.QuantizedEmbedding.from_embedding(source, group_size=64, bits=4),
                                                 bits=4, group_size=64, mode="affine")
    else:
        full = nn.QuantizedLinear.from_linear(source, group_size=64, bits=4)
    rt.model.language_model._mtplx_frspec_saved_head = full
    draft_step.install(rt, ProofCache(None, None))
    guard = compact_vocab_guard.open_for(rt)
    declined = {cut: dict(launch_cuts.report()[cut]["declined"]) for cut in (draft_step.CUT, proposal_chain.CUT)}
    left, right = KVCache(), KVCache()
    left.keys, left.values = [mx.random.normal((1, 1, 256, 128), key=mx.random.key(s)).astype(mx.float16) for s in (31, 98)]
    right.keys, right.values, left.offset, right.offset = private_copy(left.keys), private_copy(left.values), 40, 40
    mx.eval(left.keys, left.values)
    how = dict(return_hidden=True, mtp_hidden_variant="post_norm", concat_order=rt.contract.concat_order)
    for i in range(24):
        guard.full = (i % 2 == 0) == (first == "the full head first")
        h = mx.random.normal((1, 1, 256), key=mx.random.key(50 + i)).astype(mx.float16)
        t = mx.array([[i + 4]], mx.int32)
        rows = []
        for run, cache in ((rt.model.mtp_forward, left), (rt.draft_mtp, right)):
            logits, after = run(h, t, mtp_cache=[cache], **how)
            assert (table.take_prescatter_row(logits) is None) == guard.full
            rows += [logits, after]
        assert launch_cuts.bits_equal(rows[0], rows[2]) and launch_cuts.bits_equal(rows[1], rows[3])
        assert (mx.max(rows[2][..., 1::2]).item() > -1e4) == guard.full  # the table holds the even words
    if not tied:  # the host reads the tied rows itself: no chain there
        guard.full = True
        plan, why = sampling.claim_full(rt, SamplerConfig(temperature=0.6, top_p=0.95, top_k=8))
        assert why is None
        for i in range(12):
            h = mx.random.normal((1, 1, 256), key=mx.random.key(90 + i)).astype(mx.float16)
            t, draws = mx.array([[i + 11]], mx.int32), [0.3, 0.7]
            chain = proposal_chain.run(rt, plan, h, t, [right], draws, [None] * 2, "post_norm")
            assert chain is not None, launch_cuts.report()[proposal_chain.CUT]
            for got, u in zip(chain, draws):
                logits, h = rt.model.mtp_forward(h, t, mtp_cache=[left], **how)
                support = sampling.device_support(plan, logits)
                t = sampling.device_predict(plan, *support, mx.array(u, mx.float32)).reshape(1, 1).astype(mx.int32)
                assert all(launch_cuts.bits_equal(a, b) for a, b in zip(got, [*support, t, h]))
    guard.close()
    assert left.offset == right.offset and launch_cuts.bits_equal(left.keys, right.keys) and launch_cuts.bits_equal(left.values, right.values)
    assert declined == {cut: dict(launch_cuts.report()[cut]["declined"]) for cut in declined}
    native = [key for key, entry in draft_site(rt)._entries.items() if entry.native_runs]
    assert len(native) == (2 if tied else 3), draft_site(rt).counters  # a step on each head, and the chain


def test_draft_site_pins_activation_tables_and_settles_seed_const_and_ranked_head(tmp_path, monkeypatch):
    """Fix B regression: qwen35.draft pins expert_block activation/gate tables,
    enables settle_copies (preventing seed-vs-const refusals), and accepts
    indexed_source _RankedDraftHead (both QuantizedLinear and QuantizedEmbedding)."""
    from mtplx import draft_program
    from mtplx.engine import sites
    from mtplx.kernels import proposal_chain, ranked_draft_read
    from mtplx.kernels.expert_block import tables

    act_bf16 = tables.activation(mx.bfloat16)
    assert any(arr is act_bf16 for arr in tables.cached_tables())
    assert any(arr is act_bf16 for arr in sites.persistent_operands())

    _, rt = make_runtime(tmp_path, mx.bfloat16)
    pins = draft_program._pins(rt)
    assert any(arr is act_bf16 for arr in pins)
    site = draft_site(rt)
    assert site._settle_copies is True

    # _project_descriptor accepts _RankedDraftHead over both QuantizedLinear and QuantizedEmbedding.
    emb = nn.Embedding(256, 512)
    emb.set_dtype(mx.bfloat16)
    qemb = nn.QuantizedEmbedding.from_embedding(emb, group_size=64, bits=4)
    mx.eval(qemb.weight, qemb.scales, qemb.biases)
    ids = mx.arange(0, 128, dtype=mx.int32)
    monkeypatch.setenv(launch_cuts.ENV, "a,+ranked_draft_read,+exact_draft_step,+exact_proposal_chain")
    ranked = ranked_draft_read.bind(qemb, ids)
    assert ranked is not None
    desc = draft_step._project_descriptor(ranked)
    assert desc is not None
    src, out_rows, leaves = desc
    assert src is qemb
    assert out_rows == 128
    assert any(arr is ids for arr in leaves)

    wrapped = _full_vocab_head(ranked, ids, 256)
    rt.model.language_model._mtplx_draft_lm_head = wrapped
    pins2 = draft_program._pins(rt)
    assert any(arr is ids for arr in pins2)
    assert any(arr is qemb.weight for arr in pins2)
    assert proposal_chain.CUT == "exact_proposal_chain"
