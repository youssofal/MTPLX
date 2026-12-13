"""Inkling draft projection, prompt delivery and reply state on CPU."""

from __future__ import annotations

from threading import Event

import mlx.core as mx
import numpy as np
import pytest

from mtplx.models.inkling import batch_generation as bg
from mtplx.models.inkling.dflash2.history import DraftPromptBank
from mtplx.models.inkling.precision import AffineWeight
from mtplx.sampling import SamplerConfig
from tests.test_inkling_dflash2_history import _bank, _tiny as _hist_tiny
from tests.test_inkling_w8_batch_dflash2_cpu import (
    _make_tiny_dflash2_drafter,
    _make_tiny_inkling_model,
)


@pytest.fixture(autouse=True)
def _pin_cpu_scoped():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        with mx.stream(mx.cpu):
            yield
    finally:
        mx.set_default_device(prev)


@pytest.mark.parametrize("head_dtype", [mx.float16, mx.bfloat16])
def test_affine_draft_logits_casts_nonzero_hidden_to_head_scale_dtype(head_dtype):
    _, full_cfg = _make_tiny_inkling_model(seed=1401, dtype=head_dtype)
    drafter = _make_tiny_dflash2_drafter(
        full_cfg["text_config"], seed=1402, block_size=6, dtype=mx.bfloat16
    )
    hidden_size = int(full_cfg["text_config"]["hidden_size"])
    vocab_size = int(full_cfg["text_config"]["vocab_size"])
    w = (mx.random.normal((vocab_size, hidden_size), key=mx.random.key(7)) * 0.2).astype(head_dtype)
    codes, scales, biases = mx.quantize(w, group_size=32, bits=8)
    head = AffineWeight(codes, scales, biases, bits=8, group_size=32)
    assert head.scales.dtype == head_dtype

    draft_hidden_bf16 = (
        mx.random.normal((1, 4, hidden_size), key=mx.random.key(19)) * 0.5
    ).astype(mx.bfloat16)
    out = drafter.draft_logits(draft_hidden_bf16, head)

    expected = head.product(draft_hidden_bf16.astype(head_dtype))
    valid_v = drafter.cfg.effective_vocab_size
    if int(expected.shape[-1]) > valid_v:
        expected = expected[..., :valid_v]
    if drafter.cfg.output_multiplier != 1.0:
        expected = expected * mx.array(drafter.cfg.output_multiplier, dtype=expected.dtype)
    if drafter.cfg.final_logit_softcapping > 0.0 and not drafter.cfg.has_selector:
        cap = mx.array(drafter.cfg.final_logit_softcapping, dtype=expected.dtype)
        expected = mx.tanh(expected / cap) * cap

    mx.eval(out, expected)
    assert out.shape == (1, 4, valid_v)
    assert out.dtype == head_dtype
    np.testing.assert_allclose(
        np.asarray(out.astype(mx.float32)),
        np.asarray(expected.astype(mx.float32)),
        rtol=0.0,
        atol=0.0,
    )


def test_prefill_slot_streams_tok0_before_real_reply_anchor_and_skips_finished_or_cancelled(monkeypatch):
    rt, bank = _hist_tiny(), _bank()
    events: list[str] = []
    orig_capture = DraftPromptBank.capture_reply_anchor

    def _traced_capture(self, boundaries, max_tokens):
        events.append(f"anchor:{max_tokens}")
        return orig_capture(self, boundaries, max_tokens)

    monkeypatch.setattr(DraftPromptBank, "capture_reply_anchor", _traced_capture)

    # Short prompt (40 < window=80 < 512) with max_tokens=50 so 80 - 50 < min(40, 64) triggers a real anchor.
    prompt_ids = tuple(range(1, 41))
    req = bg.InklingBatchRequest(
        request_id="anchor-order",
        prompt_ids=prompt_ids,
        max_tokens=50,
        sampler=SamplerConfig(temperature=0.0),
        stop_token_ids=frozenset(),
        session_bank=bank,
        session_id="sess-anchor",
        commit_prompt_state_to_bank=False,
        token_callback=lambda toks: events.append(f"tok0:{toks[0]}"),
    )
    slot = bg._BatchSlot(req, stop_tokens=frozenset(), verify_rows=4, prompt_indexes=None)
    bg._prefill_slot(rt, slot)
    assert len(slot.tokens) == 1
    first_tok = slot.tokens[0]
    assert events == [f"tok0:{first_tok}", "anchor:50"]
    assert slot.reply_bank is not None
    assert slot.reply_bank.prompt_anchor is not None
    assert slot.reply_bank.prompt_anchor["end"] == max(int(r[0]) for r in slot.prompt_boundaries)

    # Stopping immediately on tok0 skips reply-anchor capture even when max_tokens would need one.
    events.clear()
    req_stop = bg.InklingBatchRequest(
        request_id="anchor-stop-tok0",
        prompt_ids=prompt_ids,
        max_tokens=50,
        sampler=SamplerConfig(temperature=0.0),
        stop_token_ids=frozenset({first_tok}),
        session_bank=_bank(),
        session_id="sess-stop",
        commit_prompt_state_to_bank=False,
    )
    slot_stop = bg._BatchSlot(
        req_stop, stop_tokens=frozenset({first_tok}), verify_rows=4, prompt_indexes=None
    )
    bg._prefill_slot(rt, slot_stop)
    assert slot_stop.finished is True
    assert events == []
    assert slot_stop.reply_bank is not None
    assert slot_stop.reply_bank.prompt_anchor is None

    # Cancelling inside token_callback skips reply-anchor capture.
    events.clear()
    cancel = Event()

    def _cancel_on_tok0(toks):
        events.append(f"tok0:{toks[0]}")
        cancel.set()

    req_cancel = bg.InklingBatchRequest(
        request_id="anchor-cancel",
        prompt_ids=prompt_ids,
        max_tokens=50,
        sampler=SamplerConfig(temperature=0.0),
        stop_token_ids=frozenset(),
        cancel_event=cancel,
        session_bank=_bank(),
        session_id="sess-cancel",
        commit_prompt_state_to_bank=False,
        token_callback=_cancel_on_tok0,
    )
    slot_cancel = bg._BatchSlot(
        req_cancel, stop_tokens=frozenset(), verify_rows=4, prompt_indexes=None
    )
    bg._prefill_slot(rt, slot_cancel)
    assert events == [f"tok0:{first_tok}"]
    assert slot_cancel.reply_bank is not None
    assert slot_cancel.reply_bank.prompt_anchor is None
