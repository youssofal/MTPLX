"""A conversation's cache identity carries a lossy precision and nothing for a lossless one."""

from __future__ import annotations

from test_bank_history_policy import _state

from mtplx.server.openai import _policy_fingerprint


def _fingerprint(monkeypatch, kv_quantization: str | None) -> str:
    for name in ("MTPLX_VLLM_METAL_PAGED_KV_QUANT", "MTPLX_PAGED_KV_QUANT"):
        monkeypatch.delenv(name, raising=False)
    if kv_quantization is not None:
        monkeypatch.setenv("MTPLX_PAGED_KV_QUANT", kv_quantization)
    return _policy_fingerprint(_state(mtp_enabled=True), thinking_enabled=True)


def test_a_lossless_server_keeps_the_identity_it_had_before_the_dial(monkeypatch):
    unset = _fingerprint(monkeypatch, None)
    assert "precision=" not in unset
    assert _fingerprint(monkeypatch, "off") == unset


def test_eight_bit_history_is_another_conversation_state(monkeypatch):
    lossless = _fingerprint(monkeypatch, "off")
    balanced = _fingerprint(monkeypatch, "q8")
    assert balanced != lossless
    assert ";precision=h8o16" in balanced
    assert balanced.replace(";precision=h8o16", "") == lossless
    q4 = _fingerprint(monkeypatch, "q4")
    assert ";precision=h4o16" in q4
    assert q4.replace(";precision=h4o16", "") == lossless
