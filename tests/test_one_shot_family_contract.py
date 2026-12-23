"""#463: one-shot ``mtplx run``/``chat`` on Flash-Next.

The in-process one-shot path applied only the profile defaults, so the
family lanes serve and tune stamp for qwen4_exp never reached it and the
legacy qwen3-next capture walker raised on the hyper-connection layers.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from mtplx.gdn_capture import commit_captured_prefix


def _write(tmp_path, config):
    (tmp_path / "config.json").write_text(json.dumps(config))
    return str(tmp_path)


FLASH_NEXT = {"model_type": "qwen4_exp", "text_config": {
    "model_type": "qwen4_exp_text", "hidden_size": 2560,
    "num_hidden_layers": 48, "hc_count": 4, "hc_lowrank": 320,
    "indexer_compress_ratio": 4, "linear_num_key_heads": 16,
    "linear_num_value_heads": 48, "linear_key_head_dim": 128,
    "linear_value_head_dim": 128, "ple_layer_ids": [2], "ngram_size": 3,
    "ngram_vocab_size_base": 20000000, "heads_per_ngram": 8,
    "ple_embed_dim": 2560, "ngram_sidecar": True, "num_experts": 512,
    "num_experts_per_tok": 10, "moe_intermediate_size": 640, "vocab_size": 248320,
}}


def test_legacy_capture_commit_declines_family_native_captures():
    # Flash-Next's fixed-M4 captures are keyed by its own GDN row names and
    # carry no conv tape; the legacy walker used to raise KeyError('conv_states').
    cache = [SimpleNamespace(state=object())]
    captures = {0: {"qkv": object(), "ple_hidden": object(), "capture_start": 0}}
    assert commit_captured_prefix(cache, captures, keep_tokens=2, verified_tokens=4) is False


def test_one_shot_run_resolves_the_serve_contract_for_flash_next(tmp_path, monkeypatch):
    from mtplx.commands import public
    from mtplx.server import openai

    for key in list(os.environ):
        if key.startswith("MTPLX_"):
            monkeypatch.delenv(key)
    model = _write(tmp_path, FLASH_NEXT)
    pack = {"MTPLX_QSA_GATHER_MAX_ROWS": "24"}
    monkeypatch.setattr(openai, "load_runtime_contract", lambda _: (
        SimpleNamespace(runtime_env_overrides=pack), None))

    args = SimpleNamespace(verify_strategy="batched")
    serve_args = openai.parse_args(
        ["--model", model, "--generation-mode", "mtp", "--verify-strategy", "batched"]
    )
    for ram_gib, expected_ple_gpu in ((128, "0"), (256, "auto")):
        monkeypatch.setattr(
            "mtplx.memory_plan.detect_total_ram_bytes",
            lambda gib=ram_gib: gib * 1024**3,
        )
        resolved = public._in_process_runtime_env_overrides(args, model, generation_mode="mtp")
        expected = openai._server_runtime_env_overrides(serve_args, pack)
        assert resolved == expected
        assert resolved["MTPLX_FAMILY_CAPTURE_COMMIT"] == "1"
        assert resolved["MTPLX_SKIP_VERIFY_SNAPSHOT"] == "0"
        assert resolved["MTPLX_QSA_GATHER_MAX_ROWS"] == "24"
        assert resolved["MTPLX_PLE_GPU"] == expected_ple_gpu


def test_one_shot_run_keeps_a_dense_pack_on_its_profile(tmp_path, monkeypatch):
    from mtplx.commands import public
    from mtplx.server import openai

    for key in list(os.environ):
        if key.startswith("MTPLX_"):
            monkeypatch.delenv(key)
    model = _write(tmp_path, {"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text"}})
    monkeypatch.setattr(openai, "load_runtime_contract", lambda _: (None, None))

    resolved = public._in_process_runtime_env_overrides(
        SimpleNamespace(verify_strategy="capture_commit"), model, generation_mode="mtp")

    assert "MTPLX_FAMILY_CAPTURE_COMMIT" not in resolved
    assert "MTPLX_QWEN4_FIXED_M4_VERIFY" not in resolved


def test_missing_contract_is_not_an_error(tmp_path, monkeypatch):
    from mtplx.commands import public
    from mtplx.server import openai

    monkeypatch.setattr(openai, "load_runtime_contract", lambda _: (None, "no contract"))
    resolved = public._in_process_runtime_env_overrides(
        SimpleNamespace(), str(tmp_path), generation_mode="ar")
    assert isinstance(resolved, dict)


def test_qualified_six_bit_cli_uses_dense_step_reads_unless_pinned(tmp_path, monkeypatch):
    from mtplx import runtime
    from mtplx.commands import public
    from mtplx.profiles import get_profile

    model = _write(tmp_path, {"model_type": "qwen3_5", "quantization": {"bits": 6}})
    args = SimpleNamespace(verify_strategy="capture_commit")
    rt = SimpleNamespace(dense_verify_default=True, dense_round_default=True)
    monkeypatch.setattr(runtime, "load", lambda *a, **kw: rt)
    batch, lazy = "MTPLX_BATCH_TARGET_ARRAYS", "MTPLX_LAZY_TARGET_DISTRIBUTIONS"

    def reads(mode="mtp", **env):
        monkeypatch.setattr(os, "environ", env)
        on_load = public._apply_in_process_profile(args, model, get_profile("sustained"), mode)
        assert public._load_in_process(args, model, on_load) is rt
        return os.getenv(batch), os.getenv(lazy)

    assert reads() == ("1", "0")
    assert reads(**{lazy: "1"}) == ("1", "1")
    assert reads(**{lazy: ""}) == ("1", "1")  # Empty exports keep the profile value on serve.
    assert reads(**{batch: "0"}) == ("0", "0")
    assert reads("ar") == ("0", "1")
    # Replay has a narrower qualification than the verifier's batched read.
    _write(tmp_path, {"model_type": "qwen3_5", "quantization": {"bits": 5}})
    rt.dense_round_default = False
    assert reads() == ("1", "0")
    rt.dense_verify_default = False
    assert reads() == ("0", "1")
    rt.dense_verify_default = True
    monkeypatch.setattr(public, "_in_process_runtime_env_overrides", lambda *a, **kw: {batch: "0"})
    assert reads() == ("0", "0")


def test_interactive_cli_applies_family_contract_before_loading(tmp_path, monkeypatch):
    from mtplx.commands import public
    from mtplx.server import openai
    from mtplx import runtime

    monkeypatch.setattr(os, "environ", dict(os.environ))
    for key in list(os.environ):
        if key.startswith("MTPLX_"):
            monkeypatch.delenv(key)
    model = _write(tmp_path, FLASH_NEXT)
    monkeypatch.setattr(openai, "load_runtime_contract", lambda _: (None, None))
    monkeypatch.setattr(openai, "apply_memory_caps_preflight", lambda **_: None)
    monkeypatch.setattr(public, "_apply_model_default_profile", lambda *_: None)
    monkeypatch.setattr(public, "_model_draft_lm_head_spec", lambda *_: None)
    monkeypatch.setattr(public, "_model_draft_sampler_spec", lambda *_: None)

    class ReachedLoad(Exception):
        pass

    def load(*args, **kwargs):
        assert os.environ["MTPLX_FAMILY_CAPTURE_COMMIT"] == "1"
        assert os.environ["MTPLX_SKIP_VERIFY_SNAPSHOT"] == "0"
        raise ReachedLoad

    monkeypatch.setattr(runtime, "load", load)
    with pytest.raises(ReachedLoad):
        public._quickstart_run_terminal_chat_body(
            SimpleNamespace(profile="turbo", load_mtp=True, generation_mode="mtp",
                            verify_strategy="batched"), runtime_model=model, inspection={})


def _terminal_chat(monkeypatch, prompts):
    """The real terminal chat with a stand-in model, answering ``prompts`` and then /exit."""
    import sys
    from types import ModuleType, SimpleNamespace
    from mtplx.commands import public

    runtime = ModuleType("mtplx.runtime")
    runtime.load = lambda *_a, **_kw: SimpleNamespace(tokenizer=object())
    server = ModuleType("mtplx.server.openai")
    server.apply_memory_caps_preflight = lambda **_kw: None
    monkeypatch.setitem(sys.modules, "mtplx.runtime", runtime)
    monkeypatch.setitem(sys.modules, "mtplx.server.openai", server)
    monkeypatch.setattr(public, "apply_profile_env", lambda *_a, **_kw: None)
    monkeypatch.setattr(public, "_in_process_runtime_env_overrides", lambda *_a, **_kw: {})
    monkeypatch.setattr(public, "_model_draft_lm_head_spec", lambda *_a: None)
    monkeypatch.setattr(public, "_model_draft_sampler_spec", lambda *_a: None)
    monkeypatch.setattr(public, "_enable_chat_line_editing", lambda: None)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    lines = iter([*prompts, "/exit"])
    monkeypatch.setattr("builtins.input", lambda *_a: next(lines))
    return public


@pytest.mark.parametrize("raw", ["Check the types.</think>\n\nanswer", "<think>Check the types.</think>\n\nanswer"])
def test_terminal_followup_stores_reasoning_in_its_own_channel(monkeypatch, raw):
    """The actual REPL must not feed generated thinking back as answer text."""
    public = _terminal_chat(monkeypatch, ["first", "follow-up"])
    histories = []

    def generate(**kwargs):
        histories.append([dict(m) for m in kwargs["history"]])
        return {"text": raw, "streamed": True, "validations": [], "stats": {}}

    monkeypatch.setattr(public, "_quickstart_generate", generate)
    args = SimpleNamespace(profile="stable", load_mtp=False, reasoning="on", show_stats=False)
    assert public._quickstart_run_terminal_chat_body(
        args, runtime_model="Qwen3.8-Flash-Next-MTPLX-Optimized-Speed", inspection={}
    ) == 0
    assert histories == [[], [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "answer", "reasoning_content": "Check the types."},
    ]]


@pytest.mark.parametrize("fan_mode, uses_smart", [(None, True), ("smart", True), ("default", False)])
def test_terminal_chat_has_one_fan_controller_that_never_prints(monkeypatch, capsys, fan_mode, uses_smart):
    """A controller per answer took its predecessor's fans for a hand setting and wrote into the answer."""
    public = _terminal_chat(monkeypatch, ["first", "second"])
    monkeypatch.setattr(public, "_terminal_chat_attach_guard", lambda *_a, **_kw: None)
    did = []

    class Fans:
        def __init__(self, *, log=None):
            did.append(("new", log))

        def begin_request(self, name):
            did.append(("begin", name))

        def end_request(self, name):
            did.append(("end", name))

        def restore_now(self):
            did.append("restore")

    monkeypatch.setattr("mtplx.thermal.SmartFanController", Fans)

    def generate(**kwargs):
        did.append(kwargs["prompt"])
        return {"text": "ok", "streamed": True, "validations": [], "stats": {}}

    monkeypatch.setattr(public, "_quickstart_generate", generate)
    args = SimpleNamespace(profile="stable", load_mtp=False, reasoning="off", show_stats=False, fan_mode=fan_mode)
    assert public._quickstart_run_terminal_chat(args, runtime_model="model", inspection={}) == 0
    assert did == ([
        ("new", None), ("begin", "0"), "first", ("end", "0"), ("begin", "1"), "second", ("end", "1"), "restore",
    ] if uses_smart else ["first", "second"])
    assert "fan" not in capsys.readouterr().out
