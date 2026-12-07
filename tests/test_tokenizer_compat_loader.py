"""Tokenizer loading for packs that keep the standard tokenizer in tokenizer-compat/."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from mtplx.runtime import _load_tokenizer_resilient
from mtplx.tokenizer_compat import tokenizer_compat_dir, tokenizer_source_dir

FIXTURE = Path(__file__).parent / "fixtures" / "qwen4_moe"
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def _write_tiny_tokenizer(path: Path) -> None:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    vocab = {token: index for index, token in enumerate(SPECIALS)}
    for char in sorted(pre_tokenizers.ByteLevel.alphabet()):
        vocab.setdefault(char, len(vocab))
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(SPECIALS)
    tokenizer.save(str(path))


def _compat_pack(root: Path) -> Path:
    root.mkdir(parents=True)
    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "Qwen4Tokenizer",
                "auto_map": {
                    "AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]
                },
                "eos_token": "<|im_end|>",
            }
        ),
        encoding="utf-8",
    )
    # Remote code that must never run: importing it fails the test loudly.
    (root / "tokenization_qwen4.py").write_text(
        "raise SystemExit('remote tokenizer code executed')\n", encoding="utf-8"
    )
    compat = root / "tokenizer-compat"
    compat.mkdir()
    _write_tiny_tokenizer(compat / "tokenizer.json")
    (compat / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "TokenizersBackend",
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "bos_token": None,
                "unk_token": None,
                "add_bos_token": False,
            }
        ),
        encoding="utf-8",
    )
    (compat / "chat_template.jinja").write_text(TEMPLATE, encoding="utf-8")
    return root


def _spy_load_tokenizer(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    import mlx_lm.utils

    real = mlx_lm.utils.load_tokenizer
    calls: list[tuple] = []

    def spy(model_path, *args, **kwargs):
        calls.append((Path(model_path), args, kwargs))
        return real(model_path, *args, **kwargs)

    monkeypatch.setattr(mlx_lm.utils, "load_tokenizer", spy)
    return calls


def test_compat_layout_detected_only_without_root_tokenizer(tmp_path: Path) -> None:
    pack = _compat_pack(tmp_path / "pack")
    assert tokenizer_compat_dir(pack) == pack / "tokenizer-compat"
    assert tokenizer_source_dir(pack) == pack / "tokenizer-compat"

    _write_tiny_tokenizer(pack / "tokenizer.json")
    assert tokenizer_compat_dir(pack) is None
    assert tokenizer_source_dir(pack) == pack

    plain = tmp_path / "plain"
    plain.mkdir()
    assert tokenizer_compat_dir(plain) is None


def test_loader_uses_tokenizer_compat_without_remote_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pack = _compat_pack(tmp_path / "pack")
    calls = _spy_load_tokenizer(monkeypatch)

    tokenizer = _load_tokenizer_resilient(pack, {"model_type": "qwen4_moe"})

    assert len(calls) == 1
    path, args, _kwargs = calls[0]
    assert path == pack / "tokenizer-compat"
    assert args and args[0] == {"trust_remote_code": False}
    assert type(tokenizer._tokenizer).__name__ != "Qwen4Tokenizer"
    assert tokenizer.eos_token_id == SPECIALS.index("<|im_end|>")
    ids = tokenizer.encode("hi there")
    assert ids and tokenizer.decode(ids) == "hi there"
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hi"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    assert rendered == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"


def test_root_tokenizer_dir_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    _write_tiny_tokenizer(model / "tokenizer.json")
    (model / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "TokenizersBackend", "eos_token": "<|im_end|>"}),
        encoding="utf-8",
    )
    (model / "chat_template.jinja").write_text(TEMPLATE, encoding="utf-8")
    # A stray compat folder must not win over a root tokenizer.json.
    (model / "tokenizer-compat").mkdir()
    (model / "tokenizer-compat" / "tokenizer.json").write_text("{}", encoding="utf-8")
    calls = _spy_load_tokenizer(monkeypatch)

    tokenizer = _load_tokenizer_resilient(model, {"model_type": "qwen3"})

    assert calls == [(model, (), {})]
    assert tokenizer.decode(tokenizer.encode("hi there")) == "hi there"


def test_registry_gate_accepts_compat_tokenizer(tmp_path: Path) -> None:
    from mtplx.artifacts import inspect_model
    from mtplx.backends.registry import compatibility_for_inspection

    pack = tmp_path / "pack"
    shutil.copytree(FIXTURE, pack)
    (pack / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {}}), encoding="utf-8"
    )
    refused = compatibility_for_inspection(inspect_model(str(pack)))
    assert refused.support_level == "trust-remote-code-refused"

    _write_tiny_tokenizer(pack / "tokenizer-compat" / "tokenizer.json")
    verdict = compatibility_for_inspection(inspect_model(str(pack)))
    assert verdict.support_level != "trust-remote-code-refused"
    assert verdict.runtime_compatibility != "trust-remote-code-required"
