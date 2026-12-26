# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""The copy lane moved from Python into the engine: the switch, the figures, the people and the privacy move with it, and
nothing of the old lanes stays behind."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest

import mtplx
from mtplx import copied_text, generation
from mtplx.engine import runtime as engine
from mtplx.sampling import SamplerConfig
from tests.copy_lane_world import WIDTHS, engine_lane, needed_engine, settled
from tests.test_copy_lane_answers import _known, _SameRow, _some, _without_a_model, commanded, write  # noqa: F401

CODE = Path(mtplx.__file__).resolve().parent
ROOT = CODE.parent


def _python(*folders: Path) -> dict[Path, str]:
    return {path: path.read_text(encoding="utf-8") for folder in folders for path in sorted(folder.rglob("*.py"))}


# ---------------------------------------------------------------------------------------------- the engine


def test_an_engine_without_the_lane_is_refused(monkeypatch):
    """An older engine file beside newer Python must say so once. Otherwise copying is gone and nobody knows why."""
    module = needed_engine().native_module()
    assert not engine._check_module(module)
    monkeypatch.delattr(module, "CopyLane")
    assert "CopyLane" in engine._check_module(module)


# ---------------------------------------------------------------------------------------------- every kind of vocabulary


def _byte_level(tmp_path: Path):
    """Added words behind the vocabulary, two of them marked as ordinary text, as tool and thinking tags often are."""
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

    vocab = {piece: i for i, piece in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer, tokenizer.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tokenizer.add_special_tokens([AddedToken("<|end|>", special=True), AddedToken("<|image|>", special=True)])
    tokenizer.add_tokens([AddedToken("<tool_call>", special=False), AddedToken("</think>", special=False)])
    return tokenizer


def _with_marks_inside(tmp_path: Path):
    """The marks of the chat stand in the vocabulary itself, among the words."""
    from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers

    pieces = ["<pad>", "<eos>", "<start_of_turn>", "<end_of_turn>", *(f"<0x{byte:02X}>" for byte in range(256)), "\u2581", *"abcdefghijklmnopqrstuvwxyz<>_"]
    tokenizer = Tokenizer(models.BPE(vocab={piece: i for i, piece in enumerate(pieces)}, merges=[], byte_fallback=True, unk_token=None))
    tokenizer.normalizer = normalizers.Replace(" ", "\u2581")
    tokenizer.decoder = decoders.Sequence([decoders.Replace("\u2581", " "), decoders.ByteFallback(), decoders.Fuse()])
    tokenizer.add_special_tokens([AddedToken(piece, special=True) for piece in pieces[:4]])
    return tokenizer


@pytest.mark.parametrize("kind", [_byte_level, _with_marks_inside], ids=["behind the vocabulary", "inside the vocabulary"])
def test_every_added_word_is_a_control_word(tmp_path, kind):
    """A copied `</think>` or `<tool_call>` would switch the grammar, the thinking limit and the tool parser in the middle
    of a round. Whatever a tokenizer calls them, words that were added to it are never copied, nor what stands behind them."""
    from mlx_lm.tokenizer_utils import TokenizerWrapper
    from transformers import PreTrainedTokenizerFast

    tokenizer = TokenizerWrapper(PreTrainedTokenizerFast(tokenizer_object=kind(tmp_path)))
    needed_engine()
    speller = copied_text.speller(tokenizer)
    assert speller is not None
    added = tokenizer.get_added_vocab()
    assert len(added) == 4 and not {word: speller.text(i) for word, i in added.items() if speller.text(i)}
    text = tokenizer.encode("a passage that is written twice", add_special_tokens=False)
    for word, i in added.items():
        lane = settled(engine_lane((4, 8), speller=speller), 20.0)
        lane.read([*text, i, *text, i, *text[:20]])
        for _ in range(12):
            draft = lane.propose(8)
            if draft is not None:
                assert i not in draft.tokens, word
            lane.ordinary(1, 20.0)
            lane.wrote([text[(20 + _) % len(text)]])


# ---------------------------------------------------------------------------------------------- the switch and old settings


def test_the_switch_still_turns_copying_off(commanded, monkeypatch):  # noqa: F811
    rt = _without_a_model(_SameRow())
    monkeypatch.delenv("MTPLX_CONTEXT_COPY", raising=False)
    write(rt, SamplerConfig(temperature=1.0), 20, chat=[1, 2, 3])
    assert len(commanded.opened) == 1, "copying is on unless somebody turns it off"
    for value in ("0", "off", "false"):
        monkeypatch.setenv("MTPLX_CONTEXT_COPY", value)
        out = write(rt, SamplerConfig(temperature=1.0), 20, chat=[1, 2, 3])
        assert len(commanded.opened) == 1 and len(out.tokens) == 20 and not out.stats.context_copy_rounds, value


def test_settings_of_the_old_lane_break_nothing(commanded, monkeypatch):  # noqa: F811
    """They stand in people's shell files, one of them by our own advice. They may do nothing; they may not stop a start."""
    rt = _without_a_model(_SameRow())
    commanded.answer = [1, 2, 3, 1] * 60
    commanded.plan = staticmethod(lambda lane, room: (lane.widths[0], lane.widths[0]) if room >= lane.widths[0] else None)
    sampler = SamplerConfig(temperature=1.0)
    plain, widths = list(write(rt, sampler, 60, chat=[1, 2, 3]).tokens), commanded.opened[-1].widths
    for name, value in {
        "MTPLX_CONTEXT_COPY_K": "7", "MTPLX_CONTEXT_COPY_NGMIN": "3", "MTPLX_CONTEXT_COPY_NGMAX": "nonsense", "MTPLX_CONTEXT_COPY_MINEXT": "2",
        "MTPLX_CONTEXT_COPY_PROBATION_K": "4", "MTPLX_CONTEXT_COPY_SELF": "1", "MTPLX_CONTEXT_COPY_BATCHED": "shadow", "MTPLX_CONTEXT_COPY_GATE": "0",
        "MTPLX_RAMP_ENABLED": "1", "MTPLX_RAMP_BLOCK": "48", "MTPLX_LOOKUP_CHAIN": "1",
    }.items():
        monkeypatch.setenv(name, value)
    assert list(write(rt, sampler, 60, chat=[1, 2, 3]).tokens) == plain and commanded.opened[-1].widths == widths


# ---------------------------------------------------------------------------------------------- figures


def test_every_figure_has_a_name_its_readers_know():
    """The app, the trace tools, the request log and the gate scripts read these figures by name. A name that is gone reads
    as zero, and a check of ours has passed that way before."""
    readers = [*(CODE / "commands").glob("*.py"), *(CODE / "server").glob("flight_*.py"), *(ROOT / "scripts").glob("*.*")]
    readers += (ROOT / "apps/MTPLXApp/Sources").rglob("*.swift")
    asked: dict[str, set[str]] = {}
    for path in readers:
        if path.suffix in (".py", ".sh", ".swift"):
            text = path.read_text(encoding="utf-8")
            for name in re.findall(r"[\"'](context_copy_\w+)[\"']", text):
                if not re.search(rf"^\s*{name} \+?= ", text, flags=re.M):  # a figure of its own
                    asked.setdefault(name, set()).add(path.name)
    assert "context_copy_rounds" in asked
    figures = set(generation.GenerationStats.__dataclass_fields__)
    assert not {name: sorted(files) for name, files in asked.items() if name not in figures}
    from mtplx.server.openai import PUBLIC_MTPLX_STATS_KEYS

    known = {name for name in figures if name.startswith("context_copy_")}
    assert known <= set(PUBLIC_MTPLX_STATS_KEYS), sorted(known - set(PUBLIC_MTPLX_STATS_KEYS))


# ---------------------------------------------------------------------------------------------- nothing left behind


def test_the_old_lanes_are_gone():
    """One lane, in the engine. A forgotten old one is a second way with other rules, or a slow path through Python."""
    old = ["context_copy.py", "copy_gate.py", "draft_lookup_chain.py", "copy_lane.py"]
    assert not [name for name in old if (CODE / name).exists()]
    names = re.compile(r"\b(NgramIndex|LookupChainSlot|_PromptCopy|CopyGate)\b")
    texts = _python(CODE)
    texts |= {path: path.read_text(encoding="utf-8") for path in sorted((ROOT / "native").rglob("*")) if path.suffix in (".h", ".cpp", ".mm")}
    assert not {str(path.relative_to(ROOT)): sorted(set(found)) for path, text in texts.items() if (found := names.findall(text))}


SETTING = re.compile(r"\bMTPLX_(?:CONTEXT_COPY|RAMP|LOOKUP_CHAIN|COPY)\w*")


def test_no_manual_names_a_setting_that_is_gone():
    """What a manual, a preset or the app tells people to set has to be read by somebody."""
    read = {name for path, text in _python(CODE).items() for name in re.findall(rf"environ[^\n]*?({SETTING.pattern})", text)}
    read |= {name for path, text in _python(CODE).items() for name in re.findall(rf"_env\w*\(\s*[\"']({SETTING.pattern})", text)}
    assert "MTPLX_CONTEXT_COPY" in read
    told = {path: path.read_text(encoding="utf-8") for path in [ROOT / "README.md", *(ROOT / "docs").glob("*.md"), ROOT / "docs/releases/v3.2.0.md"] if path.exists()}
    told |= {path: path.read_text(encoding="utf-8") for path in (ROOT / "apps/MTPLXApp/Sources").rglob("*.swift")}
    told |= {CODE / name: (CODE / name).read_text(encoding="utf-8") for name in ("profiles.py", "backends/family_settings.py")}
    left = {path.name: sorted(names) for path, text in told.items() if (names := {name for name in SETTING.findall(text) if name not in read})}
    assert not left, left


def test_the_people_behind_the_old_lane_stay_named():
    """Copying from the chat came from one contributor, long blocks and finding a passage again from another."""
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "lBroth" in text and "johninthewinter" in text


def test_nothing_that_is_copied_can_be_read_in_a_log(caplog, capfd):
    """A chat is private. No text of it, and no word's number, in a log, an error, or an object somebody prints."""
    caplog.set_level(logging.DEBUG)
    secret = list(range(71_000, 71_300))
    lane = settled(engine_lane(WIDTHS, {0: 100.0, **{rows: 101.0 for rows in WIDTHS}}, control=100_000))
    lane.read([*secret, 5, 6, 7, *secret[:60]])
    draft = lane.propose(104)
    assert draft is not None and set(draft.tokens) <= set(secret)
    lane.result(draft.rows, len(draft), 90.0)
    lane.wrote(draft.tokens)
    said = [repr(lane), str(lane), repr(draft), str(draft), repr(lane.chat()), str({k: v for k, v in lane.stats().items() if k != "costs_ms"})]
    for wrong in (lambda: lane.rewind(10**9), lambda: lane.read([*secret, 2**40]), lambda: lane.wrote([71_005, "x"]), lambda: draft.mass(0)):
        with pytest.raises(Exception) as error:
            wrong()
        said.append(str(error.value))
    out = capfd.readouterr()
    said += [out.out, out.err, *(record.getMessage() for record in caplog.records)]
    assert not [text for text in said if re.search(r"\b71[0-2]\d\d\b", text)], said
