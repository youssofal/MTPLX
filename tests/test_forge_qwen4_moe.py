"""Qwen4-35B-A3B (qwen4_moe): the chat template and tokenizer live in
``tokenizer-compat/``, because the root tokenizer is custom code."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from mtplx.commands import forge_census
from mtplx.commands.forge_qwen4_exp import (
    NAMED_RECIPES,
    QWEN4_35B_SPEED_RECIPE,
    SPEED_RECIPE,
    TOKENIZER_COMPAT_FILES,
    copy_side_files,
    named_recipe,
)

FIXTURE = Path(__file__).parent / "fixtures" / "qwen4_moe"


@pytest.fixture
def qwen4_moe_source(tmp_path: Path) -> Path:
    """The repo's small files. The 13 MB tokenizer.json, vocab.json and
    merges.txt are stand-ins: only their presence and bytes matter here."""

    source = tmp_path / "Qwen4-35B-A3B"
    shutil.copytree(FIXTURE, source)
    compat = source / "tokenizer-compat"
    (compat / "tokenizer.json").write_text(
        '{"model": {"type": "BPE"}}', encoding="utf-8"
    )
    (compat / "vocab.json").write_text('{"a": 0}', encoding="utf-8")
    (compat / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    # Custom code and its helpers must never reach a pack.
    (source / "tokenization_qwen4.py").write_text(
        "raise SystemExit\n", encoding="utf-8"
    )
    (compat / "tiktoken.model").write_text("x", encoding="utf-8")
    (source / "generation_config.json").write_text(
        '{"temperature": 1.0}', encoding="utf-8"
    )
    (source / "README.md").write_text("# card\n", encoding="utf-8")
    return source


def test_fixture_root_tokenizer_is_custom_code() -> None:
    root = json.loads((FIXTURE / "tokenizer_config.json").read_text(encoding="utf-8"))
    compat = json.loads(
        (FIXTURE / "tokenizer-compat" / "tokenizer_config.json").read_text(
            encoding="utf-8"
        )
    )
    assert "auto_map" in root
    assert "auto_map" not in compat
    assert not (FIXTURE / "chat_template.jinja").exists()


def test_census_finds_chat_template_in_tokenizer_compat(qwen4_moe_source: Path) -> None:
    source = forge_census.Source(qwen4_moe_source)
    found = forge_census._find_chat_template(source)
    assert found is not None
    template, prefix = found
    assert prefix == "tokenizer-compat/"
    assert template == (FIXTURE / "tokenizer-compat" / "chat_template.jinja").read_text(
        encoding="utf-8"
    )
    assert forge_census._chat_template(source) == template

    census = forge_census.Census(source=str(qwen4_moe_source))
    forge_census._check_template(census, template, None)
    forge_census._check_tokenizer_source(census, source, prefix)
    assert census.template["present"] is True
    assert not [stop for stop in census.stops if "no chat template ships" in stop]
    assert census.template["tokenizer_source"] == "tokenizer-compat/"
    assert any("tokenizer: from tokenizer-compat/" in line for line in census.lines())


def test_census_root_template_still_wins(qwen4_moe_source: Path) -> None:
    (qwen4_moe_source / "chat_template.jinja").write_text(
        "root template", encoding="utf-8"
    )
    found = forge_census._find_chat_template(forge_census.Source(qwen4_moe_source))
    assert found == ("root template", "")


def test_census_without_any_template_stops(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    source = forge_census.Source(tmp_path)
    assert forge_census._find_chat_template(source) is None
    census = forge_census.Census(source=str(tmp_path))
    forge_census._check_template(census, None, None)
    forge_census._check_tokenizer_source(census, source, None)
    assert any("no chat template ships" in stop for stop in census.stops)
    assert "tokenizer_source" not in census.template


def test_copy_side_files_promotes_tokenizer_compat(
    qwen4_moe_source: Path, tmp_path: Path
) -> None:
    pack = tmp_path / "pack"
    pack.mkdir()
    assert copy_side_files(qwen4_moe_source, pack) == "tokenizer-compat/"
    for name in TOKENIZER_COMPAT_FILES:
        assert (pack / name).read_bytes() == (
            qwen4_moe_source / "tokenizer-compat" / name
        ).read_bytes()
    tokenizer_config = json.loads(
        (pack / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    assert tokenizer_config.get("tokenizer_class") != "Qwen4Tokenizer"
    assert (pack / "generation_config.json").is_file()
    assert (pack / "README.md").is_file()
    assert not list(pack.glob("*.py"))
    assert not (pack / "tiktoken.model").exists()
    assert not (pack / "tokenizer-compat").exists()


def test_promoted_pack_root_has_no_auto_map(
    qwen4_moe_source: Path, tmp_path: Path
) -> None:
    pack = tmp_path / "pack"
    pack.mkdir()
    copy_side_files(qwen4_moe_source, pack)
    for path in pack.glob("*.json"):
        loaded = json.loads(path.read_text(encoding="utf-8"))
        assert "auto_map" not in loaded, path.name


def test_root_auto_map_json_is_copied_without_auto_map(tmp_path: Path) -> None:
    source = tmp_path / "src"
    source.mkdir()
    (source / "tokenizer.json").write_text("{}", encoding="utf-8")
    (source / "processor_config.json").write_text(
        '{"auto_map": {"AutoProcessor": "x.Y"}, "processor_class": "P"}',
        encoding="utf-8",
    )
    (source / "broken.json").write_text("{not json", encoding="utf-8")
    pack = tmp_path / "pack"
    pack.mkdir()
    report: dict[str, list[str]] = {}
    assert copy_side_files(source, pack, report=report) == "root"
    assert (pack / "tokenizer.json").is_file()
    text = (pack / "processor_config.json").read_text(encoding="utf-8")
    assert json.loads(text) == {"processor_class": "P"}
    assert text.endswith("\n")
    assert not (pack / "broken.json").exists()
    assert report["stripped_auto_map"] == ["processor_config.json"]
    assert report["skipped_unparseable"] == ["broken.json"]


def test_root_tokenizer_and_vision_jsons_keep_all_but_auto_map(
    tmp_path: Path,
) -> None:
    source = tmp_path / "src"
    source.mkdir()
    (source / "tokenizer.json").write_text('{"model": {}}', encoding="utf-8")
    tokenizer_config = {
        "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]},
        "tokenizer_class": "Qwen4Tokenizer",
        "model_max_length": 262144,
        "eos_token": "<|im_end|>",
    }
    preprocessor_config = {
        "auto_map": {"AutoImageProcessor": "image_processing.X"},
        "patch_size": 16,
        "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5],
    }
    video_config = {"patch_size": 16, "temporal_patch_size": 2, "fps": 2.0}
    for name, body in (
        ("tokenizer_config.json", tokenizer_config),
        ("preprocessor_config.json", preprocessor_config),
        ("video_preprocessor_config.json", video_config),
    ):
        (source / name).write_text(json.dumps(body), encoding="utf-8")
    pack = tmp_path / "pack"
    pack.mkdir()
    report: dict[str, list[str]] = {}
    assert copy_side_files(source, pack, report=report) == "root"
    for name, body in (
        ("tokenizer_config.json", tokenizer_config),
        ("preprocessor_config.json", preprocessor_config),
        ("video_preprocessor_config.json", video_config),
    ):
        loaded = json.loads((pack / name).read_text(encoding="utf-8"))
        assert "auto_map" not in loaded, name
        assert loaded == {k: v for k, v in body.items() if k != "auto_map"}, name
    assert (pack / "video_preprocessor_config.json").read_bytes() == (
        source / "video_preprocessor_config.json"
    ).read_bytes()
    assert sorted(report["stripped_auto_map"]) == [
        "preprocessor_config.json",
        "tokenizer_config.json",
    ]


def test_flash_next_layout_keeps_root_tokenizer(tmp_path: Path) -> None:
    source = tmp_path / "Qwen3.8-Flash-Next"
    compat = source / "tokenizer-compat"
    compat.mkdir(parents=True)
    (source / "tokenizer.json").write_text('{"root": true}', encoding="utf-8")
    (source / "tokenizer_config.json").write_text(
        '{"tokenizer_class": "Qwen2Tokenizer"}', encoding="utf-8"
    )
    (source / "chat_template.jinja").write_text("root", encoding="utf-8")
    (compat / "tokenizer.json").write_text('{"compat": true}', encoding="utf-8")
    pack = tmp_path / "pack"
    pack.mkdir()
    assert copy_side_files(source, pack) == "root"
    assert json.loads((pack / "tokenizer.json").read_text(encoding="utf-8")) == {
        "root": True
    }
    assert (pack / "chat_template.jinja").read_text(encoding="utf-8") == "root"
    assert json.loads((pack / "tokenizer_config.json").read_text(encoding="utf-8")) == {
        "tokenizer_class": "Qwen2Tokenizer"
    }


def test_qwen4_35b_recipe_alias_is_the_speed_body() -> None:
    assert QWEN4_35B_SPEED_RECIPE == "qwen4-35b-a3b-optimized-speed"
    alias = named_recipe(QWEN4_35B_SPEED_RECIPE)
    speed = named_recipe(SPEED_RECIPE)
    assert alias.pop("name") == QWEN4_35B_SPEED_RECIPE
    assert speed.pop("name") == SPEED_RECIPE
    assert alias == speed
    assert NAMED_RECIPES[QWEN4_35B_SPEED_RECIPE] is not NAMED_RECIPES[SPEED_RECIPE]


def test_forge_resolves_qwen4_35b_recipe_name() -> None:
    from mtplx.commands import forge

    resolved = forge._read_recipe(QWEN4_35B_SPEED_RECIPE)
    assert resolved["name"] == QWEN4_35B_SPEED_RECIPE
    assert resolved["body_bits"] == 4 and resolved["qwen4_qsa_8bit"] is True


def test_forge_local_public_id_for_qwen4_35b_branded_name(tmp_path: Path) -> None:
    from mtplx.default_models import public_model_id_for_ref

    name = "Qwen4-35B-A3B-MTPLX-Optimized-Speed"
    assert (
        public_model_id_for_ref(str(tmp_path / name))
        == "mtplx-qwen4-35b-a3b-optimized-speed"
    )


def test_copy_side_files_copies_extensionless_license_and_notice(
    qwen4_moe_source: Path, tmp_path: Path
) -> None:
    (qwen4_moe_source / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    (qwen4_moe_source / "NOTICE").write_text("Powered by MTPLX\n", encoding="utf-8")
    pack = tmp_path / "pack"
    pack.mkdir()
    assert copy_side_files(qwen4_moe_source, pack) == "tokenizer-compat/"
    assert (pack / "LICENSE").read_text(encoding="utf-8") == "Apache-2.0\n"
    assert (pack / "NOTICE").read_text(encoding="utf-8") == "Powered by MTPLX\n"


@pytest.mark.parametrize(
    "missing_key",
    (
        "hidden_size",
        "num_hidden_layers",
        "num_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "hc_count",
        "ple_layer_ids",
    ),
)
def test_qwen4_moe_requires_explicit_geometry_while_qwen4_exp_keeps_fallback(
    missing_key: str,
) -> None:
    from mtplx.backends import signature
    from mtplx.backends.geometry import Geometry

    full_cfg = json.loads((FIXTURE / "config.json").read_text(encoding="utf-8"))
    # Complete qwen4_moe fixture resolves cleanly with zero missing geometry keys.
    assert signature.missing_qwen4_moe_geometry_keys(full_cfg) == ()
    full_geom = Geometry.from_config(full_cfg)
    assert (full_geom.width, full_geom.layers) == (2048, 40)

    # Dropping any required geometry key rejects qwen4_moe instead of inheriting Flash-Next.
    partial_cfg = json.loads((FIXTURE / "config.json").read_text(encoding="utf-8"))
    partial_cfg["text_config"].pop(missing_key)
    assert signature.missing_qwen4_moe_geometry_keys(partial_cfg) == (missing_key,)
    with pytest.raises(KeyError, match=missing_key):
        signature.explicit_blocks(partial_cfg["text_config"])
    with pytest.raises(KeyError, match=missing_key):
        Geometry.from_config(partial_cfg)

    census = forge_census.Census(source="partial-qwen4-moe")
    forge_census._read_config(census, partial_cfg)
    assert any(missing_key in stop for stop in census.stops)

    # Flash-Next (qwen4_exp) still retains default fallback when geometry keys are omitted.
    exp_minimal = {
        "model_type": "qwen4_exp",
        "text_config": {"model_type": "qwen4_exp_text"},
    }
    assert signature.missing_qwen4_moe_geometry_keys(exp_minimal) == ()
    exp_geom = Geometry.from_config(exp_minimal)
    assert (exp_geom.width, exp_geom.layers) == (2560, 48)
