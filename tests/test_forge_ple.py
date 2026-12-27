"""Small affine tables with physical file boundaries independent of logical rows."""

import json

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from mtplx.commands.forge import _mirror_model_tree
from mtplx.commands.forge_ple import Qwen4ForgeError, prepare_mirror

PREFIX = "language_model.model.layers.2.ple.ple_embedding.ngram_embedding."
NORM = "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight"
MTP = "mtp.layers.0.attn_hyper_connection.hc_norm.weight"
PRE = "mtp.pre_fc_norm_hidden.weight"


def _source(root, *, indexed=True, mutate=None):
    root.mkdir()
    # The two head vocabularies have sizes 11 and 13, padded to 32 rows.
    config = {
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hc_count": 4,
            "hc_lowrank": 8,
            "ple_layer_ids": [3],
            "ngram_size": 2,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 11,
            "make_ngram_vocab_size_divisible_by": 16,
            "ple_embed_dim": 128,
            "split_ngram_parts": 11,
        },
        "quantization": {"mode": "affine", "bits": 3, "group_size": 64},
    }
    values = {PREFIX + "weight_scale": np.ones(1, np.float16)}
    for i in reversed(range(11)):
        module = PREFIX + f"shards.{i}"
        config["quantization"][module] = {"bits": 4, "group_size": 32}
        n = 2 if i == 10 else 3
        values[module + ".weight"] = np.full((n, 8), i, np.uint32)
        values[module + ".scales"] = np.full((n, 2), i + 1, np.float16)
        values[module + ".biases"] = np.full((n, 2), -i, np.float16)
    values.update({k: np.array([-0.5, 0.25], np.float16) for k in (NORM, MTP, PRE)})
    values["body"] = np.arange(4, dtype=np.uint32)
    if mutate:
        mutate(config, values)
    (root / "config.json").write_text(json.dumps(config))
    (root / ".mtplx-source.json").write_text("original")
    if not indexed:
        save_file(values, root / "model.safetensors")
        return
    mapping = {}
    for i, name in enumerate(("left", "right", "middle", "last")):
        part = dict(list(values.items())[i::4])
        file = name + ".safetensors"
        save_file(part, root / file, metadata={"format": "mlx"})
        mapping.update(dict.fromkeys(part, file))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": mapping})
    )


@pytest.mark.parametrize("indexed", [True, False])
def test_numeric_rows_and_separate_fields(tmp_path, indexed):
    src, dst = tmp_path / "src", tmp_path / "out"
    _source(src, indexed=indexed)
    before = {p: p.read_bytes() for p in src.iterdir()}
    assert prepare_mirror(src, dst, _mirror_model_tree)
    assert before == {p: p.read_bytes() for p in src.iterdir()}
    table = load_file(dst / "ngram-table.safetensors")
    rows = np.arange(32) // 3
    for field, expected in (("weight", rows), ("scales", rows + 1), ("biases", -rows)):
        actual = table["ngram." + field]
        np.testing.assert_array_equal(
            actual, np.broadcast_to(expected[:, None], actual.shape)
        )
    cfg = json.loads((dst / "config.json").read_text())
    assert cfg["text_config"]["ngram_sidecar"]
    assert cfg["quantization"] == {"bits": 3, "group_size": 64, "mode": "affine"}
    assert (dst / ".forge-source/.mtplx-source.json").read_text() == "original"
    if indexed:
        index = json.loads((dst / "model.safetensors.index.json").read_text())
        assert set(index["weight_map"]) == {NORM, MTP, PRE, "body"}
        assert index["metadata"]["total_size"] == 28
    body = {}
    for file in dst.glob("*.safetensors"):
        if file.name != "ngram-table.safetensors":
            body.update(load_file(file))
    np.testing.assert_array_equal(body["body"], np.arange(4))
    for key in (NORM, MTP):
        np.testing.assert_array_equal(body[key], [0.5, 1.25])
    np.testing.assert_array_equal(body[PRE], [-0.5, 0.25])
    assert not prepare_mirror(dst, tmp_path / "again", _mirror_model_tree)


@pytest.mark.parametrize("problem", ["truncated", "wrong_file", "traversal", "sidecar"])
def test_source_integrity(tmp_path, problem):
    src = tmp_path / "src"
    _source(src)
    index = src / "model.safetensors.index.json"
    manifest = json.loads(index.read_text())
    if problem == "truncated":
        shard = src / "left.safetensors"
        shard.write_bytes(shard.read_bytes()[:-1])
    elif problem == "sidecar":
        (src / "ngram-table.safetensors").write_bytes(b"existing")
    else:
        manifest["weight_map"][PREFIX + "weight_scale"] = (
            "../left.safetensors" if problem == "traversal" else "right.safetensors"
        )
        index.write_text(json.dumps(manifest))
    with pytest.raises(Qwen4ForgeError):
        prepare_mirror(src, tmp_path / "out", _mirror_model_tree)
    assert list(tmp_path.iterdir()) == [src]


def test_local_tokenizer_preserves_ids_and_never_loads_python(tmp_path):
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer

    src, dst = tmp_path / "src", tmp_path / "out"
    _source(src)
    (src / "tiktoken.model").write_bytes(b"YQ== 0\nYg== 1\nYWI= 2\n")
    cfg = {
        "auto_map": {"AutoTokenizer": ["custom.Tokenizer", None]},
        "pretokenize_regex": "[a-z]+",
        "added_tokens_decoder": {"3": {"content": "<end>", "special": True}},
    }
    (src / "tokenizer_config.json").write_text(json.dumps(cfg))
    (src / "custom.py").write_text("raise AssertionError")
    prepare_mirror(src, dst, _mirror_model_tree)
    tokenizer = Tokenizer.from_file(str(dst / "tokenizer-compat/tokenizer.json"))
    assert tokenizer.encode("ab<end>").ids == [2, 3]
    assert tokenizer.model.ignore_merges
    assert json.loads((dst / "tokenizer_config.json").read_text()) == cfg


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c, v: v.pop(PREFIX + "shards.2.biases"),
        lambda c, v: v.update(
            {PREFIX + "shards.9.weight": np.zeros((3, 4), np.uint32)}
        ),
        lambda c, v: v.update(
            {PREFIX + "shards.2.scales": np.zeros((3, 2), np.float32)}
        ),
        lambda c, v: v.update({PREFIX + "weight_scale": np.zeros(1, np.float16)}),
        lambda c, v: c["text_config"].update(split_ngram_parts=12),
        lambda c, v: c["text_config"].update(ngram_vocab_size_base=19),
        lambda c, v: c["text_config"].update(ple_layer_ids=[1]),
        lambda c, v: c["quantization"][PREFIX + "shards.3"].update(bits=6),
        lambda c, v: v.update({MTP: np.array([np.nan], np.float16)}),
    ],
)
def test_bad_pack_never_published(tmp_path, mutate):
    src, dst = tmp_path / "src", tmp_path / "out"
    _source(src, mutate=mutate)
    before = {p: p.read_bytes() for p in src.iterdir()}
    with pytest.raises(Qwen4ForgeError):
        prepare_mirror(src, dst, _mirror_model_tree)
    assert list(tmp_path.iterdir()) == [src]
    assert before == {p: p.read_bytes() for p in src.iterdir()}


def test_split_wide_groups_preserves_dequantized_rows(tmp_path):
    module = PREFIX + "shards.1"

    def wider(config, values):
        config["quantization"][module]["group_size"] = 64
        values[module + ".scales"] = np.array([[0.5], [2], [-0.25]], np.float16)
        values[module + ".biases"] = np.array([[-2], [3], [0.125]], np.float16)
        values[module + ".weight"][:] = 0x76543210

    src, dst = tmp_path / "src", tmp_path / "out"
    _source(src, mutate=wider)
    prepare_mirror(src, dst, _mirror_model_tree)
    table = load_file(dst / "ngram-table.safetensors")
    packed = table["ngram.weight"][3:6]
    codes = ((packed[..., None] >> (4 * np.arange(8))) & 15).reshape(3, 64)
    scales = table["ngram.scales"][3:6].repeat(32, axis=1)
    biases = table["ngram.biases"][3:6].repeat(32, axis=1)
    expected = np.tile(np.arange(8), 8) * np.array([[0.5], [2], [-0.25]]) + np.array(
        [[-2], [3], [0.125]]
    )
    np.testing.assert_array_equal(codes * scales + biases, expected)
