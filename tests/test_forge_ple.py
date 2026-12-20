import json

import pytest

from mtplx.commands.forge_ple import (
    PREFIX,
    Qwen4ForgeError,
    archive_source_manifest,
    normalize,
    prepare_mirror,
    stream,
)


def test_receipt_preserved_without_marking_pack_as_download(tmp_path):
    original = tmp_path / "original"
    original.write_bytes(b"source sizes")
    receipt = tmp_path / ".mtplx-source.json"
    receipt.hardlink_to(original)
    archive_source_manifest(tmp_path)
    assert not receipt.exists()
    assert (
        tmp_path / ".forge-source" / receipt.name
    ).read_bytes() == original.read_bytes()


def test_stream_in_numeric_shard_order(tmp_path):
    source = tmp_path / "in"
    source.write_bytes(b"102")
    target = tmp_path / "out"
    stream(target, {}, [(source, 2, 1), (source, 0, 2)])
    assert target.read_bytes()[16:] == b"210"
    with pytest.raises(Qwen4ForgeError, match="EOF"):
        stream(tmp_path / "short", {}, [(source, 2, 2)])


def test_unsupported_shards_refused_before_rewrite(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type":"qwen4_moe"}')
    (tmp_path / "tokenizer.json").write_text("{}")
    index = tmp_path / "model.safetensors.index.json"
    before = json.dumps(
        {"weight_map": {PREFIX + "shards.0.weight": "../bad.safetensors"}}
    )
    index.write_text(before)
    with pytest.raises(Qwen4ForgeError, match="Invalid indexed shard path"):
        normalize(tmp_path)
    assert index.read_text() == before


def test_other_family_unchanged(tmp_path):
    config = tmp_path / "config.json"
    config.write_text('{"model_type":"other"}')
    normalize(tmp_path)
    assert config.read_text() == '{"model_type":"other"}'


def test_failed_repack_does_not_publish_partial_weights(tmp_path):
    from mtplx.commands.forge import _mirror_model_tree

    src = tmp_path / "source"
    src.mkdir()
    dst = tmp_path / "dest"
    (src / "config.json").write_text('{"model_type":"qwen4_moe"}')
    (src / "tokenizer.json").write_text("{}")
    index = src / "model.safetensors.index.json"
    index.write_text(
        json.dumps({"weight_map": {PREFIX + "shards.0.weight": "model-1.safetensors"}})
    )
    with pytest.raises(Qwen4ForgeError, match="Missing affine"):
        prepare_mirror(src, dst, _mirror_model_tree)
    assert not dst.exists()
    assert index.exists()
    assert list(tmp_path.iterdir()) == [src]
