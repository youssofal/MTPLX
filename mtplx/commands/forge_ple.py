"""Stream the native MLX Qwen4 sharded embedding into Forge's SSD table."""

from __future__ import annotations

import json
import re
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from mtplx.backends.qwen4_defaults import _head_vocab_layout, resolve_qwen4_text_config

from .forge_qwen4_exp import (
    MTP_NORM_SHIFT_SUFFIXES,
    NGRAM_FILE,
    NGRAM_PRODUCTION_LAYOUT,
    Qwen4ForgeError,
    _text_config,
    is_qwen4_exp_source,
    ngram_layer,
    ngram_sidecar_layout,
    read_safetensors_header,
)

_TABLE = ".ple.ple_embedding.ngram_embedding."
_INDEX = "model.safetensors.index.json"


def _require(condition, message):
    if not condition:
        raise Qwen4ForgeError(message)


@dataclass(frozen=True)
class _Tensor:
    path: Path
    offset: int
    size: int
    dtype: str
    shape: list[int]
    repeats: int = 1

    def read(self):
        with self.path.open("rb") as src:
            src.seek(self.offset)
            data = src.read(self.size)
        _require(len(data) == self.size, f"Short read from {self.path.name}")
        return data


def _shard(path):
    from safetensors import SafetensorError, safe_open

    # Rust validates shapes, byte counts, bounds and non-overlapping offsets
    # without loading any of the tensor payloads.
    try:
        with safe_open(path, framework="np") as handle:
            header, base = read_safetensors_header(path)
            metadata = header.pop("__metadata__", None)
            _require(
                set(handle.keys()) == set(header), f"Invalid header in {path.name}"
            )
    except SafetensorError as exc:
        raise Qwen4ForgeError(f"Invalid shard {path.name}: {exc}") from exc
    tensors = {}
    for key, spec in header.items():
        start, end = spec["data_offsets"]
        tensors[key] = _Tensor(
            path, base + start, end - start, spec["dtype"], spec["shape"]
        )
    return tensors, metadata


def _write(path, header, parts):
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with path.open("xb") as out:
        out.write(len(raw).to_bytes(8, "little") + raw)
        for part in parts:
            if isinstance(part, bytes):
                out.write(part)
                continue
            with part.path.open("rb") as src:
                src.seek(part.offset)
                left = part.size
                while left:
                    count = min(left, 8 << 20)
                    data = src.read(count)
                    _require(len(data) == count, f"Short read from {part.path.name}")
                    left -= len(data)
                    if part.repeats > 1:
                        # Split wider affine groups without re-quantizing. Each
                        # subgroup keeps the source scale and bias bit for bit.
                        import numpy as np

                        out.write(np.frombuffer(data, "<u2").repeat(part.repeats))
                    else:
                        out.write(data)


def _gain(tensor):
    """MLX Qwen4 RMSNorm stores w, MTPLX stores 1+w. attach_mtp owns pre_fc."""
    import numpy as np

    _require(
        len(tensor.shape) == 1 and tensor.dtype in ("BF16", "F16", "F32"),
        "Invalid RMS gain",
    )
    data = tensor.read()
    if tensor.dtype == "BF16":
        values = (np.frombuffer(data, "<u2").astype("<u4") << 16).view("<f4")
    else:
        values = np.frombuffer(data, "<f2" if tensor.dtype == "F16" else "<f4")
    shifted = values.astype("<f4") + np.float32(1)
    _require(np.isfinite(shifted).all(), "Non-finite RMS gain")
    if tensor.dtype == "BF16":
        bits = shifted.view("<u4")
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2").tobytes()
    return shifted.astype(values.dtype).tobytes()


def _body(path, tensors, metadata, removed):
    header = {} if metadata is None else {"__metadata__": metadata}
    parts = []
    offset = 0
    changed = False
    for key, tensor in tensors.items():
        if key in removed:
            changed = True
            continue
        if key.startswith(("language_model.", "mtp.")) and key.endswith(
            MTP_NORM_SHIFT_SUFFIXES
        ):
            parts.append(_gain(tensor))
            changed = True
        else:
            parts.append(tensor)
        header[key] = {
            "dtype": tensor.dtype,
            "shape": tensor.shape,
            "data_offsets": [offset, offset + tensor.size],
        }
        offset += tensor.size
    if changed:
        # The mirror may share inodes with the source. Never truncate a link.
        if parts:
            staged = path.with_suffix(".repack")
            _write(staged, header, parts)
            staged.replace(path)
        else:
            path.unlink()
    return offset


def _table(config, tensors, prefix):
    text = resolve_qwen4_text_config(config)
    layer = ngram_layer(config)
    _require(
        layer is not None and prefix == f"language_model.model.layers.{layer}{_TABLE}",
        "Wrong PLE layer",
    )
    heads = (text["ngram_size"] - 1) * text["heads_per_ngram"]
    dim, rem = divmod(text["ple_embed_dim"], heads)
    div = text["make_ngram_vocab_size_divisible_by"]
    base = text["ngram_vocab_size_base"]
    _require(not rem and min(heads, dim, div, base) > 0, "Invalid PLE geometry")
    _, _, total = _head_vocab_layout(base, heads, 0)
    rows = ((total + div - 1) // div) * div

    fields = ("weight", "scales", "biases")
    scale = prefix + "weight_scale"
    if scale in tensors:
        t = tensors[scale]
        unit = {"BF16": b"\x80?", "F16": b"\x00<", "F32": b"\x00\x00\x80?"}
        _require(
            t.shape in ([], [1]) and t.read() == unit.get(t.dtype),
            "Non-unit PLE weight_scale",
        )
    ids = set()
    for key in tensors.keys() - {scale}:
        match = re.fullmatch(
            r"shards\.(0|[1-9]\d*)\.(weight|scales|biases)", key.removeprefix(prefix)
        )
        _require(match, f"Unexpected PLE tensor {key}")
        ids.add(int(match[1]))
    count = len(ids)
    _require(
        count
        and ids == set(range(count))
        and len(tensors.keys() - {scale}) == len(fields) * count,
        "Incomplete PLE shards",
    )
    _require(
        _text_config(config).get("split_ngram_parts", count) == count,
        "PLE shard count mismatch",
    )
    modules = [prefix + f"shards.{i}" for i in range(count)]
    bits, group = NGRAM_PRODUCTION_LAYOUT
    dtype = tensors[modules[0] + ".scales"].dtype
    layout = ngram_sidecar_layout(rows, dim, bits=bits, group=group, float_dtype=dtype)
    sections = [
        config[k] for k in ("quantization", "quantization_config") if k in config
    ]
    _require(sections, "Missing PLE quantization")
    seen = 0
    for module in modules:
        groups = set()
        for section in sections:
            rule = section.pop(module, section)
            _require(
                rule.get("mode", "affine") == "affine" and rule["bits"] == bits,
                f"Unsupported PLE quantization for {module}, expected affine Q{bits}",
            )
            groups.add(rule["group_size"])
        _require(len(groups) == 1, f"Conflicting group sizes for {module}")
        source_group = groups.pop()
        _require(
            type(source_group) is int
            and source_group >= group
            and source_group % group == 0
            and dim % source_group == 0,
            f"Cannot split {module} group size {source_group} into groups of {group}",
        )
        n = tensors[module + ".weight"].shape[0]
        for field in fields:
            key = module + "." + field
            tensor = tensors[key]
            spec = layout["ngram." + field]
            repeats = 1 if field == "weight" else source_group // group
            _require(
                n > 0
                and tensor.dtype == spec["dtype"]
                and tensor.shape == [n, spec["shape"][1] // repeats],
                f"Invalid {key}",
            )
            tensors[key] = replace(tensor, repeats=repeats)
        seen += n
    _require(seen == rows, f"PLE has {seen} rows, expected {rows}")
    return layout, [tensors[m + "." + field] for field in fields for m in modules]


def _convert(root, config):
    index = root / _INDEX
    if index.is_file():
        manifest = json.loads(index.read_text())
        mapping = manifest["weight_map"]
    elif (root / "model.safetensors").is_file():
        single = root / "model.safetensors"
        mapping = dict.fromkeys(_shard(single)[0], single.name)
    else:
        return False
    keys = {key for key in mapping if _TABLE in key}
    if not any(_TABLE + "shards." in key for key in keys):
        return False
    side = root / NGRAM_FILE
    _require(
        not side.exists()
        and not _text_config(config).get("ngram_sidecar")
        and not config.get("mlx_lm_extra_tensors", {}).get("ngram_file"),
        "Ambiguous PLE tables",
    )
    files = {}
    tensors = {}
    for name in sorted(set(mapping.values())):
        _require(
            Path(name).name == name and name.endswith(".safetensors"),
            "Invalid indexed shard path",
        )
        shard, metadata = _shard(root / name)
        _require(
            shard.keys() == {k for k, v in mapping.items() if v == name},
            f"Index mismatch in {name}",
        )
        files[name] = shard, metadata
        tensors.update({k: shard[k] for k in keys.intersection(shard)})
    prefix = next(iter(keys)).split(_TABLE)[0] + _TABLE
    layout, parts = _table(config, tensors, prefix)
    _write(side, layout, parts)
    size = 0
    for name, (shard, metadata) in files.items():
        size += _body(root / name, shard, metadata, keys)
    _require(size, "Missing model body")
    if index.is_file():
        for key in keys:
            del mapping[key]
        manifest.setdefault("metadata", {})["total_size"] = size
        staged = root / (_INDEX + ".repack")
        with staged.open("x") as out:
            json.dump(manifest, out, indent=2)
        staged.replace(index)

    _text_config(config)["ngram_sidecar"] = True
    config.setdefault("mlx_lm_extra_tensors", {})["ngram_file"] = side.name
    (root / "config.json").write_text(json.dumps(config, indent=2))
    receipt = root / ".mtplx-source.json"
    if receipt.is_file():
        archive = root / ".forge-source"
        archive.mkdir()
        receipt.replace(archive / receipt.name)
    return True


def prepare_mirror(source, destination, mirror):
    """Publish a complete pack only after all shard and tokenizer checks pass."""
    path = source / "config.json"
    config = json.loads(path.read_text()) if path.is_file() else {}
    if not is_qwen4_exp_source(config):
        from mtplx.backends import signature

        family = signature.read(config)
        if family and family.family == signature.QWEN4 and family.invalid:
            raise Qwen4ForgeError(", ".join(family.invalid))
        mirror(source, destination)
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    _require(not destination.exists(), "Destination already exists")
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".forge-") as tmp:
        stage = Path(tmp) / "pack"
        mirror(source, stage)
        try:
            converted = _convert(stage, config)
            if converted:
                _convert_tokenizer(stage)
        except (
            KeyError,
            TypeError,
            ValueError,
            IndexError,
            AttributeError,
            ArithmeticError,
            OSError,
        ) as exc:
            raise Qwen4ForgeError(f"Invalid Qwen4 pack: {exc}") from exc
        stage.rename(destination)
        return converted


def _convert_tokenizer(root):
    """Build the fast tokenizer from local ranks, without executing checkpoint code."""
    from mtplx.tokenizers.qwen4_encoder import resolve_tokenizer_json_path

    ranks = root / "tiktoken.model"
    if resolve_tokenizer_json_path(root) or not ranks.is_file():
        return
    import base64

    from tokenizers import AddedToken
    from transformers.convert_slow_tokenizer import TikTokenConverter

    class LocalRanks(TikTokenConverter):
        @staticmethod
        def load_tiktoken_bpe(path):
            vocab = {}
            for line in Path(path).read_bytes().splitlines():
                token, rank = line.split()
                decoded = base64.b64decode(token, validate=True)
                _require(decoded and decoded not in vocab, "Invalid tokenizer token")
                vocab[decoded] = int(rank)
            _require(
                set(vocab.values()) == set(range(len(vocab))), "Invalid tokenizer ranks"
            )
            return vocab

    cfg = json.loads((root / "tokenizer_config.json").read_text())
    backend = LocalRanks(
        vocab_file=str(ranks), pattern=cfg["pretokenize_regex"]
    ).converted()
    for index, entry in sorted(
        cfg["added_tokens_decoder"].items(), key=lambda pair: int(pair[0])
    ):
        token = AddedToken(**entry)
        backend.add_tokens([token])
        _require(
            backend.token_to_id(entry["content"]) == int(index),
            f"Tokenizer ID mismatch at {index}",
        )
    target = root / "tokenizer-compat"
    target.mkdir(exist_ok=True)
    with (target / "tokenizer.json").open("x") as out:
        out.write(backend.to_str())
