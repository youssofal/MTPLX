"""Lossless Qwen4 MLX repack. Operate only on a new Forge mirror."""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from .forge_qwen4_exp import (
    MTP_NORM_SHIFT_SUFFIXES,
    Qwen4ForgeError,
    ngram_sidecar_layout,
)

PREFIX = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding."


def require(ok, message):
    if not ok:
        raise Qwen4ForgeError(message)


def tokenizer(root):
    if (root / "tokenizer.json").exists() or (root / "tokenizer-compat").exists():
        return
    ref = Path.home() / ".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
    files = [
        "tokenizer_config.json",
        "tiktoken.model",
        "encoding_qwen4.py",
        "tokenization_qwen4.py",
        "processing_qwen4.py",
        "processor_config.json",
        "qwen4_detector.py",
    ]
    for name in files:
        a, b = root / name, ref / name
        if not a.is_file() or not b.is_file() or a.read_bytes() != b.read_bytes():
            return
    hashes = {
        "tokenizer.json": "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
        "tokenizer_config.json": "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9",
        "chat_template.jinja": "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
        "merges.txt": "c816d8f77053cf52c4e3f7eca130460b3f6cc72c1eac31bb0251db38a86a75dd",
        "vocab.json": "af00aa80af1c7596b813f6f4123ffc70791aeafcf903f66dc5506cf8d93b7b42",
    }
    target = root / "tokenizer-compat"
    target.mkdir()
    for name, digest in hashes.items():
        data = (ref / "tokenizer-compat" / name).read_bytes()
        require(
            hashlib.sha256(data).hexdigest() == digest,
            "Unknown tokenizer asset " + name,
        )
        (target / name).write_bytes(data)


def stream(path, header, spans):
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with path.open("xb") as out:
        out.write(len(raw).to_bytes(8, "little") + raw)
        for src, offset, size in spans:
            with src.open("rb") as f:
                f.seek(offset)
                while size:
                    chunk = f.read(min(size, 8 << 20))
                    require(chunk, "Unexpected EOF in " + src.name)
                    out.write(chunk)
                    size -= len(chunk)


def prepare_mirror(source, destination, mirror):
    """Publish the Qwen4 mirror only after all compatibility checks pass."""
    config = source / "config.json"
    if (
        not config.is_file()
        or json.loads(config.read_text()).get("model_type") != "qwen4_moe"
    ):
        mirror(source, destination)
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    require(not destination.exists(), "Destination already exists")
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".forge-") as tmp:
        stage = Path(tmp) / "pack"
        mirror(source, stage)
        try:
            repacked = normalize(stage)
        except (KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
            raise Qwen4ForgeError(f"Invalid Qwen4 checkpoint metadata: {exc}") from exc
        stage.rename(destination)
        return bool(repacked)


def normalize(root):
    config = root / "config.json"
    cfg = json.loads(config.read_text())
    if cfg.get("model_type") != "qwen4_moe":
        return
    tokenizer(root)
    index = root / "model.safetensors.index.json"
    if not index.exists():
        return
    idx = json.loads(index.read_text())
    mapping = idx["weight_map"]
    keys = {k for k in mapping if k.startswith(PREFIX)}
    if not any(k.startswith(PREFIX + "shards.") for k in keys):
        return
    require(
        all(
            Path(name).name == name and name.endswith(".safetensors")
            for name in mapping.values()
        ),
        "Invalid indexed shard path",
    )
    require("quantization" in cfg, "Missing affine quantization metadata")
    tc = cfg["text_config"]
    require(
        tc["ple_layer_ids"] == [2]
        and tc["split_ngram_parts"] == 128
        and tc["ple_embed_dim"] == 2048
        and tc["ngram_size"] == 3
        and tc["heads_per_ngram"] == 8
        and tc["ngram_vocab_size_base"] == 10000000
        and tc["make_ngram_vocab_size_divisible_by"] == 512,
        "Unsupported Qwen4 PLE geometry",
    )
    side = "ngram-table.safetensors"
    require(not (root / side).exists(), "Ambiguous PLE tables")
    spans, entries, pure = {}, {}, []
    total = 0
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        for name in sorted({mapping[k] for k in keys}):
            require(
                Path(name).name == name
                and name.startswith("model-")
                and name.endswith(".safetensors"),
                "Invalid shard name",
            )
            src = root / name
            with src.open("rb") as f:
                length = int.from_bytes(f.read(8), "little")
                require(0 < length <= 100000000, "Invalid header")
                h = json.loads(f.read(length))
            body, parts, pos = {}, [], 0
            for key, entry in h.items():
                if key == "__metadata__":
                    body[key] = entry
                    continue
                start, end = entry["data_offsets"]
                span = (src, 8 + length + start, end - start)
                require(0 <= start <= end <= src.stat().st_size - 8 - length, key)
                if key.startswith(PREFIX):
                    require(mapping.get(key) == name, "Index mismatch " + key)
                    spans[key], entries[key] = span, entry
                    total += end - start
                else:
                    require(mapping.get(key) == name, "Unexpected body tensor " + key)
                    body[key] = dict(entry, data_offsets=[pos, pos + end - start])
                    parts.append(span)
                    pos += end - start
            if parts:
                stream(stage / name, body, parts)
            else:
                pure.append(src)
        scale = PREFIX + "weight_scale"
        require(
            set(spans) == keys and len(keys) == 385 and scale in keys, "Incomplete PLE"
        )
        src, off, size = spans[scale]
        with src.open("rb") as f:
            f.seek(off)
            require(
                size == 2
                and entries[scale]["dtype"] == "BF16"
                and f.read(2) == bytes.fromhex("803f"),
                "Non-unit PLE weight_scale",
            )
        parts = []
        for field, dtype, width in [
            ("weight", "U32", 16),
            ("scales", "BF16", 4),
            ("biases", "BF16", 4),
        ]:
            for i in range(128):
                module = PREFIX + f"shards.{i}"
                key = module + "." + field
                entry = entries[key]
                require(
                    entry["dtype"] == dtype
                    and entry["shape"] == [1250028, width]
                    and spans[key][2] == 1250028 * width * (4 if width == 16 else 2),
                    key,
                )
                if field == "weight":
                    for section in ("quantization", "quantization_config"):
                        if section in cfg:
                            require(
                                cfg[section].pop(module, None)
                                == {"bits": 4, "group_size": 32, "mode": "affine"},
                                module,
                            )
                parts.append(spans[key])
        layout = ngram_sidecar_layout(160003584, 128, bits=4, group=32)
        layout["__metadata__"]["source_weight_scale_bf16_le"] = "803f"
        stream(stage / side, layout, parts)
        tc["ngram_sidecar"] = True
        cfg.setdefault("mlx_lm_extra_tensors", {})["ngram_file"] = side
        for key in keys:
            del mapping[key]
        idx["metadata"]["total_size"] -= total
        for path, obj in [(config, cfg), (index, idx)]:
            (stage / path.name).write_text(json.dumps(obj, indent=2))
        # The mirror may share inodes with the source. Never truncate in place.
        for file in stage.iterdir():
            file.replace(root / file.name)
        for src in pure:
            src.rename(stage / src.name)
    shift_norms(root)
    archive_source_manifest(root)
    return True


def archive_source_manifest(root):
    # The app checks every byte size in a root download receipt. That receipt
    # describes the upstream shards, not the converted layout.
    receipt = root / ".mtplx-source.json"
    if receipt.is_file():
        origin = root / ".forge-source"
        origin.mkdir(exist_ok=False)
        receipt.replace(origin / receipt.name)


def shift_norms(root):
    """Convert zero-centred oMLX RMS gains. pre_fc is shifted by attach_mtp."""
    import numpy as np

    mapping = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    require(
        all(
            Path(name).name == name and name.endswith(".safetensors")
            for name in mapping.values()
        ),
        "Invalid indexed shard path",
    )
    files = {
        root / name
        for key, name in mapping.items()
        if key.startswith(("language_model.", "mtp."))
        and key.endswith(MTP_NORM_SHIFT_SUFFIXES)
    }
    if (root / "mtp.safetensors").exists():
        files.add(root / "mtp.safetensors")
    probes = {
        "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight": {
            "a5b510417af69d58a777bb6e8e2c795086b0d808e2ea554a75b7df080c155c18"
        },
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight": {
            "336fba48c08dda383938bb3a878a288bd5d0f8b138b8273a8c223ef168d2a3ab",
            "7e4573127f90aefbd8af066839412d537accf3783aee557be9ca00975d260769",
        },
    }
    seen = set()
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for src in files:
            dst = Path(tmp) / src.name
            shutil.copyfile(src, dst)
            with dst.open("r+b") as f:
                size = int.from_bytes(f.read(8), "little")
                require(0 < size <= 100000000, "Invalid RMS shard header")
                header = json.loads(f.read(size))
                base = f.tell()
                payload_size = dst.stat().st_size - base
                for key, spec in header.items():
                    if not key.startswith(
                        ("language_model.", "mtp.")
                    ) or not key.endswith(MTP_NORM_SHIFT_SUFFIXES):
                        continue
                    require(spec["dtype"] == "BF16" and len(spec["shape"]) == 1, key)
                    a, b = spec["data_offsets"]
                    require(
                        0 <= a < b <= payload_size and b - a == 2 * spec["shape"][0],
                        key,
                    )
                    f.seek(base + a)
                    data = f.read(b - a)
                    if key in probes:
                        require(
                            hashlib.sha256(data).hexdigest() in probes[key],
                            "Unknown RMS convention " + key,
                        )
                        seen.add(key)
                    x = (np.frombuffer(data, "<u2").astype("<u4") << 16).view("<f4")
                    bits = (x + np.float32(1)).view("<u4")
                    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
                    f.seek(base + a)
                    f.write(rounded.astype("<u2").tobytes())
        require(seen == probes.keys(), "Missing RMS probes")
        for dst in Path(tmp).iterdir():
            dst.replace(root / dst.name)
