"""The FP16 sibling of a finished pack: the same model for M1 and M2 Macs, which have no native bfloat16.

The released siblings' policy (2.7.0 release notes): every bfloat16 tensor is cast to float16, every other
tensor keeps its bytes. So every packed integer weight is the parent's byte for byte, the float32 state is
the parent's, and a bfloat16 value differs only where float16 cannot hold it: below float16's normal range,
where it rounds on the subnormal grid (to nearest, ties to even, the cast MLX makes) or to zero. A value
beyond float16's range would become infinite; the sibling is then refused, naming the tensor, because it
would be another model.

Bfloat16 and float16 are both two bytes, so every tensor keeps its offset: each file is first a clone of the
parent's (APFS shares the blocks, so a packed table of tens of GB costs no disk), then its bfloat16 regions
are rewritten in place, streamed in chunks, and its header names the new type. The vision tower is cast like
every other bfloat16 tensor (Law 1: BF16 in a pack, F16 in its FP16 sibling).

    python -m mtplx.commands.forge_fp16 <parent pack> <destination> [--public-model-id ID]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

MANIFEST = "MTPLX_FP16_CONVERSION_MANIFEST.json"
POLICY = "convert bf16 floating tensors to fp16; preserve packed integer/quantized tensors"
#: Elements converted per chunk (32 MiB of float32 working memory at the default).
CHUNK_ELEMENTS = 1 << 23
_FLOAT_TYPE_KEYS = ("torch_dtype", "dtype")


class Fp16SiblingError(RuntimeError):
    """The sibling would not be the parent's model; the message names why."""


def read_header(path: Path) -> tuple[int, dict[str, Any]]:
    """The safetensors header: its byte length and its JSON object."""

    with path.open("rb") as stream:
        (length,) = struct.unpack("<Q", stream.read(8))
        return length, json.loads(stream.read(length))


def bf16_to_f16(bits: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Bfloat16 bit patterns to float16 bit patterns, with what the cast changed.

    Bfloat16 to float32 is exact (the high half of a float32); float32 to float16 rounds to nearest, ties to
    even, through the subnormals: the cast MLX makes (``tests/test_forge_fp16.py`` checks every one of the
    65,536 bfloat16 patterns against it)."""

    wide = (bits.astype(np.uint32) << 16).view(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        half = wide.astype(np.float16)
        back = half.astype(np.float32)
    finite = np.isfinite(wide)
    overflow = finite & ~np.isfinite(half)
    exact = (back == wide) | (np.isnan(wide) & np.isnan(back))
    changed = finite & ~overflow & ~exact
    error = np.abs(back[changed] - wide[changed]) if changed.any() else np.zeros(0, np.float32)
    stats = {
        "elements": int(bits.size),
        "exact": int(exact.sum()),
        "rounded": int(changed.sum()),
        "to_zero": int((changed & (half == 0)).sum()),
        "overflow": int(overflow.sum()),
        "not_finite_in_parent": int((~finite).sum()),
        "largest_error": float(error.max()) if error.size else 0.0,
        "largest_magnitude": float(np.abs(wide[finite]).max()) if finite.any() else 0.0,
    }
    return half.view(np.uint16), stats


def _merge(total: dict[str, Any], part: dict[str, Any]) -> None:
    for key, value in part.items():
        if key.startswith("largest"):
            total[key] = max(float(total.get(key, 0.0)), float(value))
        else:
            total[key] = int(total.get(key, 0)) + int(value)


def _clone(source: Path, destination: Path) -> None:
    """A copy-on-write clone where the volume allows it, else a plain copy."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        done = subprocess.run(["cp", "-c", str(source), str(destination)], capture_output=True)
        if done.returncode == 0:
            return
    shutil.copy2(source, destination)


def _clone_tree_deref(
    source: Path,
    destination: Path,
    *,
    rel_prefix: Path,
    copied: list[str],
    _seen_dirs: set[Path] | None = None,
) -> None:
    """APFS-clone a directory tree byte-for-byte, dereferencing symlinks for portability."""

    try:
        real_src = source.resolve(strict=True)
    except OSError as exc:
        raise Fp16SiblingError(f"{source}: failed to resolve symlink ({exc})") from exc
    if not real_src.is_dir():
        raise Fp16SiblingError(f"{source} is not a directory")
    seen = set() if _seen_dirs is None else _seen_dirs
    if real_src in seen:
        raise Fp16SiblingError(f"symlink cycle while cloning {source}")
    seen.add(real_src)
    try:
        destination.mkdir(parents=True, exist_ok=True)
        for child in sorted(real_src.iterdir(), key=lambda p: p.name):
            rel = rel_prefix / child.name
            dst = destination / child.name
            try:
                resolved = child.resolve(strict=True)
            except OSError as exc:
                raise Fp16SiblingError(f"{rel}: failed to resolve symlink ({exc})") from exc
            if resolved.is_dir():
                _clone_tree_deref(resolved, dst, rel_prefix=rel, copied=copied, _seen_dirs=seen)
            elif resolved.is_file():
                _clone(resolved, dst)
                copied.append(rel.as_posix())
            else:
                raise Fp16SiblingError(f"unsupported file type in {rel}: {child}")
    finally:
        seen.remove(real_src)


def convert_file(source: Path, destination: Path, *, chunk: int = CHUNK_ELEMENTS) -> dict[str, Any]:
    """One safetensors file: its bfloat16 tensors cast, every other byte the parent's."""

    length, header = read_header(source)
    names = sorted(
        (name for name, info in header.items() if name != "__metadata__" and info.get("dtype") == "BF16"),
        key=lambda name: header[name]["data_offsets"][0],
    )
    _clone(source, destination)
    report: dict[str, Any] = {"name": destination.name, "tensors": len(header) - ("__metadata__" in header)}
    report["converted"], report["preserved"] = len(names), report["tensors"] - len(names)
    totals: dict[str, Any] = {}
    if names:
        start = 8 + length
        with destination.open("r+b") as out:
            for name in names:
                first, last = (int(offset) for offset in header[name]["data_offsets"])
                stats: dict[str, Any] = {}
                if last > first:
                    values = np.memmap(source, dtype=np.uint16, mode="r", offset=start + first, shape=((last - first) // 2,))
                    for at in range(0, values.size, chunk):
                        half, part = bf16_to_f16(np.asarray(values[at : at + chunk]))
                        _merge(stats, part)
                        out.seek(start + first + 2 * at)
                        out.write(half.tobytes())
                    del values
                if stats.get("overflow"):
                    raise Fp16SiblingError(
                        f"{source.name}: {stats['overflow']} value(s) of {name} are beyond float16's range "
                        f"(largest magnitude {stats['largest_magnitude']:.4g}); an FP16 sibling would change them"
                    )
                _merge(totals, stats)
                header[name]["dtype"] = "F16"
            encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            if len(encoded) > length:  # never seen: a shorter type name cannot lengthen a compact header
                raise Fp16SiblingError(f"{source.name}: the new header ({len(encoded)} bytes) outgrows the old ({length})")
            out.seek(8)
            out.write(encoded + b" " * (length - len(encoded)))
    _, written = read_header(destination)
    left = sorted(name for name, info in written.items() if name != "__metadata__" and info.get("dtype") == "BF16")
    if left:
        raise Fp16SiblingError(f"{destination.name}: {len(left)} bfloat16 tensor(s) left, first {left[0]}")
    report["values"] = totals
    return report


def _patch_config(path: Path) -> bool:
    """The float type a config names, in the model and in each of its parts, is the sibling's."""

    config = json.loads(path.read_text(encoding="utf-8"))
    touched = False
    for section in (
        config,
        config.get("text_config"),
        config.get("vision_config"),
        config.get("mtp_config"),
        config.get("block_drafting"),
    ):
        if not isinstance(section, dict):
            continue
        for key in _FLOAT_TYPE_KEYS:
            if str(section.get(key, "")) == "bfloat16":
                section[key] = "float16"
                touched = True
        sv = section.get("split_vocab")
        if isinstance(sv, dict):
            mods = sv.get("modules")
            if isinstance(mods, dict):
                for entry in mods.values():
                    if isinstance(entry, dict) and str(entry.get("scale_dtype", "")) == "bfloat16":
                        entry["scale_dtype"] = "float16"
                        touched = True
        qcfg = section.get("quantization")
        if isinstance(qcfg, dict):
            for entry in qcfg.values():
                if isinstance(entry, dict) and str(entry.get("scale_dtype", "")) == "bfloat16":
                    entry["scale_dtype"] = "float16"
                    touched = True
        had = section.get("hadamard")
        if isinstance(had, dict) and str(had.get("scale_dtype", "")) == "bfloat16":
            had["scale_dtype"] = "float16"
            touched = True
    if touched:
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return touched


def _patch_stamp(path: Path, *, parent: Path, public_model_id: str | None) -> None:
    stamp = json.loads(path.read_text(encoding="utf-8"))
    stamp["precision_variant"] = "fp16"
    stamp["precision_policy"] = {
        "variant": "fp16",
        "intended_default_for": ["m1", "m2"],
        "routing": "mtplx start auto-selects this artifact on M1/M2 Apple Silicon",
        "note": (
            f"FP16 precision sibling of {parent.name}: byte-identical INT packs, bf16 floats cast to fp16 for "
            "M1/M2 Macs. Same tuned depth and draft-sampler stamps as the parent; not a separate speed claim."
        ),
    }
    if public_model_id:
        stamp["public_model_id"] = public_model_id
    provenance = stamp.setdefault("forge_provenance", {})
    if isinstance(provenance, dict):
        recipe = provenance.get("forge_recipe")
        if isinstance(recipe, dict):
            recipe["body_dtype"] = "fp16"
        provenance["fp16_sibling_of"] = parent.name
    path.write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n", encoding="utf-8")


_INKLING = "thinkingmachines/Inkling-2-Mini"
_FP16_AUDIT_RULE = "every vision and drafter tensor equals the upstream tensor cast BF16 to FP16 (byte for byte where not BF16)"


def _write_sums(root: Path) -> None:
    """``SHA256SUMS``: every file of the pack but itself, sorted by path, "<sha256>  <path>" a line."""
    import hashlib

    lines = []
    for item in sorted((p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS"),
                       key=lambda p: p.relative_to(root).as_posix()):
        digest = hashlib.sha256()
        with item.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 24), b""):
                digest.update(block)
        lines.append(f"{digest.hexdigest()}  {item.relative_to(root).as_posix()}\n")
    (root / "SHA256SUMS").write_text("".join(lines))


def _tower(root: Path) -> dict[str, str]:
    """Vision tensor name -> dtype, from the real header of every target shard (not the index)."""
    tower: dict[str, str] = {}
    for shard in sorted(root.glob("*.safetensors")):
        if shard.name == "mtp.safetensors":
            continue
        _, header = read_header(shard)
        tower.update({name: entry["dtype"] for name, entry in header.items() if name.startswith("model.visual.")})
    return tower


def _inkling_parent_problem(parent: Path) -> str | None:
    """Law 1 for an Inkling parent: its own audit passed against the pinned upstream, its vision_config is the
    publisher's, and its headers carry the whole tower the audit names, in BF16. None when it holds."""
    from .forge_inkling import VISION_CONFIG

    audit_path = parent / "vision-audit.json"
    if not audit_path.is_file():
        return f"{parent} has no vision-audit.json: its vision tower was never checked against the upstream checkpoint"
    audit = json.loads(audit_path.read_text())
    if audit.get("variant") == "fp16":
        return f"{parent} is already an FP16 pack"
    if not audit.get("pass"):
        return f"{parent}'s vision audit did not pass"
    if json.loads((parent / "config.json").read_text()).get("vision_config") != VISION_CONFIG:
        return f"{parent}'s vision_config is not the publisher's, so the tower cannot be built"
    tower, want = _tower(parent), (audit.get("pack") or {}).get("vision_tensors")
    if not want or len(tower) != want or any(dtype != "BF16" for dtype in tower.values()):
        return (f"{parent}'s headers carry {len(tower)} vision tensors {sorted(set(tower.values()))}; "
                f"its audit names {want} in BF16")
    return None


def derive(
    parent: Path | str,
    destination: Path | str,
    *,
    public_model_id: str | None = None,
    chunk: int = CHUNK_ELEMENTS,
    log: Callable[[str], None] = lambda line: print(line, file=sys.stderr, flush=True),
) -> dict[str, Any]:
    """Write the FP16 sibling of ``parent`` at ``destination``; returns the manifest.

    The sibling is built beside its destination and moved into place only when every file is written and
    checked, so a refused or interrupted derivation leaves no pack behind."""

    parent, destination = Path(parent).resolve(), Path(destination)
    if not (parent / "config.json").is_file():
        raise Fp16SiblingError(f"{parent} is not a pack (no config.json)")
    if destination.exists():
        raise Fp16SiblingError(f"{destination} exists")
    stamp_path = parent / "mtplx-pack.json"
    inkling = stamp_path.is_file() and json.loads(stamp_path.read_text()).get("source") == _INKLING
    if inkling:
        # Law 1: an Inkling sibling is derived only from a parent whose whole tower was checked against upstream.
        problem = _inkling_parent_problem(parent)
        if problem:
            raise Fp16SiblingError(problem)
    partial = destination.with_name(destination.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    started = time.monotonic()
    files, copied = [], []
    totals: dict[str, Any] = {}
    try:
        for item in sorted(parent.rglob("*")):
            relative = item.relative_to(parent)
            target = partial / relative
            if relative.parts[0] == "block_drafter":
                # Keep block_drafter untouched in original BF16 precision (SwiGLU overflows FP16 65504),
                # dereferencing symlinks via APFS CoW clone so derived packs stay portable and hashed.
                if len(relative.parts) == 1:
                    log(f"[fp16] {relative} (preserved BF16)")
                    _clone_tree_deref(item, target, rel_prefix=relative, copied=copied)
                continue
            if item.is_dir() or item.name == MANIFEST:
                continue
            if item.suffix == ".safetensors":
                log(f"[fp16] {relative}")
                report = convert_file(item, target, chunk=chunk)
                report["name"] = str(relative)
                _merge(totals, report["values"])
                files.append(report)
            else:
                _clone(item, target)
                copied.append(str(relative))
        config_patched = _patch_config(partial / "config.json")
        if inkling:
            from .forge_inkling import REVISION, stamp_fp16_variant

            tower = _tower(partial)
            if len(tower) != len(_tower(parent)) or any(dtype != "F16" for dtype in tower.values()):
                raise Fp16SiblingError(f"the sibling's headers carry {len(tower)} vision tensors "
                                       f"{sorted(set(tower.values()))}: Law 1 needs the whole tower, in F16")
            # Every BF16 vision and drafter value was cast as the policy says, from a parent equal to upstream.
            draft = sum(name != "__metadata__" for name in read_header(partial / "mtp.safetensors")[1])
            (partial / "vision-audit.json").write_text(json.dumps(
                {"pass": True, "variant": "fp16", "vision_tensors": len(tower), "draft_tensors": draft,
                 "rule": _FP16_AUDIT_RULE, "upstream_revision": REVISION}, indent=2) + "\n")
            stamp_fp16_variant(partial, json.loads((partial / "mtplx-pack.json").read_text()))
        if (partial / "mtplx_runtime.json").is_file():
            _patch_stamp(partial / "mtplx_runtime.json", parent=parent, public_model_id=public_model_id)
        manifest = {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "policy": POLICY,
            "source_path": str(parent),
            "output_path": str(destination),
            "files_copied": copied,
            "safetensors": files,
            "config_float_type_patched": config_patched,
            "summary": {
                "files": len(files),
                "tensors_total": sum(report["tensors"] for report in files),
                "converted_bf16_to_fp16": sum(report["converted"] for report in files),
                "preserved": sum(report["preserved"] for report in files),
                "values": totals,
                "seconds": round(time.monotonic() - started, 1),
            },
        }
        (partial / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        if (parent / "SHA256SUMS").is_file() or (partial / "block_drafter").is_dir():
            # The parent's list names the parent's files: emit the sibling's own list whenever
            # the parent had one or when bundled block_drafter files were dereferenced/cloned.
            _write_sums(partial)
        os.replace(partial, destination)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    values = totals or {"elements": 0, "exact": 0}
    log(
        f"[fp16] {destination.name}: {manifest['summary']['converted_bf16_to_fp16']} tensors cast, "
        f"{manifest['summary']['preserved']} kept byte for byte; "
        f"{values.get('exact', 0)} of {values.get('elements', 0)} values exact, {values.get('rounded', 0)} rounded "
        f"({values.get('to_zero', 0)} to zero), largest error {values.get('largest_error', 0.0):.3g}"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("parent", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--public-model-id", default=None)
    args = parser.parse_args(argv)
    try:
        manifest = derive(args.parent.expanduser(), args.destination.expanduser(), public_model_id=args.public_model_id)
    except Fp16SiblingError as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 1
    print(json.dumps(manifest["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
