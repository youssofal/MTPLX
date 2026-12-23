"""Forge convert lane for the Qwen3.8-Flash-Next family (``qwen4_exp``).

The pinned mlx-lm has no ``qwen4_exp`` architecture, so the flat
``mlx_lm convert`` lane cannot see a Flash-Next source at all (issue #390:
``forge build`` on any Flash-Next fine-tune died with ``Model type qwen4_exp
not supported`` while the official packs were converted out of band and
``forge verify --stamp``ed). This module is that out-of-band lane, in tree:

* **n-gram sidecar** -- the 51B PLE table (128 bf16 shards, ~95 GiB) is never
  materialized. Each shard is quantized row-wise and streamed into
  ``ngram-table.safetensors`` in the layout ``NGramTable.attach_sidecar``
  reads (``ngram.weight``/``scales``/``biases`` + ``ngram_bits``/
  ``ngram_group_size`` metadata). Two minutes, ~800 MB peak.
* **body** -- MTPLX's own ``mtplx.models.qwen4_exp`` backend with
  ``ngram_sidecar=True`` (the table registers no parameter), the model's
  convert-time ``quant_predicate`` (the Optimized Speed recipe) layered under
  any ``module_overrides``, and a **per-tensor** evaluation loop: mlx-lm's
  ``save_model`` evaluates a whole ~5 GiB shard's lazy sanitize+quantize graph
  in one Metal command buffer, which trips the GPU watchdog
  (``kIOGPUCommandBufferCallbackErrorTimeout``) on this 180B graph.
* **MTP sidecar** -- the head in the layout ``Model.attach_mtp`` loads: packed
  ``experts.gate_up_proj`` split into ``switch_mlp.{gate,up}_proj``, the
  zero-centered ``(1+w)`` norms shifted (``pre_fc_norm_*`` excluded: attach_mtp
  shifts those itself), per-module quant mirroring the trunk recipe.

Vision graft, MTP sidecar validation, verify and stamping are the ordinary
``_cmd_build`` steps that follow this lane.
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import shutil
import struct
import time
from pathlib import Path
from typing import Any, Callable

from mtplx.backends.fences import STAGED_NGRAM_LAYOUT

NGRAM_FILE = "ngram-table.safetensors"
MTP_FILE = "mtp.safetensors"
NGRAM_KEY = "model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{index}.weight"
NGRAM_KEY_TEMPLATES = (
    "model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{index}.weight",
    "model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{index}.weight",
)
NGRAM_COMBINED_KEYS = (
    "model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.weight",
    "model.layers.{layer}.ple.ple_embedding.ngram_embedding.weight",
)
GDN_PROJ_SUFFIXES = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_qkvz",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_ba",
    "linear_attn.in_proj_b",
    "linear_attn.in_proj_a",
    "linear_attn.out_proj",
)
TOKENIZER_ASSET_SUBDIRS = ("tokenizer-compat", "tiktoken")

#: The runtime's fixed-M4 verify lane (qwen4_fixed_verify) pins the production
#: sidecar layout to 4-bit / 32-group; other widths load but are refused at the
#: first request. One value, read by the guard and by this lane.
NGRAM_PRODUCTION_LAYOUT = STAGED_NGRAM_LAYOUT

QUALITY_RECIPE = "flash-next-optimized-quality"
SPEED_RECIPE = "flash-next-optimized-speed"
QWEN4_BARE_SPEED_RECIPE = "qwen4-bare-speed"
QWEN4_SPEED_RECIPE = "qwen4-optimized-speed"
QWEN4_SPEED_GDN16_RECIPE = "qwen4-optimized-speed-gdn16"
QWEN4_SPEED_GDN8_RECIPE = "qwen4-optimized-speed-gdn8"
QWEN4_QUALITY_RECIPE = "qwen4-optimized-quality"
QUALITY_RECIPES = frozenset({QUALITY_RECIPE, QWEN4_QUALITY_RECIPE})
BARE_SPEED_KEEP_BF16_SUFFIXES = (
    "input_mix_weight_down",
    "input_mix_weight_up",
    "block_inject_weight",
    "ple.key_proj",
    "ple.value_proj",
    "ngram_embedding",
)
BARE_SPEED_EIGHT_BIT_SUFFIXES = (
    "embed_tokens",
    "lm_head",
    "linear_attn.out_proj",
    "mlp.gate",
    "shared_expert_gate",
    "shared_expert.gate_proj",
    "shared_expert.up_proj",
    "shared_expert.down_proj",
    "indexer.index_qk_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
)
QUALITY_NAME = "Qwen3.8-Flash-Next-MTPLX-Optimized-Quality"
QUALITY_REPO = f"Youssofal/{QUALITY_NAME}"
QUALITY_SERVED_ID = "mtplx-flash-next-optimized-quality"
QUALITY_ENGINE_FLOOR = "2.12.0"
OFFICIAL_SOURCE_REPO = "Qwen/Qwen3.8-Flash-Next"

# Family-qualified names follow the standalone converter's speed recipe.
# Quality deliberately retains the production Q4 table, independently of body bits.
NAMED_RECIPES = {
    SPEED_RECIPE: {
        "body_bits": 4, "body_group_size": 32, "body_mode": "hadamard",
        "ngram": {"bits": 4, "group_size": 32},
        "qwen4_mtp_bits": 4, "qwen4_qsa_8bit": True,
    },
    QUALITY_RECIPE: {
        "body_bits": 8, "body_group_size": 64, "body_mode": "affine",
        "ngram": {"bits": 4, "group_size": 32},
        "qwen4_mtp_bits": 8, "qwen4_qsa_8bit": True,
    },
    QWEN4_BARE_SPEED_RECIPE: {
        "body_bits": 4, "body_group_size": 32, "body_mode": "hadamard",
        "ngram": {"bits": 4, "group_size": 32},
        "qwen4_mtp_bits": 4, "qwen4_mtp_group_size": 32, "qwen4_qsa_8bit": False,
        "bare_speed": True,
    },
    QWEN4_SPEED_RECIPE: {
        "body_bits": 4, "body_group_size": 32, "body_mode": "hadamard",
        "ngram": {"bits": 4, "group_size": 32},
        "qwen4_mtp_bits": 4, "qwen4_qsa_8bit": True,
    },
    QWEN4_SPEED_GDN16_RECIPE: {
        "body_bits": 4, "body_group_size": 32, "body_mode": "hadamard",
        "ngram": {"bits": 4, "group_size": 32},
        "qwen4_mtp_bits": 4, "qwen4_qsa_8bit": True,
        "module_overrides": [{"suffix": s, "quantize": False} for s in GDN_PROJ_SUFFIXES],
    },
    QWEN4_SPEED_GDN8_RECIPE: {
        "body_bits": 4, "body_group_size": 32, "body_mode": "hadamard",
        "ngram": {"bits": 4, "group_size": 32},
        "qwen4_mtp_bits": 4, "qwen4_qsa_8bit": True,
        "module_overrides": [{"suffix": s, "bits": 8, "group_size": 64} for s in GDN_PROJ_SUFFIXES],
    },
    QWEN4_QUALITY_RECIPE: {
        "body_bits": 8, "body_group_size": 64, "body_mode": "affine",
        "ngram": {"bits": 4, "group_size": 32},
        "qwen4_mtp_bits": 8, "qwen4_qsa_8bit": True,
    },
}


def named_recipe(name: str) -> dict[str, Any]:
    return {"name": name, **copy.deepcopy(NAMED_RECIPES[name])}

#: ``Model.quant_predicate`` ("Optimized Speed"), mirrored for the MTP head,
#: whose modules never pass through mlx-lm's quantize_model.
MTP_EIGHT_BIT_SUFFIXES = (
    "mlp.gate", "shared_expert_gate", "shared_expert.gate_proj",
    "shared_expert.up_proj", "shared_expert.down_proj", "indexer.index_qk_proj",
)
QSA_PROJ_SUFFIXES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
#: Model._HF_NORM_SHIFT_SUFFIXES minus the ones attach_mtp shifts itself.
MTP_NORM_SHIFT_SUFFIXES = (
    ".q_norm.weight", ".k_norm.weight", ".q_layernorm.weight", ".k_layernorm.weight",
    ".hc_norm.weight", ".norm_key.weight", ".norm_query.weight", ".norm_conv.weight",
)

Progress = Callable[[str, float, str, bool], None]


class Qwen4ForgeError(RuntimeError):
    pass


def _noop_progress(name: str, progress: float, label: str, finished: bool) -> None:
    del name, progress, label, finished


def _log(message: str) -> None:
    import sys

    print(f"[forge] {message}", file=sys.stderr, flush=True)


def _is_external_volume(source: Path | str) -> bool:
    """Return True when ``source`` resolves to an external macOS volume."""
    resolved = os.path.realpath(os.fspath(source))
    if not resolved.startswith("/Volumes/"):
        return False
    parts = Path(resolved).parts
    if len(parts) < 3:
        return False
    mount_root = Path(parts[0], parts[1], parts[2])
    try:
        root_devs = {os.stat("/").st_dev}
        if os.path.exists("/System/Volumes/Data"):
            root_devs.add(os.stat("/System/Volumes/Data").st_dev)
        target = resolved if os.path.exists(resolved) else str(mount_root)
        if os.path.exists(target):
            return os.stat(target).st_dev not in root_devs
    except OSError:
        pass
    return True


def _cpu_forge_body_reason(source: Path | str) -> str | None:
    """Return the reason to run body/MTP forge ops on CPU, or None for default device."""
    raw = str(os.environ.get("MTPLX_FORGE_CPU_BODY", "")).strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return f"MTPLX_FORGE_CPU_BODY={raw}"
    if raw in ("0", "false", "no", "off"):
        return None
    # M1 to M3 only: the GPU waits on the drive inside its command there, and
    # macOS ends a command that runs too long. Newer Macs keep the GPU.
    from mtplx.attention_split import _gpu_generation

    if 0 < _gpu_generation() <= 15 and _is_external_volume(source):
        resolved = os.path.realpath(os.fspath(source))
        return f"external volume source ({resolved})"
    return None


def _use_cpu_forge_body(source: Path | str) -> bool:
    """Return True when body/MTP conversion should run on ``mx.cpu``."""
    return _cpu_forge_body_reason(source) is not None


@contextlib.contextmanager
def _forge_device_guard(source: Path | str, *, stage: str = "body"):
    """Temporarily switch MLX to ``mx.cpu`` when external storage or env requests it.

    Restores the previous MLX default device unconditionally on exit.
    """
    reason = _cpu_forge_body_reason(source)
    if reason is None:
        yield False
        return
    import mlx.core as mx

    prev = mx.default_device()
    _log(f"{stage}: using CPU device ({reason}) to avoid Metal watchdog timeout")
    mx.set_default_device(mx.cpu)
    try:
        yield True
    finally:
        mx.set_default_device(prev)


def _cast_body_weights(
    weights: dict[str, Any],
    *,
    target_dtype: Any,
    cast_predicate: Callable[[str], bool],
) -> dict[str, Any]:
    """Cast floating body weights to ``target_dtype``, leaving no BF16 on FP16 builds.

    ``Model.cast_predicate`` returns ``False`` for ``linear_attn.A_log`` so F32
    decay logs stay F32 during BF16 conversion. On FP16 builds, a source
    checkpoint whose ``A_log`` is stored as BF16 still casts to float16 so zero
    BF16 tensors remain (matching ``forge_fp16`` and the GDN kernel contract).
    """
    import mlx.core as mx

    out: dict[str, Any] = {}
    for key, value in weights.items():
        if not mx.issubdtype(value.dtype, mx.floating):
            out[key] = value
        elif cast_predicate(key):
            out[key] = value.astype(target_dtype)
        elif target_dtype == mx.float16 and value.dtype == mx.bfloat16:
            out[key] = value.astype(target_dtype)
        else:
            out[key] = value
    return out


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        return json.loads(handle.read(size)), 8 + size


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _text_config(config: dict[str, Any]) -> dict[str, Any]:
    text = config.get("text_config")
    return text if isinstance(text, dict) else config


def is_qwen4_exp_source(config: dict[str, Any]) -> bool:
    """A hyper-connection trunk, by what its config contains (not by its name)."""
    from mtplx.backends import signature

    return signature.is_qwen4(config)


def resolve_body_dtype(recipe: dict[str, Any]) -> str:
    """Resolve ``recipe['body_dtype']`` (auto/bf16/fp16) using Forge's host rule."""
    from mtplx.commands.forge import _body_dtype

    return _body_dtype(recipe)


def resolve_body_mode(
    recipe: dict[str, Any],
    *,
    body_bits: int | None = None,
    body_group: int | None = None,
) -> str:
    """Resolve ``body_mode`` for a ``qwen4_exp`` recipe (``'hadamard'`` or ``'affine'``).

    Defaults to ``'hadamard'`` (native Metal ``lut4_lm`` + ``H32_in``) for 4-bit
    builds with group size 32 or 64, and ``'affine'`` for 8-bit builds.
    """
    from mtplx.commands.forge_hadamard import LUT4_SUPPORTED_GROUPS

    bits = int(4 if recipe.get("body_bits") is None else recipe.get("body_bits")) if body_bits is None else int(body_bits)
    group = (
        int(recipe.get("body_group_size") or (32 if bits < 8 else 64))
        if body_group is None
        else int(body_group)
    )
    raw = str(recipe.get("body_mode") or "").strip().lower()
    if raw in ("", "auto"):
        return "hadamard" if (bits == 4 and group in LUT4_SUPPORTED_GROUPS) else "affine"
    if raw == "hadamard":
        if bits != 4:
            raise Qwen4ForgeError(
                f"qwen4_exp Hadamard rotation (lut4_lm) supports 4-bit only, got {bits}-bit; "
                "use body_mode 'affine' for non-4-bit builds"
            )
        if group not in LUT4_SUPPORTED_GROUPS:
            raise Qwen4ForgeError(
                f"qwen4_exp Hadamard rotation (lut4_lm) supports group_size 32 or 64 only, got {group}"
            )
        return "hadamard"
    if raw == "affine":
        return "affine"
    raise Qwen4ForgeError(
        f"qwen4_exp lane supports body_mode 'hadamard' or 'affine' only, got {raw!r}"
    )


# --------------------------------------------------------------------------- recipe
def recipe_params(recipe: dict[str, Any]) -> dict[str, int]:
    """Resolved widths for the three quantized payloads of a Flash-Next pack."""
    body_bits = int(4 if recipe.get("body_bits") is None else recipe.get("body_bits"))
    body_group = int(recipe.get("body_group_size") or (32 if body_bits < 8 else 64))
    if body_bits <= 0:
        raise Qwen4ForgeError("qwen4_exp lane requires body_bits > 0 (a bf16 trunk does not fit any Mac)")
    resolve_body_mode(recipe, body_bits=body_bits, body_group=body_group)
    ngram = recipe.get("ngram") if isinstance(recipe.get("ngram"), dict) else {}
    ngram_bits = int(NGRAM_PRODUCTION_LAYOUT[0] if ngram.get("bits") is None else ngram.get("bits"))
    ngram_group = int(ngram.get("group_size") or NGRAM_PRODUCTION_LAYOUT[1])
    if recipe.get("name") in QUALITY_RECIPES:
        # The published Quality pack must run the fixed-M4 verify lane, which
        # serves the 4-bit/g32 table only. Refuse here, before any byte of the
        # 360 GB source is read. A custom recipe may still choose another
        # table layout; it is warned below that the lane will decline it.
        if (ngram_bits, ngram_group) != NGRAM_PRODUCTION_LAYOUT:
            raise Qwen4ForgeError(
                "The Quality pack requires a 4-bit/g32 n-gram table: the fixed-M4 verifier "
                f"cannot serve {ngram_bits}-bit/g{ngram_group}. Build refused before conversion."
            )
        expected = NAMED_RECIPES[recipe["name"]]
        if any(recipe.get(k) != v for k, v in expected.items()) or recipe.get("module_overrides"):
            raise Qwen4ForgeError("The named Quality recipe cannot be overridden; use its Q8/g64 contract")
        if resolve_body_dtype(recipe) != "bf16":
            raise Qwen4ForgeError("The named Quality recipe requires BF16 structural tensors")
    mtp_bits = recipe.get("qwen4_mtp_bits")
    mtp_bits = body_bits if mtp_bits is None else int(mtp_bits)
    return {
        "body_bits": body_bits, "body_group": body_group,
        "ngram_bits": ngram_bits, "ngram_group": ngram_group,
        # The head follows the trunk's group unless pinned (Bare Speed's head
        # keeps group-32 experts beside a group-64 trunk).
        "mtp_bits": mtp_bits, "mtp_group": int(recipe.get("qwen4_mtp_group_size") or body_group),
    }


# --------------------------------------------------------------------------- n-gram sidecar
def ngram_sidecar_layout(
    rows: int,
    dim: int,
    *,
    bits: int,
    group: int,
    float_dtype: str = "BF16",
) -> dict[str, Any]:
    """Safetensors header for the streamed table (pure arithmetic; unit-tested)."""
    if float_dtype not in ("BF16", "F16"):
        raise Qwen4ForgeError(f"unsupported n-gram float_dtype: {float_dtype!r}")
    if bits == 0:
        tensors = {"ngram.weight": (float_dtype, [rows, dim], 2)}
    else:
        if dim % group:
            raise Qwen4ForgeError(f"n-gram dim {dim} is not divisible by group {group}")
        if (dim * bits) % 32:
            raise Qwen4ForgeError(f"n-gram dim {dim} x {bits} bits does not pack into uint32 rows")
        tensors = {
            "ngram.weight": ("U32", [rows, dim * bits // 32], 4),
            "ngram.scales": (float_dtype, [rows, dim // group], 2),
            "ngram.biases": (float_dtype, [rows, dim // group], 2),
        }
    header: dict[str, Any] = {"__metadata__": {
        "ngram_bits": str(bits), "ngram_group_size": str(group), "rows": str(rows), "dim": str(dim),
    }}
    offset = 0
    for name, (dtype, shape, itemsize) in tensors.items():
        nbytes = shape[0] * shape[1] * itemsize
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    return header


def ngram_layer(config: dict[str, Any]) -> int | None:
    """The zero-based layer whose n-gram table becomes the sidecar, or None
    for a trunk without n-gram rows.  The sidecar holds one table."""
    from mtplx.backends.geometry import Geometry

    ngram = Geometry.from_config(config).ngram
    if ngram is None:
        return None
    if len(ngram.layers) != 1:
        raise Qwen4ForgeError(
            f"n-gram rows at layers {list(ngram.layers)}: the sidecar and the runtime's gather hold one table"
        )
    return ngram.layers[0]


def _source_weight_map(source: Path) -> dict[str, str]:
    index_path = source / "model.safetensors.index.json"
    if index_path.is_file():
        return _load_json(index_path)["weight_map"]
    single = source / "model.safetensors"
    if single.is_file():
        header, _ = read_safetensors_header(single)
        return {k: "model.safetensors" for k in header if k != "__metadata__"}
    raise Qwen4ForgeError(f"no model.safetensors.index.json or model.safetensors in {source}")


def ngram_shards(source: Path, config: dict[str, Any]) -> list[tuple[str, Path]]:
    layer = ngram_layer(config)
    if layer is None:
        return []
    weight_map = _source_weight_map(source)
    for template in NGRAM_KEY_TEMPLATES:
        shards: list[tuple[str, Path]] = []
        index = 0
        while (key := template.format(layer=layer, index=index)) in weight_map:
            shards.append((key, source / weight_map[key]))
            index += 1
        if shards:
            return shards
    for combined in NGRAM_COMBINED_KEYS:
        key = combined.format(layer=layer)
        if key in weight_map:
            return [(key, source / weight_map[key])]
    return []


def write_ngram_sidecar(
    source: Path,
    destination: Path,
    *,
    bits: int,
    group: int,
    progress: Progress = _noop_progress,
    target_dtype: str = "bf16",
) -> dict[str, Any]:
    import mlx.core as mx
    import numpy as np

    is_fp16 = str(target_dtype or "bf16").strip().lower() in ("fp16", "float16", "f16")
    float_header_dtype = "F16" if is_fp16 else "BF16"
    mx_float = mx.float16 if is_fp16 else mx.bfloat16

    config = _load_json(source / "config.json")
    shards = ngram_shards(source, config)
    if not shards:
        raise Qwen4ForgeError("source carries no n-gram embedding shards")
    rows_per: list[int] = []
    dim = 0
    for key, path in shards:
        header, _ = read_safetensors_header(path)
        if header[key]["dtype"] != "BF16" or len(header[key]["shape"]) != 2:
            raise Qwen4ForgeError(f"n-gram source must be a BF16 matrix: {key}")
        if dim and dim != int(header[key]["shape"][1]):
            raise Qwen4ForgeError(f"n-gram source shard widths disagree: {key}")
        rows_per.append(int(header[key]["shape"][0]))
        dim = int(header[key]["shape"][1])
    rows = sum(rows_per)
    if (bits, group) != NGRAM_PRODUCTION_LAYOUT:
        _log(
            f"n-gram sidecar {bits}-bit/g{group} is outside the production layout "
            f"{NGRAM_PRODUCTION_LAYOUT}; the fixed-M4 verify lane will refuse it"
        )
    header = ngram_sidecar_layout(rows, dim, bits=bits, group=group, float_dtype=float_header_dtype)
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((8 - len(encoded) % 8) % 8)
    data_start = 8 + len(encoded)
    total = data_start + max(info["data_offsets"][1] for k, info in header.items() if k != "__metadata__")
    out = destination / NGRAM_FILE
    partial = out.with_suffix(".partial")
    destination.mkdir(parents=True, exist_ok=True)
    _log(f"n-gram table: {len(shards)} shards, {rows} rows x {dim} -> {bits}-bit/g{group} ({float_header_dtype}), {total / 2**30:.1f} GiB")
    with partial.open("wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        handle.truncate(total)
    maps = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        np_dtype = np.uint32 if info["dtype"] == "U32" else np.uint16
        maps[name] = np.memmap(partial, mode="r+", dtype=np_dtype,
                               offset=data_start + info["data_offsets"][0], shape=tuple(info["shape"]))
    row = 0
    started = time.monotonic()
    try:
        for n, ((key, path), count) in enumerate(zip(shards, rows_per)):
            # Read the shard into RAM first. mx.load hands back a file-backed
            # (mmap) array, so the quantize kernel would page the shard in from
            # the source disk *inside* its command buffer; a cold or throttled
            # external SSD then trips the Metal GPU watchdog (seen at shard 27/128
            # on a Thunderbolt NVMe after the page cache was churned).
            header, data_start = read_safetensors_header(path)
            info = header[key]
            raw = np.fromfile(
                path, dtype=np.uint16, count=count * dim,
                offset=data_start + int(info["data_offsets"][0]),
            ).reshape(count, dim)
            table = mx.array(raw).view(mx.bfloat16)
            if bits == 0:
                maps["ngram.weight"][row:row + count] = np.asarray(table.astype(mx_float).view(mx.uint16))
            else:
                q, s, b = mx.quantize(table, group_size=group, bits=bits)
                s_out = s.astype(mx_float)
                b_out = b.astype(mx_float)
                mx.eval(q, s_out, b_out)
                maps["ngram.weight"][row:row + count] = np.asarray(q)
                maps["ngram.scales"][row:row + count] = np.asarray(s_out.view(mx.uint16))
                maps["ngram.biases"][row:row + count] = np.asarray(b_out.view(mx.uint16))
                del q, s, b, s_out, b_out
            del table
            mx.clear_cache()
            # Flush dirty mmap pages per shard so APFS commits real extents
            # incrementally (avoiding multi-GB dirty page buildup and stale 4 KB
            # allocated-size reads if the user cancels mid-conversion).
            for m in maps.values():
                m.flush()
            row += count
            progress("convert", 0.30 * (n + 1) / len(shards), "ngram_sidecar", False)
    finally:
        for m in maps.values():
            m.flush()
        del maps
    os.replace(partial, out)
    _log(f"n-gram table written in {time.monotonic() - started:.0f}s")
    return {"rows": rows, "dim": dim, "bits": bits, "group_size": group, "bytes": total, "float_dtype": float_header_dtype}


# --------------------------------------------------------------------------- body
def body_rule(model: Any, recipe: dict[str, Any]) -> Callable[[str, Any], Any]:
    """``(path, module) -> False | True | {bits, group_size, mode}`` for the
    trunk: the recipe's ``module_overrides`` first, then either the lean Bare
    Speed predicate (when ``recipe["bare_speed"]`` is set) or the model's own
    convert-time rule (Optimized Speed's); True is the recipe's base."""
    model_predicate = getattr(model, "quant_predicate", None)
    bare_speed = bool(recipe.get("bare_speed", False))
    overrides = None
    if recipe.get("module_overrides"):
        from mtplx.commands.forge_mixed_convert import build_predicate

        # Dense overrides stay affine (Hadamard lut4_lm applies to routed switch_mlp).
        overrides = build_predicate({**recipe, "body_mode": "affine"})

    def predicate(path: str, module: Any):
        if not hasattr(module, "to_quantized"):
            return False
        if overrides is not None:
            decision = overrides(path, module)
            if decision is not True:
                return decision
        if bare_speed:
            if any(path.endswith(s) or s in path for s in BARE_SPEED_KEEP_BF16_SUFFIXES):
                return False
            if any(path.endswith(s) for s in BARE_SPEED_EIGHT_BIT_SUFFIXES):
                return {"bits": 8, "group_size": 64}
            return True
        return model_predicate(path, module) if model_predicate is not None else True

    return predicate


def _patch_config_fp16(config: dict[str, Any]) -> None:
    """Update bfloat16 float-type declarations in ``config`` to float16."""
    for section in (
        config,
        config.get("text_config"),
        config.get("vision_config"),
        config.get("mtp_config"),
    ):
        if not isinstance(section, dict):
            continue
        for key in ("torch_dtype", "dtype"):
            if str(section.get(key, "")) == "bfloat16":
                section[key] = "float16"


def _collect_lut4_targets(
    model: Any,
    rule: Callable[[str, Any], Any],
    *,
    body_bits: int,
    body_group: int,
) -> dict[str, tuple[int, str, int]]:
    """Return ``{module_path: (layer_idx, proj_name, group_size)}`` for routed experts."""
    import re

    from mtplx.commands.forge_hadamard import HADAMARD_BLOCK_SIZE, LUT4_SUPPORTED_GROUPS

    pat = re.compile(r"^.*\.layers\.(\d+)\.mlp\.switch_mlp\.(gate_proj|up_proj|down_proj)$")
    targets: dict[str, tuple[int, str, int]] = {}
    per_layer_gu: dict[int, set[str]] = {}
    for path, module in model.named_modules():
        match = pat.match(path)
        if match is None:
            continue
        weight = getattr(module, "weight", None)
        if weight is None or getattr(weight, "ndim", 0) != 3:
            continue
        decision = rule(path, module)
        if decision is False:
            continue
        if decision is True:
            bits, gs, mode = body_bits, body_group, "hadamard"
        elif isinstance(decision, dict):
            bits = int(decision.get("bits", body_bits))
            gs = int(decision.get("group_size", body_group))
            mode = str(decision.get("mode") or "affine").strip().lower()
            if bits != 4 or mode not in ("hadamard", "lut4_lm"):
                continue
        else:
            continue
        if bits != 4 or gs not in LUT4_SUPPORTED_GROUPS:
            raise Qwen4ForgeError(
                f"{path}: lut4_lm requires 4-bit and group_size in {LUT4_SUPPORTED_GROUPS}, got {bits}b/g{gs}"
            )
        in_d = int(weight.shape[-1])
        if in_d % HADAMARD_BLOCK_SIZE != 0 or in_d % gs != 0:
            raise Qwen4ForgeError(
                f"{path}: input dim {in_d} must be divisible by {HADAMARD_BLOCK_SIZE} and group_size={gs}"
            )
        layer_idx, proj_name = int(match.group(1)), match.group(2)
        targets[path] = (layer_idx, proj_name, gs)
        if proj_name in ("gate_proj", "up_proj"):
            per_layer_gu.setdefault(layer_idx, set()).add(proj_name)
    for layer_idx, projs in sorted(per_layer_gu.items()):
        if projs != {"gate_proj", "up_proj"}:
            raise Qwen4ForgeError(
                f"layer {layer_idx}: switch_mlp gate_proj and up_proj must both use lut4_lm or both use affine"
            )
    return targets


def _apply_lut4_routed_experts(
    model: Any,
    config: dict[str, Any],
    targets: dict[str, tuple[int, str, int]],
) -> int:
    """Quantize selected ``switch_mlp`` projections in place to Seam 4B ``Lut4SwitchLinear``."""
    import mlx.core as mx

    from mtplx.commands.forge_hadamard import (
        hadamard_quantize_lut4_lm,
        lut4_hadamard_config,
        lut4_module_config_entry,
        make_lut4_signs,
    )
    from mtplx.models.qwen4_exp import Lut4SwitchLinear

    if not targets:
        return 0
    quant_cfg = config.setdefault("quantization", {})
    by_layer: dict[int, list[tuple[str, str, int]]] = {}
    for path, (layer_idx, proj_name, gs) in targets.items():
        by_layer.setdefault(layer_idx, []).append((path, proj_name, gs))

    installed = 0
    for layer_idx in sorted(by_layer):
        sw = model.layers[layer_idx].mlp.switch_mlp
        shared_gu_signs = None
        entries = sorted(
            by_layer[layer_idx],
            key=lambda item: ("gate_proj", "up_proj", "down_proj").index(item[1]),
        )
        for path, proj_name, gs in entries:
            mod = getattr(sw, proj_name)
            w = mod.weight
            n_exp, out_d, in_d = (int(d) for d in w.shape)
            if proj_name in ("gate_proj", "up_proj"):
                if shared_gu_signs is None:
                    shared_gu_signs = make_lut4_signs(
                        in_d, seed=f"layer{layer_idx}.mlp.switch_mlp.gate_up"
                    )
                signs = shared_gu_signs
            else:
                signs = make_lut4_signs(
                    in_d, seed=f"layer{layer_idx}.mlp.switch_mlp.down_proj"
                )
            encoded = hadamard_quantize_lut4_lm(
                w,
                group_size=gs,
                signs=signs,
                scale_dtype=mx.float16,
                expert_chunk=32,
            )
            setattr(
                sw,
                proj_name,
                Lut4SwitchLinear(
                    in_d,
                    out_d,
                    n_exp,
                    group_size=gs,
                    scale_dtype=mx.float16,
                    hadamard_block=32,
                    sign_mode="pre",
                    lut4_weight=encoded["lut4_weight"],
                    scales=encoded["scales"],
                    hadamard_in_signs=encoded["hadamard_in_signs"],
                ),
            )
            quant_cfg[path] = lut4_module_config_entry(gs, scale_dtype="float16")
            installed += 1
            del mod, w, encoded
            mx.clear_cache()

    config["quantization_config"] = quant_cfg
    config["hadamard"] = lut4_hadamard_config(scale_dtype="float16")
    return installed


def convert_body(
    source: Path,
    destination: Path,
    *,
    recipe: dict[str, Any],
    body_bits: int,
    body_group: int,
    body_mode: str | None = None,
    shard_bytes: int = 4 * 2**30,
    progress: Progress = _noop_progress,
    target_dtype: str | None = None,
) -> dict[str, Any]:
    """Construct the MTPLX backend, sanitize, quantize, and stream shards out."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_map, tree_map_with_path
    from mlx_lm.utils import quantize_model

    from mtplx.models.qwen4_exp import Model, ModelArgs

    resolved_dtype = (
        str(target_dtype).strip().lower()
        if target_dtype is not None
        else resolve_body_dtype(recipe)
    )
    resolved_mode = (
        resolve_body_mode({**recipe, "body_mode": body_mode}, body_bits=body_bits, body_group=body_group)
        if body_mode is not None
        else resolve_body_mode(recipe, body_bits=body_bits, body_group=body_group)
    )
    is_fp16 = resolved_dtype in ("fp16", "float16", "f16")

    config = _load_json(source / "config.json")
    if ngram_layer(config) is not None:
        config.setdefault("text_config", {})["ngram_sidecar"] = True
    config.pop("model_file", None)
    with _forge_device_guard(source, stage="body"):
        model = Model(ModelArgs.from_dict(config))

        weight_map = _source_weight_map(source)
        weights: dict[str, Any] = {}
        for filename in sorted(set(weight_map.values())):
            # Exclude sidecars before sanitize: concatenating the 41B-51B BF16
            # table even lazily is unnecessary and retains the source graph.
            weights.update({k: v for k, v in mx.load(str(source / filename)).items()
                            if ".ngram_embedding.shard_" not in k
                            and not k.endswith(".ngram_embedding.weight")
                            and not k.startswith(("mtp.", "model.visual.", "vision_tower."))})
        weights = model.sanitize(weights)
        if is_fp16:
            dtype_name = "float16"
        else:
            dtype_name = config.get("torch_dtype") or _text_config(config).get("dtype")
        if dtype_name in ("float16", "bfloat16", "float32"):
            dtype = getattr(mx, dtype_name)
            cast_ok = getattr(model, "cast_predicate", lambda _: True)
            weights = _cast_body_weights(
                weights, target_dtype=dtype, cast_predicate=cast_ok
            )
        model.load_weights(list(weights.items()), strict=True)
        del weights

        progress("convert", 0.35, "quantize_body", False)
        rule = body_rule(model, recipe)
        lut4_modules = 0
        if resolved_mode == "hadamard":
            lut4_targets = _collect_lut4_targets(
                model, rule, body_bits=body_bits, body_group=body_group
            )
            model, config = quantize_model(
                model,
                config,
                body_group,
                body_bits,
                mode="affine",
                quant_predicate=lambda path, mod: False if path in lut4_targets else rule(path, mod),
            )
            lut4_modules = _apply_lut4_routed_experts(model, config, lut4_targets)
            if lut4_modules:
                _log(
                    f"body routed experts quantized with Hadamard lut4_lm H32_in "
                    f"({lut4_modules} projections, 4b/g{body_group})"
                )
            else:
                _log("no routed switch_mlp experts in this trunk; dense projections kept affine")
        else:
            model, config = quantize_model(
                model, config, body_group, body_bits, mode="affine", quant_predicate=rule
            )
        if is_fp16:
            _patch_config_fp16(config)
        params = tree_flatten(model.parameters())
        model.update(tree_map(lambda _: mx.array([]), model.parameters()))
        del model
        total_parameters = sum(int(v.size) for _, v in params)

        shards: list[dict[str, Any]] = []
        current: dict[str, Any] = {}
        current_bytes = 0
        for key, value in params:
            if current and current_bytes + value.nbytes > shard_bytes:
                shards.append(current)
                current, current_bytes = {}, 0
            current[key] = value
            current_bytes += value.nbytes
        if current:
            shards.append(current)
        del params

        destination.mkdir(parents=True, exist_ok=True)
        count = len(shards)
        weight_index: dict[str, str] = {}
        total_size = 0
        started = time.monotonic()
        for i in range(count):
            shard = shards[i]
            shards[i] = None
            for value in shard.values():
                mx.eval(value)  # one tensor per command buffer: bounded memory, no watchdog
            name = f"model-{i + 1:05d}-of-{count:05d}.safetensors" if count > 1 else "model.safetensors"
            mx.save_safetensors(str(destination / name), shard, metadata={"format": "mlx"})
            total_size += sum(int(v.nbytes) for v in shard.values())
            for key in shard:
                weight_index[key] = name
            del shard
            mx.clear_cache()
            progress("convert", 0.35 + 0.60 * (i + 1) / count, "to_mlx", False)
            _log(f"body shard {i + 1}/{count} ({total_size / 2**30:.1f} GiB, {time.monotonic() - started:.0f}s)")
    index = {
        "metadata": {"total_size": total_size, "total_parameters": total_parameters},
        "weight_map": {k: weight_index[k] for k in sorted(weight_index)},
    }
    (destination / "model.safetensors.index.json").write_text(json.dumps(index, indent=4), encoding="utf-8")
    config = dict(sorted(config.items()))
    (destination / "config.json").write_text(json.dumps(config, indent=4), encoding="utf-8")
    for item in source.iterdir():
        if item.name.startswith(".") or item.name.startswith("model") or item.name in {
            "config.json", "mtplx_runtime.json", "streaming_audit.json", "size-checksums.json",
        }:
            continue
        if item.suffix in {".json", ".jinja", ".txt", ".md"} and item.is_file():
            shutil.copy2(item, destination / item.name)
        elif item.is_dir() and item.name in TOKENIZER_ASSET_SUBDIRS:
            shutil.copytree(item, destination / item.name, dirs_exist_ok=True)
    return {
        "shards": count,
        "bytes": total_size,
        "parameters": total_parameters,
        "body_mode": resolved_mode,
        "lut4_modules": lut4_modules,
    }


# --------------------------------------------------------------------------- MTP sidecar
#: A dense head's MLP: the same role as the routed experts, so the same bits.
MTP_DENSE_MLP_SUFFIXES = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def head_overrides(recipe: dict[str, Any]) -> tuple[tuple[str, tuple[int, int] | None], ...]:
    """The recipe's ``module_overrides`` that reach the draft head, as
    ``(suffix, (bits, group) or None for bf16)``.  An override that names
    trunk layers is the trunk's alone; the head mirrors every other one, so a
    recipe that packs a module differently packs it so in both places."""
    out = []
    for entry in recipe.get("module_overrides") or []:
        if not isinstance(entry, dict) or entry.get("layers") is not None:
            continue
        packed = None if entry.get("quantize") is False else (int(entry.get("bits") or 8), int(entry.get("group_size") or 64))
        out.append((str(entry.get("suffix") or ""), packed))
    return tuple(out)


def mtp_module_rule(
    name: str,
    *,
    mtp_bits: int,
    mtp_group: int,
    qsa_8bit: bool = False,
    overrides: tuple[tuple[str, tuple[int, int] | None], ...] = (),
):
    """``(bits, group)`` for a stripped (``mtp.``-less) weight key, or None for bf16."""
    for suffix, packed in overrides:
        if suffix and name.endswith(suffix + ".weight"):
            return packed
    if "switch_mlp." in name or any(name.endswith(s + ".weight") for s in MTP_DENSE_MLP_SUFFIXES):
        return (mtp_bits, mtp_group) if mtp_bits else None
    if any(name.endswith(s + ".weight") for s in MTP_EIGHT_BIT_SUFFIXES):
        return (8, 64)
    if any(name.endswith(s + ".weight") for s in QSA_PROJ_SUFFIXES):
        if qsa_8bit:
            return (8, 64)
        return (mtp_bits, mtp_group) if mtp_bits else None
    return None


def mtp_layout_keys(raw_keys: list[str]) -> list[str]:
    """Output key set for a raw HF ``mtp.`` key list (pure; unit-tested)."""
    out: list[str] = []
    for key in raw_keys:
        stripped = key[len("mtp."):] if key.startswith("mtp.") else key
        if stripped.endswith(".mlp.experts.gate_up_proj"):
            prefix = stripped.rsplit(".mlp.experts.", 1)[0]
            out += [f"{prefix}.mlp.switch_mlp.gate_proj.weight", f"{prefix}.mlp.switch_mlp.up_proj.weight"]
        elif stripped.endswith(".mlp.experts.down_proj"):
            prefix = stripped.rsplit(".mlp.experts.", 1)[0]
            out.append(f"{prefix}.mlp.switch_mlp.down_proj.weight")
        else:
            out.append(stripped)
    return out


def write_mtp_sidecar(
    source: Path,
    destination: Path,
    *,
    mtp_bits: int,
    mtp_group: int,
    qsa_8bit: bool = False,
    overrides: tuple[tuple[str, tuple[int, int] | None], ...] = (),
    target_dtype: str = "bf16",
) -> dict[str, Any]:
    import mlx.core as mx

    from mtplx.expert_layout import split_fused_experts

    is_fp16 = str(target_dtype or "bf16").strip().lower() in ("fp16", "float16", "f16")
    mx_float = mx.float16 if is_fp16 else mx.bfloat16
    float_label = "fp16" if is_fp16 else "bf16"

    config = _load_json(source / "config.json")
    hidden = int(_text_config(config)["hidden_size"])
    weight_map = _source_weight_map(source)
    by_file: dict[str, list[str]] = {}
    for key, filename in weight_map.items():
        if key.startswith("mtp."):
            by_file.setdefault(filename, []).append(key)
    if not by_file:
        return {"written": False}
    with _forge_device_guard(source, stage="mtp"):
        raw: dict[str, Any] = {}
        for filename, keys in by_file.items():
            loaded = mx.load(str(source / filename))
            for key in keys:
                raw[key[len("mtp."):]] = loaded[key]
        tensors: dict[str, Any] = {}
        for key, value in split_fused_experts(raw, hidden_size=hidden).items():
            if value.ndim == 1 and any(key.endswith(s) for s in MTP_NORM_SHIFT_SUFFIXES):
                value = (value.astype(mx.float32) + 1.0).astype(value.dtype)
            tensors[key] = value
        packed: dict[str, Any] = {}
        modules: dict[str, str] = {}
        for key, value in tensors.items():
            rule = mtp_module_rule(key, mtp_bits=mtp_bits, mtp_group=mtp_group, qsa_8bit=qsa_8bit, overrides=overrides)
            if rule is None or value.ndim < 2:
                if is_fp16:
                    packed["mtp." + key] = value.astype(mx_float) if value.dtype in (mx.bfloat16, mx.float32) else value
                else:
                    packed["mtp." + key] = value.astype(mx.bfloat16) if value.dtype == mx.float32 else value
                modules[key] = float_label
                continue
            bits, group = rule
            q, s, b = mx.quantize(value.astype(mx_float), group_size=group, bits=bits)
            base = "mtp." + key[: -len(".weight")]
            packed[f"{base}.weight"], packed[f"{base}.scales"], packed[f"{base}.biases"] = q, s, b
            modules[key] = f"{bits}b/g{group}"
        mx.eval(list(packed.values()))
        destination.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(destination / MTP_FILE), packed, metadata={"format": "mlx"})
    size = (destination / MTP_FILE).stat().st_size
    _log(f"MTP sidecar written ({size / 2**30:.2f} GiB, {len(packed)} tensors, {float_label})")
    return {"written": True, "bytes": size, "modules": modules, "dtype": float_label}


def _clone_ngram_sidecar(
    existing: Path,
    destination: Path,
    *,
    bits: int,
    group: int,
    target_dtype: str = "bf16",
) -> dict[str, Any]:
    """APFS copy-on-write clone of an already-quantized n-gram sidecar."""
    import subprocess

    header, _ = read_safetensors_header(existing)
    meta = header.get("__metadata__") or {}
    if int(meta.get("ngram_bits", -1)) != bits or int(meta.get("ngram_group_size", -1)) != group:
        raise Qwen4ForgeError(
            f"reuse_ngram_path layout mismatch: got {meta.get('ngram_bits')}b/g{meta.get('ngram_group_size')}, "
            f"expected {bits}b/g{group}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    out = destination / NGRAM_FILE
    if out.exists():
        out.unlink()
    is_fp16 = str(target_dtype or "bf16").strip().lower() in ("fp16", "float16", "f16")
    has_bf16 = any(
        k != "__metadata__" and isinstance(v, dict) and v.get("dtype") == "BF16"
        for k, v in header.items()
    )
    if is_fp16 and has_bf16:
        from mtplx.commands.forge_fp16 import convert_file

        partial = out.with_suffix(".fp16-partial")
        if partial.exists():
            partial.unlink()
        try:
            convert_file(existing, partial)
            os.replace(partial, out)
        except BaseException:
            if partial.exists():
                partial.unlink()
            raise
        size = out.stat().st_size
        _log(f"n-gram table cloned and cast to F16 from {existing} ({size / 2**30:.1f} GiB)")
        return {
            "rows": int(meta.get("rows", 0)),
            "dim": int(meta.get("dim", 0)),
            "bits": bits,
            "group_size": group,
            "bytes": size,
            "cloned_from": str(existing),
            "float_dtype": "F16",
        }
    cp = subprocess.run(["cp", "-c", str(existing), str(out)], capture_output=True, text=True)
    if cp.returncode != 0:
        shutil.copy2(existing, out)
    size = out.stat().st_size
    _log(f"n-gram table cloned from {existing} ({size / 2**30:.1f} GiB, CoW={'yes' if cp.returncode == 0 else 'copy'})")
    return {
        "rows": int(meta.get("rows", 0)),
        "dim": int(meta.get("dim", 0)),
        "bits": bits,
        "group_size": group,
        "bytes": size,
        "cloned_from": str(existing),
    }


# --------------------------------------------------------------------------- lane
def run_lane(
    source: Path,
    destination: Path,
    *,
    recipe: dict[str, Any],
    progress: Progress = _noop_progress,
    reuse_ngram_path: Path | None = None,
) -> dict[str, Any]:
    """Body + n-gram sidecar + MTP sidecar. Vision, validation, verify and
    stamping are the caller's ordinary steps."""
    params = recipe_params(recipe)
    if params["body_bits"] not in (4, 8):
        _log(
            f"WARNING: a {params['body_bits']}-bit body drafts slowly. The compiled "
            "verifier is proven on 4-bit and 8-bit weights only, so this pack will "
            "check its drafts with the slower eager one."
        )
    resolved_dtype = resolve_body_dtype(recipe)
    resolved_mode = resolve_body_mode(
        recipe, body_bits=params["body_bits"], body_group=params["body_group"]
    )
    if recipe.get("name") in QUALITY_RECIPES:
        from mtplx.commands.forge_qwen4_audit import validate_bf16_source

        validate_bf16_source(source)
    qsa_8bit = bool(recipe.get("qwen4_qsa_8bit", False))
    report: dict[str, Any] = {
        "recipe": params,
        "body_mode": resolved_mode,
        "body_dtype": resolved_dtype,
    }
    has_ngram = ngram_layer(_load_json(source / "config.json")) is not None
    if has_ngram:
        progress("convert", 0.0, "ngram_sidecar", False)
        reuse = reuse_ngram_path or (Path(recipe["reuse_ngram_path"]) if recipe.get("reuse_ngram_path") else None)
        if reuse is not None and reuse.is_file():
            report["ngram"] = _clone_ngram_sidecar(
                reuse,
                destination,
                bits=params["ngram_bits"],
                group=params["ngram_group"],
                target_dtype=resolved_dtype,
            )
            progress("convert", 0.30, "ngram_sidecar", False)
        else:
            report["ngram"] = write_ngram_sidecar(
                source,
                destination,
                bits=params["ngram_bits"],
                group=params["ngram_group"],
                progress=progress,
                target_dtype=resolved_dtype,
            )
    else:
        _log("no n-gram rows in this trunk: no table sidecar is written")
        report["ngram"] = None
    body_recipe = dict(recipe)
    if qsa_8bit:
        body_recipe.setdefault("module_overrides", [])
        body_recipe["module_overrides"] = [
            *[o for o in body_recipe["module_overrides"] if isinstance(o, dict)],
            *[{"suffix": s, "bits": 8, "group_size": 64} for s in QSA_PROJ_SUFFIXES],
        ]
    report["body"] = convert_body(
        source,
        destination,
        recipe=body_recipe,
        body_bits=params["body_bits"],
        body_group=params["body_group"],
        body_mode=resolved_mode,
        progress=progress,
        target_dtype=resolved_dtype,
    )
    progress("convert", 0.97, "extract_mtp", False)
    report["mtp"] = write_mtp_sidecar(
        source,
        destination,
        mtp_bits=params["mtp_bits"],
        mtp_group=params["mtp_group"],
        qsa_8bit=qsa_8bit,
        overrides=head_overrides(recipe),
        target_dtype=resolved_dtype,
    )
    config_path = destination / "config.json"
    config = _load_json(config_path)
    if resolved_dtype == "fp16":
        _patch_config_fp16(config)
    extra = config.get("mlx_lm_extra_tensors") if isinstance(config.get("mlx_lm_extra_tensors"), dict) else {}
    if has_ngram:
        config.setdefault("text_config", {})["ngram_sidecar"] = True
        extra["ngram_file"] = NGRAM_FILE
    if report["mtp"].get("written"):
        extra["mtp_file"] = MTP_FILE
    config["mlx_lm_extra_tensors"] = extra
    routed_mode = (
        "lut4_lm"
        if resolved_mode == "hadamard" and int(report["body"].get("lut4_modules") or 0) > 0
        else "affine"
    )
    config["mtplx_recipe"] = {
        "name": recipe.get("name"),
        "body_dtype": resolved_dtype,
        "body_mode": resolved_mode,
        "routed_mode": routed_mode,
        "base": {
            "bits": params["body_bits"],
            "group_size": params["body_group"],
            "mode": resolved_mode,
        },
        "ngram": {"bits": params["ngram_bits"], "group_size": params["ngram_group"]} if has_ngram else None,
        "mtp": {"bits": params["mtp_bits"], "group_size": params["mtp_group"]},
        "qsa_8bit": qsa_8bit,
        "lane": "qwen4_exp",
    }
    config_path.write_text(json.dumps(dict(sorted(config.items())), indent=4), encoding="utf-8")
    progress("convert", 1.0, "to_mlx", True)
    return report
