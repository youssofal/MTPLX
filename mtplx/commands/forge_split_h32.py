"""Forge v5 lane: frequency-split vocab + Hadamard-32/128 rotation + ALS/WLS.

Builds ``Qwen4-35B-A3B-MTPLX-Bare-Speed-v5-H32-Split`` (~20.61 GB decimal trunk,
targeting < 0.040 mean KL vs BF16, 333/333 untouched BF16 vision tensors via
``mtplx.vision_graft``):

- ``embed_tokens`` + ``lm_head``: frequency-split 8-bit/g64 hot band (top 5% =
  12,416 rows, optional H128) + 4-bit/g64 cold band (235,904 rows, optional H32).
- 30x GDN ``in_proj_{qkv,z}`` and ``out_proj`` + 10x QSA ``{q,k,v,o}_proj``:
  8-bit/g64 (optional H32 input rotation).
- ``in_proj_{a,b}``, routers (``mlp.gate``), ``shared_expert_gate``,
  ``block_inject_weight``, norms, and conv weights: BF16.
- Hyper-connection ``input_mix_weight_{down,up}``, PLE ``{key,value}_proj``,
  and QSA ``indexer.index_qk_proj``: 8-bit/g64 (or BF16 with ``mhc_bf16=True`` /
  ``ple_bf16=True``).
- Routed experts (``switch_mlp.{gate,up,down}_proj``) + shared experts:
  4-bit/g64 with H32 input rotation + non-negative-scale ALS/WLS imatrix refit
  (or unrotated ALS/WLS with ``h32_experts=False`` / ``runtime_compat=True``).

Supports pure-CPU metadata-only ``plan_v5_split_h32`` (zero tensor reads, zero
GPU allocation) and streamed bounded-RAM ``forge_v5_h32_split``.
"""

from __future__ import annotations

import datetime
import fcntl
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from mtplx.commands.forge_qwen4_exp import (
    MTP_FILE,
    NGRAM_FILE,
    NGRAM_PRODUCTION_LAYOUT,
    TOKENIZER_ASSET_SUBDIRS,
    mtp_module_rule,
    ngram_layer,
    write_mtp_sidecar,
    write_ngram_sidecar,
)
from mtplx.kernels.split_lm_head import (
    DEFAULT_GROUP_SIZE,
    DEFAULT_HOT_COUNT,
    DEFAULT_PI_SESSIONS_DIR,
    SplitPrecisionEmbedding,
    SplitPrecisionLMHead,
    SplitPrecisionVocabSpec,
    TokenFrequencyRanking,
    build_token_frequency_ranking,
)
from mtplx.vision_graft import (
    VisionGraftError,
    graft_vision_tower,
    validate_qwen4_vision_artifact,
)

V5_RECIPE_NAME = "qwen4-bare-speed-v5-h32-split"
V5_PACK_DIR_NAME = "Qwen4-35B-A3B-MTPLX-Bare-Speed-v5-H32-Split"
V5_COMPAT_PACK_DIR_NAME = "Qwen4-35B-A3B-MTPLX-Bare-Speed-v5-Split-Compat"
EXPECTED_VISION_TENSORS = 333
DEFAULT_SEED = 4042
DEFAULT_ALS_ITERS = 3
DEFAULT_SHARD_BYTES = 4 * (2**30)
DEFAULT_GPU_LOCK = Path.home() / ".mtplx" / "locks" / "gpu-model.lock"

# Reference trunk payload bytes (decimal GB: 21.084 GB shipped, 21.125 GB v4-ALS).
SHIPPED_BARE_SPEED_TRUNK_BYTES = 21_084_110_360
V4_ALS_BARE_SPEED_TRUNK_BYTES = 21_125_398_040

QWEN4_NATIVE_SAMPLER: dict[str, float | int] = {
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
    "temperature": 1.0,
    "top_k": 20,
    "top_p": 0.95,
}

DEFAULT_SOURCE_CANDIDATES: tuple[Path, ...] = (
    Path.home() / "Models" / "hf" / "hub" / "models--Qwen--Qwen4-35B-A3B",
    Path.home() / "models" / "hf" / "hub" / "models--Qwen--Qwen4-35B-A3B",
)

DEFAULT_IMATRIX_CANDIDATES: tuple[Path, ...] = (
    Path(
        "/Users/youssof/Projects/MTPLX-release/mtplx/outputs/"
        "v3-night-plan-20261206/kld_stage3b/qwen4_35b_heldout_imatrix.npz"
    ),
)

DEFAULT_NGRAM_CANDIDATES: tuple[Path, ...] = (
    Path.home()
    / ".mtplx"
    / "models"
    / "Qwen4-35B-A3B-MTPLX-Bare-Speed"
    / "ngram-table.safetensors",
)

_ITEM_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

_GDN_8BIT_SUFFIXES: tuple[str, ...] = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_qkvz",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
)
_QSA_8BIT_SUFFIXES: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
)
_BF16_KEEP_SUFFIXES: tuple[str, ...] = (
    "linear_attn.in_proj_a",
    "linear_attn.in_proj_b",
    "linear_attn.in_proj_ba",
    "block_inject_weight",
)
_ROUTER_8BIT_SUFFIXES: tuple[str, ...] = (
    "mlp.gate",
    "shared_expert_gate",
)
_MHC_DOWN_UP_SUFFIXES: tuple[str, ...] = (
    "input_mix_weight_down",
    "input_mix_weight_up",
)
_PLE_PROJ_SUFFIXES: tuple[str, ...] = (
    "ple.key_proj",
    "ple.value_proj",
)
_SHARED_EXPERT_SUFFIXES: tuple[str, ...] = (
    "shared_expert.gate_proj",
    "shared_expert.up_proj",
    "shared_expert.down_proj",
)
_ROUTED_EXPERT_SUFFIXES: tuple[str, ...] = (
    "switch_mlp.gate_proj",
    "switch_mlp.up_proj",
    "switch_mlp.down_proj",
)


class ForgeSplitH32Error(RuntimeError):
    """Fail-closed error raised by the v5 H32 frequency-split forge lane."""


@dataclass(frozen=True)
class V5SplitH32Config:
    """Recipe configuration for ``Qwen4-35B-A3B-MTPLX-Bare-Speed-v5-H32-Split``."""

    recipe_name: str = V5_RECIPE_NAME
    pack_dir_name: str = V5_PACK_DIR_NAME
    hot_count: int = DEFAULT_HOT_COUNT
    hot_bits: int = 8
    cold_bits: int = 4
    group_size: int = DEFAULT_GROUP_SIZE
    split_vocab: bool = True
    h32_vocab: bool = True
    vocab_hot_block_size: int = 128
    vocab_cold_block_size: int = 32
    h32_dense: bool = True
    h32_experts: bool = True
    dense_block_size: int = 32
    expert_block_size: int = 32
    shared_expert_bits: int = 4
    mhc_bf16: bool = True
    ple_bf16: bool = True
    sign_mode: str = "sandwich"
    signs_dtype: str = "int8"
    scale_dtype: str = "bfloat16"
    als_iters: int = DEFAULT_ALS_ITERS
    als_max_bits: int = 4
    seed: int = DEFAULT_SEED
    runtime_compat: bool = False
    mtp_bits: int = 4
    mtp_group_size: int = 32
    mtp_qsa_8bit: bool = True
    ngram_bits: int = NGRAM_PRODUCTION_LAYOUT[0]
    ngram_group_size: int = NGRAM_PRODUCTION_LAYOUT[1]
    target_mean_kl: float = 0.040
    row_chunk: int = 16_384
    expert_chunk: int = 32
    shard_bytes: int = DEFAULT_SHARD_BYTES

    @property
    def effective_h32_dense(self) -> bool:
        return (not self.runtime_compat) and self.h32_dense

    @property
    def effective_h32_experts(self) -> bool:
        return (not self.runtime_compat) and self.h32_experts

    @property
    def effective_h32_vocab(self) -> bool:
        return (not self.runtime_compat) and self.h32_vocab

    def vocab_spec(self, vocab_size: int, hidden_size: int) -> SplitPrecisionVocabSpec:
        hot_bs = self.vocab_hot_block_size if self.effective_h32_vocab else 0
        cold_bs = self.vocab_cold_block_size if self.effective_h32_vocab else 0
        return SplitPrecisionVocabSpec(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            hot_count=self.hot_count,
            hot_bits=self.hot_bits,
            cold_bits=self.cold_bits,
            hot_group_size=self.group_size,
            cold_group_size=self.group_size,
            hot_block_size=hot_bs,
            cold_block_size=cold_bs,
            sign_mode=self.sign_mode,
            scale_dtype=self.scale_dtype,
            signs_dtype=self.signs_dtype,
            seed=self.seed,
        )


def _log(msg: str) -> None:
    print(f"[forge-v5] {msg}", file=sys.stderr, flush=True)


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    """Read only the JSON header of a safetensors shard (zero tensor I/O)."""
    with path.open("rb") as handle:
        raw_len = handle.read(8)
        if len(raw_len) != 8:
            raise ForgeSplitH32Error(f"{path} is truncated (missing 8-byte header size)")
        (header_len,) = struct.unpack("<Q", raw_len)
        raw_hdr = handle.read(header_len)
        if len(raw_hdr) != header_len:
            raise ForgeSplitH32Error(f"{path} header is truncated")
        try:
            header = json.loads(raw_hdr.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ForgeSplitH32Error(f"{path} invalid safetensors header JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise ForgeSplitH32Error(f"{path} safetensors header is not a JSON object")
    return header, 8 + header_len


def resolve_upstream_source(explicit: Path | None = None) -> Path:
    """Resolve an upstream ``Qwen/Qwen4-35B-A3B`` snapshot directory."""
    if explicit is not None:
        cand = explicit.expanduser().resolve()
        if (cand / "config.json").is_file():
            return cand
        snaps = cand / "snapshots"
        if snaps.is_dir():
            dirs = sorted(p for p in snaps.iterdir() if p.is_dir() and (p / "config.json").is_file())
            if dirs:
                return dirs[-1]
        raise ForgeSplitH32Error(f"Invalid --source directory (no config.json): {explicit}")

    for base in DEFAULT_SOURCE_CANDIDATES:
        snaps = base / "snapshots"
        if not snaps.is_dir():
            continue
        ref_main = base / "refs" / "main"
        if ref_main.is_file():
            rev = ref_main.read_text(encoding="utf-8").strip()
            target = snaps / rev
            if (target / "config.json").is_file():
                return target.resolve()
        dirs = sorted(p for p in snaps.iterdir() if p.is_dir() and (p / "config.json").is_file())
        if dirs:
            return dirs[-1].resolve()
    raise ForgeSplitH32Error(
        "Could not locate cached Qwen/Qwen4-35B-A3B BF16 checkpoint; pass --source explicitly."
    )


def resolve_existing_imatrix(explicit: Path | None = None) -> Path | None:
    """Locate an existing held-out diagonal imatrix ``.npz``/``.safetensors``."""
    if explicit is not None:
        p = explicit.expanduser().resolve()
        if not p.is_file():
            raise ForgeSplitH32Error(f"Requested --imatrix file does not exist: {explicit}")
        return p
    for cand in DEFAULT_IMATRIX_CANDIDATES:
        if cand.is_file():
            return cand.resolve()
    return None


def inspect_imatrix_metadata(path: Path) -> dict[str, Any]:
    """Read key count and size of a saved imatrix archive without GPU allocation."""
    size_bytes = path.stat().st_size
    if path.suffix == ".safetensors":
        hdr, _ = read_safetensors_header(path)
        keys = [k for k in hdr if k != "__metadata__"]
        return {"path": str(path), "format": "safetensors", "keys": len(keys), "bytes": size_bytes}
    import zipfile

    with zipfile.ZipFile(path, "r") as zf:
        keys = [n[:-4] for n in zf.namelist() if n.endswith(".npy")]
    return {"path": str(path), "format": "npz", "keys": len(keys), "bytes": size_bytes}


def resolve_existing_ngram(explicit: Path | None = None) -> Path | None:
    """Locate an existing local 4b/g32 ``ngram-table.safetensors`` for CoW cloning."""
    if explicit is not None:
        p = explicit.expanduser().resolve()
        if not p.is_file():
            raise ForgeSplitH32Error(f"Requested --ngram-reuse file does not exist: {explicit}")
        return p
    for cand in DEFAULT_NGRAM_CANDIDATES:
        if cand.is_file():
            return cand.resolve()
    return None


def verify_ngram_header(
    path: Path,
    *,
    expected_bits: int = NGRAM_PRODUCTION_LAYOUT[0],
    expected_group: int = NGRAM_PRODUCTION_LAYOUT[1],
    expected_rows: int | None = None,
    expected_dim: int | None = None,
) -> dict[str, Any]:
    """Fail-closed header verification of an existing ``ngram-table.safetensors``."""
    header, data_start = read_safetensors_header(path)
    file_size = path.stat().st_size
    meta = header.get("__metadata__") or {}
    bits = int(meta.get("ngram_bits", -1))
    group = int(meta.get("ngram_group_size", -1))
    rows = int(meta.get("rows", -1))
    dim = int(meta.get("dim", -1))
    if (bits, group) != (expected_bits, expected_group):
        raise ForgeSplitH32Error(
            f"{path}: n-gram layout {bits}b/g{group} != expected {expected_bits}b/g{expected_group}"
        )
    if expected_rows is not None and rows != expected_rows:
        raise ForgeSplitH32Error(f"{path}: n-gram rows {rows} != expected {expected_rows}")
    if expected_dim is not None and dim != expected_dim:
        raise ForgeSplitH32Error(f"{path}: n-gram dim {dim} != expected {expected_dim}")
    required = ("ngram.weight", "ngram.scales", "ngram.biases") if bits > 0 else ("ngram.weight",)
    payload_bytes = 0
    max_end = 0
    for key in required:
        info = header.get(key)
        if not isinstance(info, dict):
            raise ForgeSplitH32Error(f"{path}: missing {key}")
        lo, hi = (int(x) for x in info["data_offsets"])
        shape = [int(d) for d in info["shape"]]
        dtype = str(info["dtype"])
        if dtype not in _ITEM_BYTES or hi < lo or (hi - lo) != math.prod(shape) * _ITEM_BYTES[dtype]:
            raise ForgeSplitH32Error(f"{path}: invalid extent for {key}")
        payload_bytes += hi - lo
        max_end = max(max_end, hi)
    if data_start + max_end != file_size:
        raise ForgeSplitH32Error(
            f"{path}: truncated/trailing payload ({data_start + max_end} != {file_size})"
        )
    return {
        "path": str(path),
        "bits": bits,
        "group_size": group,
        "rows": rows,
        "dim": dim,
        "scale_dtype": str(header["ngram.scales"]["dtype"]) if bits > 0 else "BF16",
        "payload_bytes": payload_bytes,
        "file_bytes": file_size,
    }


def load_source_inventory(source: Path) -> dict[str, Any]:
    """Read upstream config, index, and safetensors headers (pure CPU, no tensor data)."""
    cfg_path = source / "config.json"
    idx_path = source / "model.safetensors.index.json"
    if not cfg_path.is_file() or not idx_path.is_file():
        raise ForgeSplitH32Error(f"{source} is missing config.json or model.safetensors.index.json")
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    index = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ForgeSplitH32Error(f"{source} index has empty weight_map")
    shard_names = sorted(set(str(v) for v in weight_map.values()))

    tensors: dict[str, dict[str, Any]] = {}
    vision_count = 0
    vision_bytes = 0
    vision_dtypes: dict[str, int] = {}
    ngram_rows = 0
    ngram_dim = 0
    ngram_shards = 0

    for shard_name in shard_names:
        shard_path = source / shard_name
        if not shard_path.is_file():
            raise ForgeSplitH32Error(f"Missing upstream shard: {shard_path}")
        file_size = shard_path.stat().st_size
        header, data_start = read_safetensors_header(shard_path)
        for key, info in header.items():
            if key == "__metadata__":
                continue
            lo, hi = (int(x) for x in info["data_offsets"])
            shape = [int(d) for d in info["shape"]]
            dtype = str(info["dtype"])
            if dtype not in _ITEM_BYTES:
                raise ForgeSplitH32Error(f"Unsupported dtype {dtype!r} on {key}")
            nbytes = hi - lo
            if lo < 0 or hi < lo or nbytes != math.prod(shape) * _ITEM_BYTES[dtype] or data_start + hi > file_size:
                raise ForgeSplitH32Error(f"Invalid extent for {shard_name}:{key}")
            tensors[key] = {"dtype": dtype, "shape": shape, "nbytes": nbytes, "shard": shard_name}
            if key.startswith(("model.visual.", "vision_tower.")):
                vision_count += 1
                vision_bytes += nbytes
                vision_dtypes[dtype] = vision_dtypes.get(dtype, 0) + 1
            elif ".ngram_embedding.shard_" in key or key.endswith(".ngram_embedding.weight"):
                ngram_shards += 1
                ngram_rows += shape[0]
                ngram_dim = shape[1]

    missing = sorted(set(weight_map) - set(tensors))
    if missing:
        raise ForgeSplitH32Error(
            f"Index references {len(missing)} tensors missing from headers (e.g. {missing[0]})"
        )
    return {
        "source": str(source),
        "config": config,
        "shard_count": len(shard_names),
        "tensor_count": len(tensors),
        "tensors": tensors,
        "vision_count": vision_count,
        "vision_bytes": vision_bytes,
        "vision_dtypes": vision_dtypes,
        "ngram_shards": ngram_shards,
        "ngram_rows": ngram_rows,
        "ngram_dim": ngram_dim,
    }


def module_policy(module_path: str, cfg: V5SplitH32Config) -> dict[str, Any]:
    """Return exact quantization/rotation decision for a canonical module path.

    Returned dict has ``bucket``, ``kind`` (``"split_vocab"``, ``"affine"``, or
    ``"bf16"``), plus ``bits``, ``group_size``, ``block_size``, and ``use_als``.
    """
    if module_path.endswith("embed_tokens"):
        if cfg.split_vocab:
            return {"bucket": "embed_tokens", "kind": "split_vocab"}
        return {
            "bucket": "embed_tokens",
            "kind": "affine",
            "bits": 8,
            "group_size": cfg.group_size,
            "block_size": 0,
            "use_als": False,
        }
    if module_path.endswith("lm_head"):
        if cfg.split_vocab:
            return {"bucket": "lm_head", "kind": "split_vocab"}
        return {
            "bucket": "lm_head",
            "kind": "affine",
            "bits": 8,
            "group_size": cfg.group_size,
            "block_size": 0,
            "use_als": False,
        }
    if any(module_path.endswith(s) for s in _BF16_KEEP_SUFFIXES):
        if "in_proj_a" in module_path or "in_proj_b" in module_path:
            bucket = "gdn_in_proj_ab"
        else:
            bucket = "mhc_block_inject"
        return {"bucket": bucket, "kind": "bf16"}
    if any(module_path.endswith(s) for s in _ROUTER_8BIT_SUFFIXES):
        bucket = "mlp_router_gate" if module_path.endswith("mlp.gate") else "shared_expert_gate"
        return {
            "bucket": bucket,
            "kind": "affine",
            "bits": 8,
            "group_size": 64,
            "block_size": 0,
            "use_als": False,
        }
    if any(module_path.endswith(s) for s in _MHC_DOWN_UP_SUFFIXES):
        if cfg.mhc_bf16:
            return {"bucket": "mhc_down_up", "kind": "bf16"}
        return {
            "bucket": "mhc_down_up",
            "kind": "affine",
            "bits": 8,
            "group_size": cfg.group_size,
            "block_size": 0,
            "use_als": False,
        }
    if any(module_path.endswith(s) for s in _PLE_PROJ_SUFFIXES):
        if cfg.ple_bf16:
            return {"bucket": "ple_proj", "kind": "bf16"}
        return {
            "bucket": "ple_proj",
            "kind": "affine",
            "bits": 8,
            "group_size": cfg.group_size,
            "block_size": 0,
            "use_als": False,
        }
    if module_path.endswith("indexer.index_qk_proj"):
        return {
            "bucket": "qsa_indexer",
            "kind": "affine",
            "bits": 8,
            "group_size": cfg.group_size,
            "block_size": 0,
            "use_als": False,
        }
    if any(module_path.endswith(s) for s in _GDN_8BIT_SUFFIXES):
        bucket = "gdn_out_proj" if module_path.endswith("out_proj") else "gdn_in_proj_qkvz"
        return {
            "bucket": bucket,
            "kind": "affine",
            "bits": 8,
            "group_size": cfg.group_size,
            "block_size": cfg.dense_block_size if cfg.effective_h32_dense else 0,
            "use_als": 8 <= cfg.als_max_bits,
        }
    if any(module_path.endswith(s) for s in _QSA_8BIT_SUFFIXES):
        return {
            "bucket": "qsa_proj",
            "kind": "affine",
            "bits": 8,
            "group_size": cfg.group_size,
            "block_size": cfg.dense_block_size if cfg.effective_h32_dense else 0,
            "use_als": 8 <= cfg.als_max_bits,
        }
    if any(module_path.endswith(s) for s in _SHARED_EXPERT_SUFFIXES):
        sb = int(cfg.shared_expert_bits)
        return {
            "bucket": "shared_expert",
            "kind": "affine",
            "bits": sb,
            "group_size": cfg.group_size,
            "block_size": cfg.expert_block_size if (cfg.effective_h32_experts and sb <= 4) else 0,
            "use_als": sb <= cfg.als_max_bits,
        }
    if any(module_path.endswith(s) for s in _ROUTED_EXPERT_SUFFIXES):
        bucket = "routed_down" if module_path.endswith("down_proj") else "routed_gate_up"
        return {
            "bucket": bucket,
            "kind": "affine",
            "bits": 4,
            "group_size": cfg.group_size,
            "block_size": cfg.expert_block_size if cfg.effective_h32_experts else 0,
            "use_als": 4 <= cfg.als_max_bits,
        }
    return {"bucket": "other", "kind": "bf16"}


def _affine_tensor_bytes(shape: Sequence[int], bits: int, group_size: int, scale_itemsize: int = 2) -> int:
    in_dim = int(shape[-1])
    rows = math.prod(int(d) for d in shape[:-1])
    w_bytes = rows * (in_dim * bits) // 8
    meta_bytes = rows * 2 * (in_dim // group_size) * scale_itemsize
    return w_bytes + meta_bytes


def _canonical_raw_weight_path(raw_key: str) -> str:
    if raw_key == "lm_head.weight":
        return "language_model.lm_head"
    if raw_key.startswith("model.language_model."):
        k = raw_key.replace("model.language_model.", "language_model.model.", 1)
    else:
        k = raw_key
    return k[: -len(".weight")] if k.endswith(".weight") else k


def _estimate_mtp_bytes(inventory: dict[str, Any], cfg: V5SplitH32Config) -> int:
    text_cfg = inventory["config"].get("text_config") or inventory["config"]
    hidden = int(text_cfg["hidden_size"])
    inter = int(text_cfg["moe_intermediate_size"])
    total = 0
    for key, info in inventory["tensors"].items():
        if not key.startswith("mtp."):
            continue
        stripped = key[len("mtp.") :]
        shape = list(info["shape"])
        if stripped.endswith(".mlp.experts.gate_up_proj"):
            n_exp = shape[0]
            prefix = stripped.rsplit(".mlp.experts.", 1)[0]
            for proj in ("gate_proj", "up_proj"):
                sub_name = f"{prefix}.mlp.switch_mlp.{proj}.weight"
                rule = mtp_module_rule(
                    sub_name,
                    mtp_bits=cfg.mtp_bits,
                    mtp_group=cfg.mtp_group_size,
                    qsa_8bit=cfg.mtp_qsa_8bit,
                )
                sub_shape = [n_exp, inter, hidden]
                total += (
                    _affine_tensor_bytes(sub_shape, rule[0], rule[1])
                    if rule is not None
                    else math.prod(sub_shape) * 2
                )
        elif stripped.endswith(".mlp.experts.down_proj"):
            n_exp = shape[0]
            prefix = stripped.rsplit(".mlp.experts.", 1)[0]
            sub_name = f"{prefix}.mlp.switch_mlp.down_proj.weight"
            rule = mtp_module_rule(
                sub_name,
                mtp_bits=cfg.mtp_bits,
                mtp_group=cfg.mtp_group_size,
                qsa_8bit=cfg.mtp_qsa_8bit,
            )
            sub_shape = [n_exp, hidden, inter]
            total += (
                _affine_tensor_bytes(sub_shape, rule[0], rule[1])
                if rule is not None
                else math.prod(sub_shape) * 2
            )
        else:
            rule = mtp_module_rule(
                stripped,
                mtp_bits=cfg.mtp_bits,
                mtp_group=cfg.mtp_group_size,
                qsa_8bit=cfg.mtp_qsa_8bit,
            )
            if rule is not None and len(shape) >= 2:
                total += _affine_tensor_bytes(shape, rule[0], rule[1])
            else:
                total += info["nbytes"]
    return total


def _record_component(
    summary: dict[str, dict[str, Any]],
    bucket: str,
    *,
    nbytes: int,
    params: int,
    label: str,
    tensors: int = 1,
) -> None:
    entry = summary.setdefault(
        bucket,
        {"bytes": 0, "params": 0, "tensors": 0, "precisions": {}},
    )
    entry["bytes"] += int(nbytes)
    entry["params"] += int(params)
    entry["tensors"] += int(tensors)
    entry["precisions"][label] = entry["precisions"].get(label, 0) + int(tensors)


def plan_v5_split_h32(
    source: Path,
    cfg: V5SplitH32Config,
    *,
    imatrix_path: Path | None = None,
    ngram_reuse_path: Path | None = None,
) -> dict[str, Any]:
    """Pure-CPU exact byte plan from upstream safetensors headers (zero GPU)."""
    inv = load_source_inventory(source)
    config = inv["config"]
    text_cfg = config.get("text_config") or config
    vocab_size = int(text_cfg["vocab_size"])
    hidden_size = int(text_cfg["hidden_size"])
    moe_inter = int(text_cfg["moe_intermediate_size"])
    v_spec = cfg.vocab_spec(vocab_size, hidden_size)
    scale_sz = v_spec.scale_itemsize
    signs_sz = v_spec.signs_itemsize

    if inv["vision_count"] != EXPECTED_VISION_TENSORS:
        raise ForgeSplitH32Error(
            f"Law 1 source check failed: expected {EXPECTED_VISION_TENSORS} vision tensors, "
            f"found {inv['vision_count']} in {source}"
        )

    summary: dict[str, dict[str, Any]] = {}
    lm_no_ple = 0
    ple_bytes = 0
    hadamard_signs_bytes = 0
    rotated_module_count = 0
    split_vocab_saved_bytes = 0

    for raw_key, info in sorted(inv["tensors"].items()):
        if raw_key.startswith(("model.visual.", "vision_tower.", "mtp.")):
            continue
        if ".ngram_embedding.shard_" in raw_key or raw_key.endswith(".ngram_embedding.weight"):
            continue

        shape = list(info["shape"])
        dtype = str(info["dtype"])
        is_ple = ".ple." in raw_key

        if raw_key.endswith(".mlp.experts.gate_up_proj"):
            n_exp = shape[0]
            sub_shape = [n_exp, moe_inter, hidden_size]
            params = math.prod(sub_shape)
            pol = module_policy("switch_mlp.gate_proj", cfg)
            bs = int(pol["block_size"])
            for _ in ("gate_proj", "up_proj"):
                nb = _affine_tensor_bytes(sub_shape, pol["bits"], pol["group_size"], scale_sz)
                sign_b = (hidden_size * signs_sz) if bs > 0 else 0
                hadamard_signs_bytes += sign_b
                if bs > 0:
                    rotated_module_count += 1
                lbl = f"{pol['bits']}b/g{pol['group_size']}" + (f"+H{bs}" if bs > 0 else "")
                if pol["use_als"]:
                    lbl += "+ALS"
                _record_component(summary, "routed_gate_up", nbytes=nb + sign_b, params=params, label=lbl)
                lm_no_ple += nb + sign_b
            continue

        if raw_key.endswith(".mlp.experts.down_proj"):
            n_exp = shape[0]
            sub_shape = [n_exp, hidden_size, moe_inter]
            params = math.prod(sub_shape)
            pol = module_policy("switch_mlp.down_proj", cfg)
            bs = int(pol["block_size"])
            nb = _affine_tensor_bytes(sub_shape, pol["bits"], pol["group_size"], scale_sz)
            sign_b = (moe_inter * signs_sz) if bs > 0 else 0
            hadamard_signs_bytes += sign_b
            if bs > 0:
                rotated_module_count += 1
            lbl = f"{pol['bits']}b/g{pol['group_size']}" + (f"+H{bs}" if bs > 0 else "")
            if pol["use_als"]:
                lbl += "+ALS"
            _record_component(summary, "routed_down", nbytes=nb + sign_b, params=params, label=lbl)
            lm_no_ple += nb + sign_b
            continue

        if len(shape) < 2 or not raw_key.endswith(".weight") or raw_key.endswith("conv1d.weight"):
            nb = int(info["nbytes"])
            params = math.prod(shape)
            if is_ple:
                bucket = "ple_int_buffers" if dtype == "I64" else "ple_norm_conv"
                ple_bytes += nb
            else:
                bucket = "norms_and_conv"
                lm_no_ple += nb
            _record_component(summary, bucket, nbytes=nb, params=params, label=dtype)
            continue

        mod_path = _canonical_raw_weight_path(raw_key)
        pol = module_policy(mod_path, cfg)
        params = math.prod(shape)

        if pol["kind"] == "split_vocab":
            include_inv = mod_path.endswith("lm_head")
            vb = v_spec.byte_budget(include_inv_positions=include_inv)
            nb = int(vb["total_bytes"])
            hadamard_signs_bytes += int(vb["signs_bytes"])
            if vb["signs_bytes"] > 0:
                rotated_module_count += 1
            split_vocab_saved_bytes += int(vb["saved_vs_uniform_8bit_bytes"])
            hot_tag = f"{v_spec.hot_bits}b" + (f"+H{v_spec.hot_block_size}" if v_spec.hot_block_size else "")
            cold_tag = f"{v_spec.cold_bits}b" + (f"+H{v_spec.cold_block_size}" if v_spec.cold_block_size else "")
            lbl = f"split({v_spec.hot_count}@{hot_tag}/{v_spec.cold_count}@{cold_tag},g{v_spec.hot_group_size})"
            _record_component(summary, pol["bucket"], nbytes=nb, params=params, label=lbl)
            lm_no_ple += nb
        elif pol["kind"] == "affine":
            bs = int(pol["block_size"])
            nb = _affine_tensor_bytes(shape, pol["bits"], pol["group_size"], scale_sz)
            sign_b = (int(shape[-1]) * signs_sz) if bs > 0 else 0
            hadamard_signs_bytes += sign_b
            if bs > 0:
                rotated_module_count += 1
            lbl = f"{pol['bits']}b/g{pol['group_size']}" + (f"+H{bs}" if bs > 0 else "")
            if pol["use_als"]:
                lbl += "+ALS"
            _record_component(summary, pol["bucket"], nbytes=nb + sign_b, params=params, label=lbl)
            if is_ple:
                ple_bytes += nb + sign_b
            else:
                lm_no_ple += nb + sign_b
        else:
            nb = int(info["nbytes"])
            _record_component(summary, pol["bucket"], nbytes=nb, params=params, label=dtype)
            if is_ple:
                ple_bytes += nb
            else:
                lm_no_ple += nb

    trunk_bytes = lm_no_ple + ple_bytes
    ngram_bytes = 0
    if inv["ngram_rows"] > 0:
        ngram_bytes = _affine_tensor_bytes(
            [inv["ngram_rows"], inv["ngram_dim"]],
            cfg.ngram_bits,
            cfg.ngram_group_size,
            scale_sz,
        )
    mtp_bytes = _estimate_mtp_bytes(inv, cfg)
    vision_bytes = int(inv["vision_bytes"])
    full_payload_bytes = trunk_bytes + ngram_bytes + vision_bytes + mtp_bytes

    imatrix_info = inspect_imatrix_metadata(imatrix_path) if imatrix_path is not None else None
    ngram_reuse_info = None
    if ngram_reuse_path is not None:
        ngram_reuse_info = verify_ngram_header(
            ngram_reuse_path,
            expected_bits=cfg.ngram_bits,
            expected_group=cfg.ngram_group_size,
            expected_rows=inv["ngram_rows"] or None,
            expected_dim=inv["ngram_dim"] or None,
        )

    lm_head_budget = v_spec.byte_budget(include_inv_positions=True)
    embed_budget = v_spec.byte_budget(include_inv_positions=False)

    return {
        "recipe_name": cfg.recipe_name,
        "pack_dir_name": cfg.pack_dir_name,
        "mode": "runtime_compat_unrotated" if cfg.runtime_compat else "h32_split",
        "source": str(source),
        "source_sha": source.name,
        "config": asdict(cfg),
        "effective_flags": {
            "split_vocab": cfg.split_vocab,
            "h32_vocab": cfg.effective_h32_vocab,
            "h32_dense": cfg.effective_h32_dense,
            "h32_experts": cfg.effective_h32_experts,
            "mhc_bf16": cfg.mhc_bf16,
            "ple_bf16": cfg.ple_bf16,
            "shared_expert_bits": cfg.shared_expert_bits,
        },
        "vocab_budget": {
            "lm_head": lm_head_budget,
            "embed_tokens": embed_budget,
            "combined_saved_vs_uniform_8bit_bytes": split_vocab_saved_bytes,
        },
        "bytes": {
            "lm_no_ple_bytes": lm_no_ple,
            "ple_bytes": ple_bytes,
            "trunk_bytes": trunk_bytes,
            "trunk_gb": trunk_bytes / 1e9,
            "trunk_gib": trunk_bytes / float(2**30),
            "hadamard_signs_bytes": hadamard_signs_bytes,
            "ngram_bytes": ngram_bytes,
            "ngram_gb": ngram_bytes / 1e9,
            "vision_bytes": vision_bytes,
            "vision_gb": vision_bytes / 1e9,
            "mtp_bytes": mtp_bytes,
            "mtp_gb": mtp_bytes / 1e9,
            "full_payload_bytes": full_payload_bytes,
            "full_gb": full_payload_bytes / 1e9,
            "full_gib": full_payload_bytes / float(2**30),
            "delta_vs_shipped_bare_bytes": trunk_bytes - SHIPPED_BARE_SPEED_TRUNK_BYTES,
            "delta_vs_v4_als_bytes": trunk_bytes - V4_ALS_BARE_SPEED_TRUNK_BYTES,
        },
        "rotated_module_count": rotated_module_count,
        "vision_source_check": {
            "count": inv["vision_count"],
            "expected": EXPECTED_VISION_TENSORS,
            "dtypes": inv["vision_dtypes"],
            "ok": inv["vision_count"] == EXPECTED_VISION_TENSORS,
        },
        "imatrix": imatrix_info,
        "ngram_reuse": ngram_reuse_info,
        "component_summary": {k: summary[k] for k in sorted(summary)},
    }


def format_plan_report(plan: dict[str, Any]) -> str:
    """Human-readable summary table for ``--dry-run``."""
    b = plan["bytes"]
    eff = plan["effective_flags"]
    lines = [
        f"Recipe         : {plan['recipe_name']} ({plan['mode']})",
        f"Pack dir       : {plan['pack_dir_name']}",
        f"Source         : {plan['source']}",
        f"Flags          : split_vocab={eff['split_vocab']} h32_vocab={eff['h32_vocab']} "
        f"h32_dense={eff['h32_dense']} h32_experts={eff['h32_experts']} "
        f"shared={eff['shared_expert_bits']}b mhc_bf16={eff['mhc_bf16']}",
        f"Rotated modules: {plan['rotated_module_count']} "
        f"(int8 signs: {b['hadamard_signs_bytes'] / 1e6:.3f} MB)",
        f"Vision source  : {plan['vision_source_check']['count']}/"
        f"{plan['vision_source_check']['expected']} {plan['vision_source_check']['dtypes']} (Law 1 OK)",
        f"Imatrix cache  : {plan['imatrix']['path']} ({plan['imatrix']['keys']} keys, "
        f"{plan['imatrix']['bytes'] / 1e6:.2f} MB)"
        if plan["imatrix"]
        else "Imatrix cache  : none (unweighted ALS/WLS)",
        f"N-gram reuse   : {plan['ngram_reuse']['path']} (CoW 4b/g32)"
        if plan["ngram_reuse"]
        else "N-gram reuse   : none (will quantize from source)",
        "",
        f"{'Component':<22} {'Tensors':>7} {'Bytes':>15} {'GB':>8}  Precision",
        "-" * 92,
    ]
    for name, info in plan["component_summary"].items():
        prec = ", ".join(f"{k} x{v}" for k, v in sorted(info["precisions"].items()))
        lines.append(
            f"{name:<22} {info['tensors']:>7} {info['bytes']:>15,} "
            f"{info['bytes'] / 1e9:>8.4f}  {prec}"
        )
    lines.extend(
        [
            "-" * 92,
            f"Trunk (LM+PLE) : {b['trunk_bytes']:,} B  ({b['trunk_gb']:.4f} GB / {b['trunk_gib']:.4f} GiB)",
            f"  vs v4-ALS    : {b['delta_vs_v4_als_bytes']:+,} B ({b['delta_vs_v4_als_bytes'] / 1e9:+.4f} GB)",
            f"  vs Bare-Speed: {b['delta_vs_shipped_bare_bytes']:+,} B ({b['delta_vs_shipped_bare_bytes'] / 1e9:+.4f} GB)",
            f"N-gram sidecar : {b['ngram_bytes']:,} B  ({b['ngram_gb']:.4f} GB)",
            f"Vision sidecar : {b['vision_bytes']:,} B  ({b['vision_gb']:.4f} GB)",
            f"MTP sidecar    : {b['mtp_bytes']:,} B  ({b['mtp_gb']:.4f} GB)",
            f"Full payload   : {b['full_payload_bytes']:,} B  ({b['full_gb']:.4f} GB / {b['full_gib']:.4f} GiB)",
        ]
    )
    if eff["split_vocab"]:
        lm = plan["vocab_budget"]["lm_head"]
        em = plan["vocab_budget"]["embed_tokens"]
        lines.append(
            f"Split lm_head  : {lm['total_bytes'] / 1e6:.2f} MB vs "
            f"{lm['uniform_8bit_bytes'] / 1e6:.2f} MB u8 "
            f"(-{lm['saved_vs_uniform_8bit_pct']:.2f}% total, "
            f"-{lm['payload_saved_vs_uniform_8bit_pct']:.2f}% payload)"
        )
        lines.append(
            f"Split embed    : {em['total_bytes'] / 1e6:.2f} MB vs "
            f"{em['uniform_8bit_bytes'] / 1e6:.2f} MB u8 "
            f"(-{em['saved_vs_uniform_8bit_pct']:.2f}% total)"
        )
        lines.append(
            f"Vocab saved    : {plan['vocab_budget']['combined_saved_vs_uniform_8bit_bytes'] / 1e6:.2f} MB combined"
        )
    return "\n".join(lines)


def _cow_clone(source: Path, destination: Path) -> bool:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    if sys.platform == "darwin":
        proc = subprocess.run(
            ["cp", "-c", str(source), str(destination)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return True
    shutil.copy2(source, destination)
    return False


def _load_tokenizer_best_effort(source: Path) -> Any | None:
    try:
        from mlx_lm.tokenizer_utils import load_tokenizer

        return load_tokenizer(source)
    except Exception:
        pass
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(source), trust_remote_code=False)
    except Exception:
        return None


def _lookup_imatrix(calib_map: dict[str, Any], module_path: str) -> Any | None:
    if not calib_map:
        return None
    if module_path in calib_map:
        return calib_map[module_path]
    if module_path.startswith("language_model."):
        stripped = module_path[len("language_model.") :]
        if stripped in calib_map:
            return calib_map[stripped]
    return None


def build_mtplx_runtime_json(
    *,
    source: Path,
    cfg: V5SplitH32Config,
    vocab_spec: SplitPrecisionVocabSpec,
    ranking: TokenFrequencyRanking | None,
    rotated_module_count: int,
    served_model_id: str | None = None,
    mtplx_version: str = "3.0.0",
) -> dict[str, Any]:
    """Build a valid V3 ``mtplx_runtime.json`` with ``split_vocab`` and ``hadamard``."""
    model_id = served_model_id or (
        "mtplx-qwen4-35b-a3b-bare-speed-v5-split-compat"
        if cfg.runtime_compat
        else "mtplx-qwen4-35b-a3b-bare-speed-v5-h32-split"
    )
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    lm_budget = vocab_spec.byte_budget(include_inv_positions=True)

    return {
        "arch_id": "qwen4-next",
        "artifact_role": "local_forged_rc",
        "base_trunk": "Qwen/Qwen4-35B-A3B",
        "exactness_baseline": {"status": "pending_full_load"},
        "forge_provenance": {
            "forge_recipe": {
                "als_iters": cfg.als_iters,
                "bare_speed": True,
                "body_bits": 4,
                "body_group_size": cfg.group_size,
                "body_mode": "affine",
                "mhc_bf16": cfg.mhc_bf16,
                "name": cfg.recipe_name,
                "ngram": {"bits": cfg.ngram_bits, "group_size": cfg.ngram_group_size},
                "qwen4_mtp_bits": cfg.mtp_bits,
                "qwen4_mtp_group_size": cfg.mtp_group_size,
                "qwen4_qsa_8bit": cfg.mtp_qsa_8bit,
                "runtime_compat": cfg.runtime_compat,
                "shared_expert_bits": cfg.shared_expert_bits,
            },
            "forged_at": now_iso,
            "forged_locally": True,
            "mtplx_version": mtplx_version,
            "source_format": "bf16_native",
            "source_repo": "Qwen/Qwen4-35B-A3B",
            "source_sha": source.name,
            "vision_policy": "law1_untouched_bf16_333_tensors",
        },
        "hadamard": {
            "dense_block_size": cfg.dense_block_size if cfg.effective_h32_dense else 0,
            "enabled": bool(
                cfg.effective_h32_dense or cfg.effective_h32_experts or cfg.effective_h32_vocab
            ),
            "expert_block_size": cfg.expert_block_size if cfg.effective_h32_experts else 0,
            "rotated_module_count": int(rotated_module_count),
            "runtime_compat": cfg.runtime_compat,
            "seed": cfg.seed,
            "sign_mode": cfg.sign_mode,
            "signs_dtype": cfg.signs_dtype,
            "signs_suffix": "hadamard_in_signs",
            "version": 1,
            "vocab_cold_block_size": vocab_spec.cold_block_size if cfg.split_vocab else 0,
            "vocab_hot_block_size": vocab_spec.hot_block_size if cfg.split_vocab else 0,
        },
        "kl_vs_bf16": {
            "status": "pending_eval",
            "target_mean_kl": cfg.target_mean_kl,
        },
        "model_family": "qwen4_moe",
        "mtp_contract": {
            "base_hidden_variant": "post_norm",
            "concat_order": "embedding_hidden",
            "hidden_variant": "post_norm",
            "mtp_position_mode": "cache",
            "mtp_quant_group_size": cfg.mtp_group_size,
            "mtp_quant_mode": "affine",
        },
        "mtp_depth_max": 3,
        "mtp_sidecar": "prequantized-mlx-affine-qwen-moe-switch-mlx",
        "mtplx_version": mtplx_version,
        "public_model_id": model_id,
        "recommended_profile": "turbo",
        "sampler": dict(QWEN4_NATIVE_SAMPLER),
        "served_model_id": model_id,
        "split_vocab": {
            "bytes_saved_lm_head": int(lm_budget["saved_vs_uniform_8bit_bytes"]),
            "cold_bits": vocab_spec.cold_bits,
            "cold_block_size": vocab_spec.cold_block_size,
            "cold_count": vocab_spec.cold_count,
            "cold_group_size": vocab_spec.cold_group_size,
            "enabled": cfg.split_vocab,
            "hot_bits": vocab_spec.hot_bits,
            "hot_block_size": vocab_spec.hot_block_size,
            "hot_count": vocab_spec.hot_count,
            "hot_group_size": vocab_spec.hot_group_size,
            "hot_token_coverage": (
                round(float(ranking.hot_token_coverage), 6) if ranking is not None else None
            ),
            "modules": (
                ["language_model.model.embed_tokens", "language_model.lm_head"]
                if cfg.split_vocab
                else []
            ),
            "ranking_method": ranking.method if ranking is not None else None,
            "sign_mode": vocab_spec.sign_mode,
            "version": 1,
            "vocab_size": vocab_spec.vocab_size,
        },
        "verified_on": {},
    }


def _measure_pack_bytes(pack_dir: Path) -> dict[str, int]:
    lm_no_ple = ple = ngram = vision = mtp = 0
    for shard in sorted(pack_dir.glob("*.safetensors")):
        hdr, data_start = read_safetensors_header(shard)
        max_end = 0
        for key, info in hdr.items():
            if key == "__metadata__":
                continue
            lo, hi = (int(x) for x in info["data_offsets"])
            nb = hi - lo
            max_end = max(max_end, hi)
            if shard.name == NGRAM_FILE:
                ngram += nb
            elif shard.name == "model-vision.safetensors":
                vision += nb
            elif shard.name == MTP_FILE:
                mtp += nb
            elif ".ple." in key:
                ple += nb
            else:
                lm_no_ple += nb
        if data_start + max_end != shard.stat().st_size:
            raise ForgeSplitH32Error(f"Truncated or trailing payload in {shard}")
    return {
        "lm_no_ple_bytes": lm_no_ple,
        "ple_bytes": ple,
        "trunk_bytes": lm_no_ple + ple,
        "ngram_bytes": ngram,
        "vision_bytes": vision,
        "mtp_bytes": mtp,
        "full_payload_bytes": lm_no_ple + ple + ngram + vision + mtp,
    }


def forge_v5_h32_split(
    source: Path,
    destination: Path,
    cfg: V5SplitH32Config,
    *,
    imatrix_path: Path | None = None,
    ngram_reuse_path: Path | None = None,
    freq_ranking_path: Path | None = None,
    pi_sessions_dir: Path | None = DEFAULT_PI_SESSIONS_DIR,
    use_pi_traces: bool = True,
    gpu_lock: Path | None = DEFAULT_GPU_LOCK,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute full streamed forging of a v5 H32 frequency-split Qwen4 pack."""
    if destination.exists():
        if not overwrite:
            raise ForgeSplitH32Error(f"Destination already exists: {destination}")
        shutil.rmtree(destination)

    plan = plan_v5_split_h32(
        source,
        cfg,
        imatrix_path=imatrix_path,
        ngram_reuse_path=ngram_reuse_path,
    )

    partial = destination.with_name(destination.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)

    lock_handle = None
    if gpu_lock is not None:
        gpu_lock.parent.mkdir(parents=True, exist_ok=True)
        lock_handle = gpu_lock.open("a+")
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)

    started = time.monotonic()
    try:
        import mlx.core as mx
        import numpy as np
        from mlx.utils import tree_flatten, tree_map

        from mtplx.models.qwen4_exp import Model, ModelArgs
        from mtplx.quant_hadamard import affine_wls_quantize, hadamard_quantize_affine

        mx.set_cache_limit(8 * (1024**3))
        partial.mkdir(parents=True, exist_ok=True)

        # 1. N-gram sidecar (CoW clone when available).
        src_config = json.loads((source / "config.json").read_text(encoding="utf-8"))
        has_ngram = ngram_layer(src_config) is not None
        ngram_report: dict[str, Any] | None = None
        if has_ngram:
            if ngram_reuse_path is not None and ngram_reuse_path.is_file():
                hdr_info = verify_ngram_header(
                    ngram_reuse_path,
                    expected_bits=cfg.ngram_bits,
                    expected_group=cfg.ngram_group_size,
                )
                cow = _cow_clone(ngram_reuse_path, partial / NGRAM_FILE)
                ngram_report = {**hdr_info, "cloned_from": str(ngram_reuse_path), "cow": cow}
                _log(f"Cloned n-gram sidecar (CoW={cow}) from {ngram_reuse_path}")
            else:
                ngram_report = write_ngram_sidecar(
                    source,
                    partial,
                    bits=cfg.ngram_bits,
                    group=cfg.ngram_group_size,
                )

        # 2. Optional diagonal activation imatrix cache.
        calib_map: dict[str, Any] = {}
        if imatrix_path is not None:
            if imatrix_path.suffix == ".safetensors":
                calib_map = mx.load(str(imatrix_path))
            else:
                with np.load(imatrix_path, allow_pickle=False) as data:
                    calib_map = {k: mx.array(data[k]) for k in data.files}
            _log(f"Loaded {len(calib_map)} imatrix tensors from {imatrix_path}")

        # 3. Token frequency ranking for split vocab.
        text_cfg = src_config.get("text_config") or src_config
        vocab_size = int(text_cfg["vocab_size"])
        hidden_size = int(text_cfg["hidden_size"])
        v_spec = cfg.vocab_spec(vocab_size, hidden_size)
        ranking: TokenFrequencyRanking | None = None
        if cfg.split_vocab:
            if freq_ranking_path is not None:
                ranking = TokenFrequencyRanking.load_npz(freq_ranking_path, hot_count=cfg.hot_count)
            elif use_pi_traces:
                tok = _load_tokenizer_best_effort(source)
                ranking = build_token_frequency_ranking(
                    tok,
                    vocab_size=vocab_size,
                    hot_count=cfg.hot_count,
                    trace_paths=pi_sessions_dir,
                )
            else:
                ranking = build_token_frequency_ranking(
                    None,
                    vocab_size=vocab_size,
                    hot_count=cfg.hot_count,
                )
            _log(
                f"Vocab ranking ({ranking.method}): hot={ranking.hot_count}/{ranking.vocab_size}, "
                f"tokens={ranking.total_tokens_counted:,}, "
                f"coverage={ranking.hot_token_coverage * 100:.2f}%"
            )

        # 4. Load & sanitize text body only (no vision, MTP, or n-gram sidecar).
        body_config = json.loads(json.dumps(src_config))
        if has_ngram:
            body_config.setdefault("text_config", {})["ngram_sidecar"] = True
        body_config.pop("model_file", None)
        model = Model(ModelArgs.from_dict(body_config))

        index = json.loads((source / "model.safetensors.index.json").read_text(encoding="utf-8"))
        weight_map = index["weight_map"]
        weights: dict[str, Any] = {}
        for filename in sorted(set(weight_map.values())):
            loaded = mx.load(str(source / filename))
            for k, v in loaded.items():
                if (
                    ".ngram_embedding.shard_" in k
                    or k.endswith(".ngram_embedding.weight")
                    or k.startswith(("mtp.", "model.visual.", "vision_tower."))
                ):
                    continue
                weights[k] = v
        weights = model.sanitize(weights)
        dt_name = body_config.get("torch_dtype") or (
            body_config.get("text_config") or {}
        ).get("dtype")
        if dt_name in ("float16", "bfloat16", "float32"):
            dt = getattr(mx, dt_name)
            cast_ok = getattr(model, "cast_predicate", lambda _: True)
            weights = {
                k: (v.astype(dt) if cast_ok(k) and mx.issubdtype(v.dtype, mx.floating) else v)
                for k, v in weights.items()
            }
        model.load_weights(list(weights.items()), strict=True)
        del weights

        # 5. Per-module streamed quantization + rotation (bounded RAM).
        quant_config: dict[str, Any] = {
            "group_size": cfg.group_size,
            "bits": 4,
            "mode": "affine",
        }
        hadamard_modules: dict[str, dict[str, Any]] = {}
        extra_sign_tensors: dict[str, Any] = {}
        split_vocab_meta: dict[str, dict[str, Any]] = {}
        als_count = 0
        h32_count = 0
        s_dtype = v_spec.scale_mx_dtype
        signs_dtype = v_spec.signs_mx_dtype

        for path, module in list(model.named_modules()):
            if not path or not hasattr(module, "to_quantized"):
                continue
            pol = module_policy(path, cfg)
            kind = pol["kind"]
            if kind == "bf16":
                continue

            parts = path.split(".")
            parent: Any = model
            for seg in parts[:-1]:
                parent = parent[int(seg)] if seg.isdigit() else getattr(parent, seg)
            leaf = parts[-1]

            if kind == "split_vocab":
                assert ranking is not None
                is_head = path.endswith("lm_head")
                cls_mod = SplitPrecisionLMHead if is_head else SplitPrecisionEmbedding
                new_mod = cls_mod.from_weight(
                    module.weight,
                    v_spec,
                    ranking.row_positions,
                    ranking.inv_row_positions,
                    imatrix=_lookup_imatrix(calib_map, path),
                    als_iters=cfg.als_iters,
                    row_chunk=cfg.row_chunk,
                    seed_prefix=path,
                )
                mx.eval(new_mod.parameters())
                split_vocab_meta[path] = {
                    **v_spec.to_dict(),
                    "include_inv_positions": is_head,
                }
                if v_spec.hot_block_size > 0 or v_spec.cold_block_size > 0:
                    h32_count += 1
            else:
                m_bits = int(pol["bits"])
                m_group = int(pol["group_size"])
                m_block = int(pol["block_size"])
                use_als = bool(pol["use_als"])
                cw = _lookup_imatrix(calib_map, path)
                if m_bits != 4 or m_group != cfg.group_size:
                    quant_config[path] = {"group_size": m_group, "bits": m_bits}

                if m_block > 0:
                    res = hadamard_quantize_affine(
                        module.weight,
                        bits=m_bits,
                        group_size=m_group,
                        block_size=m_block,
                        seed=f"{cfg.seed}:{path}",
                        imatrix=cw,
                        als_iters=cfg.als_iters if use_als else 0,
                        scale_dtype=s_dtype,
                        sign_mode=cfg.sign_mode,
                        signs_dtype=signs_dtype,
                        expert_chunk=cfg.expert_chunk,
                        compute_stats=False,
                    )
                    q_w, scales, biases, signs = res
                    mx.eval(q_w, scales, biases, signs)
                    new_mod = module.to_quantized(group_size=m_group, bits=m_bits, mode="affine")
                    new_mod.weight, new_mod.scales, new_mod.biases = q_w, scales, biases
                    extra_sign_tensors[f"{path}.hadamard_in_signs"] = signs
                    hadamard_modules[path] = {"axis": "in", "block_size": m_block}
                    h32_count += 1
                    if use_als:
                        als_count += 1
                elif use_als:
                    q_w, scales, biases = affine_wls_quantize(
                        module.weight,
                        bits=m_bits,
                        group_size=m_group,
                        imatrix=cw,
                        als_iters=cfg.als_iters,
                        scale_dtype=s_dtype,
                        expert_chunk=cfg.expert_chunk,
                    )
                    mx.eval(q_w, scales, biases)
                    new_mod = module.to_quantized(group_size=m_group, bits=m_bits, mode="affine")
                    new_mod.weight, new_mod.scales, new_mod.biases = q_w, scales, biases
                    als_count += 1
                else:
                    new_mod = module.to_quantized(group_size=m_group, bits=m_bits, mode="affine")
                    mx.eval(new_mod.parameters())

            if leaf.isdigit():
                parent[int(leaf)] = new_mod
            else:
                setattr(parent, leaf, new_mod)
            mx.clear_cache()

        # 6. Serialize sharded body safetensors (one tensor eval at a time).
        params = list(tree_flatten(model.parameters()))
        params.extend(sorted(extra_sign_tensors.items()))
        model.update(tree_map(lambda _: mx.array([]), model.parameters()))
        del model
        extra_sign_tensors.clear()
        total_parameters = sum(int(v.size) for _, v in params)

        shards: list[dict[str, Any]] = []
        current: dict[str, Any] = {}
        current_bytes = 0
        for key, value in params:
            if current and current_bytes + int(value.nbytes) > cfg.shard_bytes:
                shards.append(current)
                current, current_bytes = {}, 0
            current[key] = value
            current_bytes += int(value.nbytes)
        if current:
            shards.append(current)
        del params

        shard_count = len(shards)
        out_index_map: dict[str, str] = {}
        total_body_size = 0
        for i in range(shard_count):
            shard = shards[i]
            shards[i] = None  # type: ignore[assignment]
            for val in shard.values():
                mx.eval(val)
            shard_name = (
                f"model-{i + 1:05d}-of-{shard_count:05d}.safetensors"
                if shard_count > 1
                else "model.safetensors"
            )
            mx.save_safetensors(str(partial / shard_name), shard, metadata={"format": "mlx"})
            total_body_size += sum(int(v.nbytes) for v in shard.values())
            for k in shard:
                out_index_map[k] = shard_name
            del shard
            mx.clear_cache()
            _log(f"Wrote body shard {i + 1}/{shard_count} ({total_body_size / 1e9:.2f} GB)")

        (partial / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {
                        "total_size": total_body_size,
                        "total_parameters": total_parameters,
                    },
                    "weight_map": {k: out_index_map[k] for k in sorted(out_index_map)},
                },
                indent=4,
            ),
            encoding="utf-8",
        )

        # 7. Write MTP sidecar.
        mtp_report = write_mtp_sidecar(
            source,
            partial,
            mtp_bits=cfg.mtp_bits,
            mtp_group=cfg.mtp_group_size,
            qsa_8bit=cfg.mtp_qsa_8bit,
        )

        # 8. Write config.json with split_vocab & hadamard metadata + copy tokenizer assets.
        body_config["quantization"] = quant_config
        body_config["quantization_config"] = quant_config
        extra_tensors = (
            dict(body_config["mlx_lm_extra_tensors"])
            if isinstance(body_config.get("mlx_lm_extra_tensors"), dict)
            else {}
        )
        if has_ngram:
            extra_tensors["ngram_file"] = NGRAM_FILE
        if mtp_report.get("written"):
            extra_tensors["mtp_file"] = MTP_FILE
        body_config["mlx_lm_extra_tensors"] = extra_tensors
        if cfg.split_vocab:
            body_config["split_vocab"] = {
                "enabled": True,
                "version": 1,
                "modules": split_vocab_meta,
            }
        body_config["hadamard"] = {
            "enabled": bool(hadamard_modules or cfg.effective_h32_vocab),
            "version": 1,
            "sign_mode": cfg.sign_mode,
            "signs_dtype": cfg.signs_dtype,
            "signs_suffix": "hadamard_in_signs",
            "dense_block_size": cfg.dense_block_size if cfg.effective_h32_dense else 0,
            "expert_block_size": cfg.expert_block_size if cfg.effective_h32_experts else 0,
            "vocab_hot_block_size": v_spec.hot_block_size if cfg.split_vocab else 0,
            "vocab_cold_block_size": v_spec.cold_block_size if cfg.split_vocab else 0,
            "seed": cfg.seed,
            "runtime_compat": cfg.runtime_compat,
            "modules": hadamard_modules,
        }
        body_config["mtplx_recipe"] = {
            "name": cfg.recipe_name,
            "lane": "forge_split_h32",
            "runtime_compat": cfg.runtime_compat,
            "split_vocab": cfg.split_vocab,
            "base": {"bits": 4, "group_size": cfg.group_size},
            "ngram": (
                {"bits": cfg.ngram_bits, "group_size": cfg.ngram_group_size} if has_ngram else None
            ),
            "mtp": {"bits": cfg.mtp_bits, "group_size": cfg.mtp_group_size},
        }
        (partial / "config.json").write_text(
            json.dumps(dict(sorted(body_config.items())), indent=4),
            encoding="utf-8",
        )
        for item in source.iterdir():
            if item.name.startswith(".") or item.name.startswith("model") or item.name in {
                "config.json",
                "mtplx_runtime.json",
                "streaming_audit.json",
                "size-checksums.json",
            }:
                continue
            if item.suffix in {".json", ".jinja", ".txt", ".md"} and item.is_file():
                shutil.copy2(item, partial / item.name)
            elif item.is_dir() and item.name in TOKENIZER_ASSET_SUBDIRS:
                shutil.copytree(item, partial / item.name, dirs_exist_ok=True)

        # 9. Law 1 fail-closed 333/333 untouched BF16 vision graft + verification.
        vision_graft = graft_vision_tower(source, partial, verify_load=False)
        if vision_graft.get("status") not in ("grafted", "already-present"):
            raise VisionGraftError(f"Unexpected vision graft status: {vision_graft}")
        vision_val = validate_qwen4_vision_artifact(partial, expected_dtype="BF16")
        if int(vision_val.get("total_tensors", 0)) != EXPECTED_VISION_TENSORS:
            raise ForgeSplitH32Error(
                f"Law 1 violation: grafted {vision_val.get('total_tensors')} vision tensors, "
                f"expected {EXPECTED_VISION_TENSORS}"
            )
        if vision_val.get("dtypes") != {"BF16": EXPECTED_VISION_TENSORS}:
            raise ForgeSplitH32Error(
                f"Law 1 violation: vision dtypes {vision_val.get('dtypes')} != {{'BF16': 333}}"
            )

        # 10. Stamp mtplx_runtime.json + forge_manifest.json + verify exact byte parity.
        runtime_json = build_mtplx_runtime_json(
            source=source,
            cfg=cfg,
            vocab_spec=v_spec,
            ranking=ranking,
            rotated_module_count=h32_count,
        )
        (partial / "mtplx_runtime.json").write_text(
            json.dumps(runtime_json, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        actual_bytes = _measure_pack_bytes(partial)
        if actual_bytes["trunk_bytes"] != plan["bytes"]["trunk_bytes"]:
            raise ForgeSplitH32Error(
                f"Trunk byte mismatch: wrote {actual_bytes['trunk_bytes']:,}, "
                f"planned {plan['bytes']['trunk_bytes']:,}"
            )

        elapsed = round(time.monotonic() - started, 1)
        manifest = {
            "recipe_name": cfg.recipe_name,
            "destination": str(destination),
            "source": str(source),
            "seconds": elapsed,
            "planned": plan,
            "actual_bytes": actual_bytes,
            "body_report": {
                "shards": shard_count,
                "bytes": total_body_size,
                "parameters": total_parameters,
                "als_modules_refit": als_count,
                "rotated_modules": h32_count,
                "imatrix": str(imatrix_path) if imatrix_path else None,
            },
            "vocab_ranking": (
                {
                    "method": ranking.method,
                    "hot_count": ranking.hot_count,
                    "vocab_size": ranking.vocab_size,
                    "total_tokens_counted": ranking.total_tokens_counted,
                    "unique_tokens_seen": ranking.unique_tokens_seen,
                    "hot_token_coverage": ranking.hot_token_coverage,
                    "sources_used": ranking.sources_used,
                }
                if ranking is not None
                else None
            ),
            "ngram_report": ngram_report,
            "mtp_report": mtp_report,
            "vision_graft": vision_graft,
            "vision_validation": vision_val,
        }
        (partial / "forge_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(partial, destination)
        _log(
            f"Forged {destination.name} in {elapsed:.1f}s "
            f"(trunk={actual_bytes['trunk_bytes'] / 1e9:.4f} GB, "
            f"full={actual_bytes['full_payload_bytes'] / 1e9:.4f} GB, vision=333/333 BF16)"
        )
        return manifest
    except Exception:
        if partial.exists():
            shutil.rmtree(partial, ignore_errors=True)
        raise
    finally:
        if lock_handle is not None:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
            lock_handle.close()


__all__ = [
    "DEFAULT_ALS_ITERS",
    "DEFAULT_GPU_LOCK",
    "DEFAULT_IMATRIX_CANDIDATES",
    "DEFAULT_NGRAM_CANDIDATES",
    "DEFAULT_SEED",
    "DEFAULT_SOURCE_CANDIDATES",
    "EXPECTED_VISION_TENSORS",
    "ForgeSplitH32Error",
    "QWEN4_NATIVE_SAMPLER",
    "SHIPPED_BARE_SPEED_TRUNK_BYTES",
    "V4_ALS_BARE_SPEED_TRUNK_BYTES",
    "V5_COMPAT_PACK_DIR_NAME",
    "V5_PACK_DIR_NAME",
    "V5_RECIPE_NAME",
    "V5SplitH32Config",
    "build_mtplx_runtime_json",
    "forge_v5_h32_split",
    "format_plan_report",
    "inspect_imatrix_metadata",
    "load_source_inventory",
    "module_policy",
    "plan_v5_split_h32",
    "read_safetensors_header",
    "resolve_existing_imatrix",
    "resolve_existing_ngram",
    "resolve_upstream_source",
    "verify_ngram_header",
]
