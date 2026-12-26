#!/usr/bin/env python3
"""Validate Hugging Face model packs for vision completeness and card hygiene.

Checks performed:
1. ``config.json`` validity and ``vision_config`` presence for multimodal packs.
2. Real ``.safetensors`` binary headers (never trusting index JSON alone):
   - Verifies tensor byte offsets fit inside each shard file.
   - Counts actual vision tensors (``VISION_PREFIXES``):
       * Qwen 9B / 27B / 35B-A3B / Flash-Next: 333 tensors
       * Qwen 4B: 297 tensors
       * Inkling-2-Mini (``inkling2_loop`` / ``inkling2_vision``): 422 tensors
         (noted with live runtime image-test advisory)
       * Mistral 5 Nano: 276 tensors
   - Enforces BF16 dtype on standard packs or F16 on FP16 siblings.
   - Optionally cross-checks exact normalized vision keys against ``--upstream-dir``.
3. ``README.md`` hygiene:
   - Requires YAML frontmatter ``pipeline_tag: image-text-to-text`` on vision packs.
   - Bans unfilled ``{MEASURED_*}`` template placeholders.
   - Bans ``U+2014`` em dashes.
   - Runs generic third-party-name hygiene via external term list, regex, or
     SHA-256 hashed tokens (zero third-party names stored in tracked source).

Exit codes:
  0: PASS
  1: FAIL
  2: USAGE
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import sys
from typing import Any

VISION_PREFIXES = (
    "vision_tower.",
    "model.visual.",
    "model.vision_tower.",
    "embed_vision.",
    "model.embed_vision.",
    # Mistral 5 Nano: the tower, then the three parts that hand its pictures to the text model.
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)

EXPECTED_VISION_TENSORS_QWEN_LARGE = 333  # Qwen 9B / 27B / 35B-A3B / Flash-Next
EXPECTED_VISION_TENSORS_QWEN_4B = 297     # Qwen 4B
EXPECTED_VISION_TENSORS_INKLING_2_MINI = 422  # Inkling-2-Mini (model.visual.*)
EXPECTED_VISION_TENSORS_MISTRAL_5_NANO = 276

MEASURED_PLACEHOLDER_RE = re.compile(r"\{MEASURED_[A-Z0-9_]*\}")
GENERIC_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]*[a-z0-9]|[a-z0-9]")
EM_DASH = "\u2014"

SAFETENSORS_DTYPE_NBYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "F8_E8M0": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
    "C64": 8,
}

# Model types with live vision-tower serving wired in mtplx/vision/.
SERVED_VISION_MODEL_TYPE_PREFIXES: tuple[str, ...] = (
    "qwen3_5",
    "qwen3_vl",
    "qwen3_8",
    "qwen4",
    "prism_hadamard_qwen35",
    "gemma4",
    "inkling2_loop",
    "nemochonk",
)
NON_VISION_MODEL_TYPES: frozenset[str] = frozenset({"inkling_2_mini"})
_INKLING_VISION_REQUIRED_KEYS: tuple[str, ...] = (
    "adapter_merge_size",
    "native_patch_size",
    "temporal_patch_size",
)


def read_safetensors_header(path: pathlib.Path) -> tuple[int, int, dict[str, Any]]:
    """Return ``(header_size, file_size, header_dict)`` from a real shard."""
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"{path.name}: file smaller than 8-byte safetensors header length")
    with path.open("rb") as handle:
        raw_len = handle.read(8)
        header_size = int.from_bytes(raw_len, "little")
        if header_size <= 0 or 8 + header_size > file_size:
            raise ValueError(
                f"{path.name}: invalid header_size={header_size} for file_size={file_size}"
            )
        header_bytes = handle.read(header_size)
    header = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"{path.name}: header JSON must be an object")
    return header_size, file_size, header


def normalize_vision_key(key: str) -> str:
    if key.startswith("model.visual."):
        return "vision_tower." + key[len("model.visual."):]
    if key.startswith("model.vision_tower."):
        return "vision_tower." + key[len("model.vision_tower."):]
    if key.startswith("model.embed_vision."):
        return "embed_vision." + key[len("model.embed_vision."):]
    return key


def is_vision_key(key: str) -> bool:
    return key.startswith(VISION_PREFIXES)


def infer_expected_vision_count(
    config: dict[str, Any], pack_name: str
) -> tuple[int | None, str]:
    """Infer expected vision tensor count from config.json and pack name."""
    model_type = str(config.get("model_type") or "").strip().lower()
    vision_cfg = config.get("vision_config")
    v_type = (
        str(vision_cfg.get("model_type") or "").strip().lower()
        if isinstance(vision_cfg, dict)
        else ""
    )
    text_cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    name_lower = pack_name.lower()

    if model_type in NON_VISION_MODEL_TYPES:
        return None, f"{model_type} (non-vision model_type)"

    if model_type == "nemochonk":
        return EXPECTED_VISION_TENSORS_MISTRAL_5_NANO, "mistral_5_nano (276 vision tensors)"

    if "inkling" in model_type or "inkling" in v_type or "inkling" in name_lower:
        return (
            EXPECTED_VISION_TENSORS_INKLING_2_MINI,
            "inkling2_mini (422 vision tensors; verify runtime image serving on real pack)",
        )

    is_qwen = (
        model_type.startswith("qwen")
        or v_type.startswith("qwen")
        or "qwen" in name_lower
        or "flash-next" in name_lower
    )
    if is_qwen:
        hidden = int(text_cfg.get("hidden_size") or 0)
        layers = int(text_cfg.get("num_hidden_layers") or 0)
        experts = int(text_cfg.get("num_experts") or 0)
        v_depth = int(vision_cfg.get("depth") or vision_cfg.get("num_hidden_layers") or 0) if isinstance(vision_cfg, dict) else 0
        if (
            re.search(r"(?:^|[-_])4b(?:$|[-_])", name_lower)
            or v_depth == 24
            or (experts == 0 and hidden == 2560 and layers in (32, 36))
        ):
            return EXPECTED_VISION_TENSORS_QWEN_4B, "qwen_4b (297 vision tensors)"
        return EXPECTED_VISION_TENSORS_QWEN_LARGE, "qwen_9b_27b_35b_flash_next (333 vision tensors)"

    return None, "generic_vision"


def scan_pack_vision_tensors(
    pack_dir: pathlib.Path,
) -> tuple[dict[str, tuple[str, str]], list[str]]:
    """Scan all real ``.safetensors`` shard headers under ``pack_dir``.

    Returns ``(vision_tensors_map, errors)`` where map values are ``(dtype, shard_name)``.
    """
    errors: list[str] = []
    vision_map: dict[str, tuple[str, str]] = {}
    shards = sorted(pack_dir.glob("*.safetensors"))
    if not shards:
        errors.append("no_safetensors_shards_found")
        return vision_map, errors

    shard_keys: dict[str, set[str]] = {}
    for shard in shards:
        try:
            header_size, file_size, header = read_safetensors_header(shard)
        except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            errors.append(f"invalid_safetensors_header:{exc}")
            continue
        payload_bytes = file_size - 8 - header_size
        keys_in_shard: set[str] = set()
        ranges_in_shard: list[tuple[int, int, str]] = []
        for key, info in header.items():
            if key == "__metadata__":
                continue
            keys_in_shard.add(key)
            if not isinstance(info, dict):
                errors.append(f"{shard.name}: malformed entry for {key}")
                continue
            offsets = info.get("data_offsets")
            raw_dtype = info.get("dtype")
            dtype = str(raw_dtype or "").upper()
            shape = info.get("shape")
            offsets_ok = (
                isinstance(offsets, list)
                and len(offsets) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) for v in offsets)
                and offsets[0] >= 0
                and offsets[1] >= offsets[0]
                and offsets[1] <= payload_bytes
            )
            if not offsets_ok:
                errors.append(
                    f"{shard.name}: out-of-bounds data_offsets {offsets!r} for {key} (payload={payload_bytes})"
                )
            elif offsets[1] > offsets[0]:
                ranges_in_shard.append((offsets[0], offsets[1], key))
            dtype_nbytes = SAFETENSORS_DTYPE_NBYTES.get(dtype)
            if dtype_nbytes is None:
                errors.append(f"{shard.name}: unknown dtype {raw_dtype!r} for {key}")
            shape_ok = (
                isinstance(shape, list)
                and all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape)
            )
            if not shape_ok:
                errors.append(f"{shard.name}: malformed shape {shape!r} for {key}")
            if offsets_ok and dtype_nbytes is not None and shape_ok:
                span = offsets[1] - offsets[0]
                expected_nbytes = math.prod(shape) * dtype_nbytes
                if span == 0:
                    errors.append(
                        f"{shard.name}: empty 0-byte payload tensor for {key} "
                        f"(shape={shape}, dtype={dtype})"
                    )
                elif span != expected_nbytes:
                    errors.append(
                        f"{shard.name}: data_offsets span {span} != expected {expected_nbytes} "
                        f"(shape={shape}, dtype={dtype}) for {key}"
                    )
            if is_vision_key(key):
                if key in vision_map:
                    errors.append(f"duplicate_vision_tensor:{key}")
                vision_map[key] = (dtype, shard.name)
        ranges_in_shard.sort(key=lambda item: (item[0], item[1], item[2]))
        prev_start, prev_end, prev_key = -1, -1, ""
        for start, end, key in ranges_in_shard:
            if prev_end > start:
                errors.append(
                    f"{shard.name}: overlapping data_offsets between "
                    f"{prev_key} [{prev_start}, {prev_end}) and {key} [{start}, {end})"
                )
            if end > prev_end:
                prev_start, prev_end, prev_key = start, end, key
        shard_keys[shard.name] = keys_in_shard

    index_path = pack_dir / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"invalid_index_json:{exc}")
        else:
            weight_map = index_data.get("weight_map")
            if isinstance(weight_map, dict):
                for key, shard_name in weight_map.items():
                    if not is_vision_key(key):
                        continue
                    if shard_name not in shard_keys:
                        errors.append(f"index_references_missing_shard:{key}->{shard_name}")
                    elif key not in shard_keys[shard_name]:
                        errors.append(f"index_tensor_missing_in_real_header:{key}->{shard_name}")
                for key, (_, shard_name) in vision_map.items():
                    if key not in weight_map:
                        errors.append(f"vision_tensor_missing_from_index:{key} ({shard_name})")

    return vision_map, errors


def resolve_serving_vision_capability(
    pack_dir: pathlib.Path,
    config: dict[str, Any],
    *,
    has_vision_cfg: bool,
    vision_map: dict[str, tuple[str, str]],
) -> tuple[bool, str]:
    """Return ``(capable, reason)`` matching MTPLX's real vision serving capability."""
    model_type = str(config.get("model_type") or "").strip().lower()
    vision_cfg = config.get("vision_config") if isinstance(config.get("vision_config"), dict) else {}
    v_type = str(vision_cfg.get("model_type") or "").strip().lower()

    if model_type in NON_VISION_MODEL_TYPES:
        return False, f"non_vision_model_type:{model_type}"
    if not has_vision_cfg:
        return False, "missing_vision_config"
    if not vision_map:
        return False, "no_vision_tensors"

    is_gemma4 = model_type == "gemma4" or v_type == "gemma4_vision"
    family_served = is_gemma4 or any(
        model_type.startswith(prefix) for prefix in SERVED_VISION_MODEL_TYPE_PREFIXES
    )
    if not family_served:
        return False, f"unsupported_vision_model_type:{model_type or 'unknown'}"

    if model_type == "inkling2_loop":
        text_cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
        missing_keys = [k for k in _INKLING_VISION_REQUIRED_KEYS if k not in vision_cfg]
        if "hidden_size" not in text_cfg:
            missing_keys.append("text_config.hidden_size")
        if missing_keys:
            return False, f"incomplete_inkling_vision_config:{','.join(missing_keys)}"

    if is_gemma4:
        has_tower = any(
            k.startswith(("vision_tower.", "model.vision_tower.")) for k in vision_map
        )
        has_embed = any(
            k.startswith(("embed_vision.", "model.embed_vision.")) for k in vision_map
        )
        if not (has_tower and has_embed):
            return False, "incomplete_gemma4_vision_prefixes"

    try:
        from mtplx.model_catalog import catalog_model_matching

        cat = catalog_model_matching(pack_dir.name)
        if cat is not None and not cat.vision_required and not is_gemma4:
            return False, f"catalog_non_vision:{cat.id}"
    except Exception:
        pass

    try:
        from mtplx.vision import vision_spec_for_model_dir

        if vision_spec_for_model_dir(pack_dir) is None:
            return False, "vision_spec_unavailable"
    except ImportError:
        pass
    except Exception as exc:
        return False, f"vision_spec_error:{type(exc).__name__}"

    return True, "served"


def _extract_frontmatter(readme_text: str) -> str | None:
    lines = readme_text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            return "\n".join(lines[1:idx])
    return None


def _load_lines(path: pathlib.Path) -> list[str]:
    out: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            out.append(line)
    return out


def check_text_hygiene(
    text: str,
    *,
    banned_terms: list[str],
    banned_regexes: list[str],
    banned_sha256: set[str],
) -> list[str]:
    errors: list[str] = []
    for m in MEASURED_PLACEHOLDER_RE.finditer(text):
        errors.append(f"unfilled_placeholder:{m.group(0)}")
    em_lines = [i for i, line in enumerate(text.splitlines(), 1) if EM_DASH in line]
    if em_lines:
        sample = ",".join(str(n) for n in em_lines[:10])
        errors.append(f"em_dash_u2014_forbidden:lines[{sample}] (total={len(em_lines)})")
    for term in banned_terms:
        rx = re.compile(rf"(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_])", re.IGNORECASE)
        if rx.search(text):
            errors.append(f"banned_term_match:sha256={hashlib.sha256(term.lower().encode()).hexdigest()[:12]}")
    for pat in banned_regexes:
        rx = re.compile(pat, re.IGNORECASE)
        if rx.search(text):
            errors.append(f"banned_regex_match:{pat}")
    if banned_sha256:
        seen: set[str] = set()
        for tok in GENERIC_TOKEN_RE.findall(text.lower()):
            digest = hashlib.sha256(tok.encode("utf-8")).hexdigest()
            if digest in banned_sha256 and digest not in seen:
                seen.add(digest)
                errors.append(f"banned_token_hash_match:{digest[:12]}")
    return errors


def lint_pack(
    pack_dir: pathlib.Path,
    *,
    fp16_sibling: bool | None = None,
    expected_vision_tensors: int | None = None,
    upstream_dir: pathlib.Path | None = None,
    text_only_allowed: bool = False,
    skip_readme: bool = False,
    banned_terms: list[str] | None = None,
    banned_regexes: list[str] | None = None,
    banned_sha256: set[str] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    notes: list[str] = []
    details: dict[str, Any] = {"pack_dir": str(pack_dir)}

    cfg_path = pack_dir / "config.json"
    if not cfg_path.is_file():
        return {
            "passed": False,
            "errors": ["missing_config_json"],
            "notes": notes,
            "details": details,
        }

    try:
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "passed": False,
            "errors": [f"invalid_config_json:{exc}"],
            "notes": notes,
            "details": details,
        }

    has_vision_cfg = isinstance(config.get("vision_config"), dict) and bool(config["vision_config"])
    details["model_type"] = config.get("model_type")
    details["has_vision_config"] = has_vision_cfg

    is_fp16 = (
        fp16_sibling
        if fp16_sibling is not None
        else ("fp16" in pack_dir.name.lower() or "f16" in pack_dir.name.lower().split("-"))
    )
    allowed_dtypes = {"F16"} if is_fp16 else {"BF16"}
    details["fp16_sibling"] = is_fp16
    details["allowed_vision_dtypes"] = sorted(allowed_dtypes)

    vision_map, shard_errors = scan_pack_vision_tensors(pack_dir)
    errors.extend(shard_errors)
    details["vision_tensor_count"] = len(vision_map)
    details["vision_dtypes_found"] = sorted({dt for dt, _ in vision_map.values()})

    inferred_count, family_note = infer_expected_vision_count(config, pack_dir.name)
    target_count = expected_vision_tensors if expected_vision_tensors is not None else inferred_count
    expect_vision = has_vision_cfg or not text_only_allowed

    if expect_vision:
        if not has_vision_cfg:
            errors.append("missing_vision_config_in_config_json")
        if family_note:
            notes.append(family_note)
        if target_count is not None:
            details["expected_vision_tensor_count"] = target_count
            if len(vision_map) != target_count:
                errors.append(
                    f"vision_tensor_count_mismatch: found {len(vision_map)}, expected {target_count}"
                )
        elif len(vision_map) == 0:
            errors.append("no_vision_tensors_found_in_safetensors_headers")

        bad_dtype = [
            f"{k}:{dt}" for k, (dt, _) in sorted(vision_map.items()) if dt not in allowed_dtypes
        ]
        if bad_dtype:
            sample = ", ".join(bad_dtype[:5])
            errors.append(
                f"unexpected_vision_tensor_dtype (expected {sorted(allowed_dtypes)}): "
                f"{sample} (total={len(bad_dtype)})"
            )
    else:
        if len(vision_map) > 0:
            notes.append(f"text_only_allowed_set_but_found_{len(vision_map)}_vision_tensors")

    if upstream_dir is not None:
        up_map, up_errs = scan_pack_vision_tensors(upstream_dir)
        if up_errs:
            errors.extend(f"upstream:{e}" for e in up_errs)
        else:
            up_norm = {normalize_vision_key(k) for k in up_map}
            cand_norm = {normalize_vision_key(k) for k in vision_map}
            missing = sorted(up_norm - cand_norm)
            extra = sorted(cand_norm - up_norm)
            if missing:
                errors.append(
                    f"missing_upstream_vision_keys: {len(missing)} (e.g. {missing[:3]})"
                )
            if extra:
                notes.append(f"extra_vision_keys_vs_upstream: {len(extra)}")

    serving_capable, serving_reason = resolve_serving_vision_capability(
        pack_dir, config, has_vision_cfg=has_vision_cfg, vision_map=vision_map
    )
    details["serving_vision_capable"] = serving_capable
    details["serving_vision_reason"] = serving_reason

    runtime_meta_path = pack_dir / "mtplx_runtime.json"
    if runtime_meta_path.is_file():
        try:
            rt_meta = json.loads(runtime_meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"invalid_mtplx_runtime_json:{exc}")
        else:
            if isinstance(rt_meta, dict) and "supports_vision" in rt_meta:
                raw_sv = rt_meta["supports_vision"]
                if not isinstance(raw_sv, bool):
                    errors.append(f"invalid_supports_vision_type:{type(raw_sv).__name__}")
                elif raw_sv and not serving_capable:
                    if len(vision_map) == 0:
                        errors.append("supports_vision_true_without_vision_tensors")
                    else:
                        errors.append(
                            f"supports_vision_true_for_non_vision_serving_model:{serving_reason}"
                        )
                elif not raw_sv and serving_capable:
                    errors.append("supports_vision_false_despite_vision_tower")

    if not skip_readme:
        readme_path = pack_dir / "README.md"
        if not readme_path.is_file():
            errors.append("missing_readme_md")
        else:
            readme_text = readme_path.read_text(encoding="utf-8")
            fm = _extract_frontmatter(readme_text)
            if expect_vision:
                if fm is None:
                    errors.append("readme_missing_yaml_frontmatter")
                elif not re.search(
                    r"(?m)^\s*pipeline_tag\s*:\s*['\"]?image-text-to-text['\"]?\s*$", fm
                ):
                    errors.append("readme_missing_pipeline_tag_image_text_to_text")
            errors.extend(
                check_text_hygiene(
                    readme_text,
                    banned_terms=banned_terms or [],
                    banned_regexes=banned_regexes or [],
                    banned_sha256=banned_sha256 or set(),
                )
            )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "notes": notes,
        "details": details,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Lint an MTPLX Hugging Face model pack for vision completeness and card hygiene."
    )
    parser.add_argument("pack_dir", help="Path to local Hugging Face model pack directory.")
    parser.add_argument("--upstream-dir", default=None, help="Optional upstream checkpoint dir to cross-check vision keys.")
    parser.add_argument("--expected-vision-tensors", type=int, default=None, help="Explicit expected vision tensor count (e.g. 333, 297, 422).")
    parser.add_argument("--fp16-sibling", action="store_true", default=None, help="Require F16 vision tensors instead of BF16.")
    parser.add_argument("--bf16", dest="fp16_sibling", action="store_false", help="Require BF16 vision tensors regardless of directory name.")
    parser.add_argument("--text-only-allowed", action="store_true", help="Allow packs without a vision tower.")
    parser.add_argument("--skip-readme", action="store_true", help="Skip README.md model-card validation.")
    parser.add_argument(
        "--banned-terms-file",
        default=os.environ.get("MTPLX_LINT_BANNED_TERMS_FILE"),
        help="Optional private newline-delimited term list for hygiene scanning.",
    )
    parser.add_argument(
        "--banned-hashes-file",
        default=os.environ.get("MTPLX_LINT_BANNED_HASHES_FILE"),
        help="Optional newline-delimited SHA-256 hex digest list of lowercased banned tokens.",
    )
    parser.add_argument(
        "--banned-regex",
        action="append",
        default=[],
        help="Optional regex pattern banned from README.md (repeatable).",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    pack_dir = pathlib.Path(args.pack_dir)
    if not pack_dir.is_dir():
        print(f"usage error: pack_dir is not a directory: {pack_dir}", file=sys.stderr)
        return 2

    upstream_dir = pathlib.Path(args.upstream_dir) if args.upstream_dir else None
    if upstream_dir is not None and not upstream_dir.is_dir():
        print(f"usage error: upstream_dir is not a directory: {upstream_dir}", file=sys.stderr)
        return 2

    try:
        terms = _load_lines(pathlib.Path(args.banned_terms_file)) if args.banned_terms_file else []
        hashes = (
            {h.lower() for h in _load_lines(pathlib.Path(args.banned_hashes_file))}
            if args.banned_hashes_file
            else set()
        )
    except OSError as exc:
        print(f"usage error: failed reading hygiene file: {exc}", file=sys.stderr)
        return 2

    result = lint_pack(
        pack_dir,
        fp16_sibling=args.fp16_sibling,
        expected_vision_tensors=args.expected_vision_tensors,
        upstream_dir=upstream_dir,
        text_only_allowed=args.text_only_allowed,
        skip_readme=args.skip_readme,
        banned_terms=terms,
        banned_regexes=args.banned_regex,
        banned_sha256=hashes,
    )

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        badge = "PASS" if result["passed"] else "FAIL"
        print(
            f"[{badge}] {pack_dir.name}: "
            f"vision_tensors={result['details'].get('vision_tensor_count')} "
            f"dtypes={result['details'].get('vision_dtypes_found')}"
        )
        for note in result["notes"]:
            print(f"  note: {note}")
        for err in result["errors"]:
            print(f"  - {err}")

    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
