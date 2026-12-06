#!/usr/bin/env python3
"""Class-C exactness and anti-self-KL verification gate.

Guards against:
- Circular self-KL (``os.path.realpath(ref) == os.path.realpath(cand)``).
- Mismatched prompt salts / prompt hashes across reference and candidate runs.
- Non-finite logits (``NaN`` / ``Inf`` count > 0).
- Class-C drift above ``mean_kl <= 0.002`` nats or ``top1_match_pct < 98.5%``
  (plus cumulative merged-head cap ``<= 0.003`` nats when reported).
- Undersampled KLD proofs (default floor ``>= 8192`` tokens).

Exit codes:
  0: PASS
  1: FAIL (exactness or integrity violation)
  2: USAGE (missing/malformed input)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
from typing import Any

CLASS_C_MAX_MEAN_KL = 0.002
CLASS_C_MIN_TOP1_PCT = 98.5
CLASS_C_MAX_CUMULATIVE_KL = 0.003
DEFAULT_MIN_TOKENS = 8192
DEFAULT_CHUNK_TOKENS = 256


def _to_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _open_logits_array(path: pathlib.Path) -> tuple[Any, Any]:
    """Return ``(handle_to_close_or_none, raw_array)`` from a ``.npy`` or ``.npz`` file.

    ``.npy`` files are memory-mapped (``mmap_mode="r"``) for low-RAM chunked reads.
    ``.npz`` archives are loaded eagerly by NumPy; prefer ``.npy`` for large dumps.
    """
    import numpy as np

    if path.suffix.lower() == ".npy":
        return None, np.load(path, mmap_mode="r")
    handle = np.load(path)
    if hasattr(handle, "files"):
        if not handle.files:
            handle.close()
            raise ValueError(f"empty .npz archive: {path}")
        key = "logits" if "logits" in handle else handle.files[0]
        return handle, handle[key]
    return None, handle


def _compute_from_npz(
    ref_npz: pathlib.Path,
    cand_npz: pathlib.Path,
    *,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
) -> dict[str, Any]:
    import numpy as np

    step = max(1, int(chunk_tokens))
    r_handle = c_handle = None
    try:
        r_handle, ref_raw = _open_logits_array(ref_npz)
        c_handle, cand_raw = _open_logits_array(cand_npz)
        if ref_raw.shape != cand_raw.shape:
            raise ValueError(f"logit shape mismatch: {ref_raw.shape} vs {cand_raw.shape}")
        if ref_raw.ndim < 2:
            raise ValueError(f"expected at least 2D logits [..., vocab], got {ref_raw.shape}")

        vocab = int(ref_raw.shape[-1])
        ref_2d = ref_raw.reshape(-1, vocab)
        cand_2d = cand_raw.reshape(-1, vocab)
        total_tokens = int(ref_2d.shape[0])
        ref_dtype = str(ref_raw.dtype)
        cand_dtype = str(cand_raw.dtype)
        bytes_identical = ref_raw.dtype == cand_raw.dtype and ref_raw.shape == cand_raw.shape

        if total_tokens == 0:
            return {
                "mean_kl": float("nan"),
                "top1_match_pct": float("nan"),
                "non_finite_count": 0,
                "tokens_evaluated": 0,
                "exact_bytes_match": bool(bytes_identical),
                "ref_dtype": ref_dtype,
                "cand_dtype": cand_dtype,
                "ref_shape": list(ref_raw.shape),
                "cand_shape": list(cand_raw.shape),
            }

        non_finite = 0
        kl_sum = 0.0
        top1_matches = 0
        for start in range(0, total_tokens, step):
            end = min(start + step, total_tokens)
            r_raw_blk = ref_2d[start:end]
            c_raw_blk = cand_2d[start:end]
            if bytes_identical:
                r_u8 = np.ascontiguousarray(r_raw_blk).view(np.uint8)
                c_u8 = np.ascontiguousarray(c_raw_blk).view(np.uint8)
                if not np.array_equal(r_u8, c_u8):
                    bytes_identical = False

            r_blk = np.asarray(r_raw_blk, dtype=np.float32)
            c_blk = np.asarray(c_raw_blk, dtype=np.float32)
            nf_blk = int((~np.isfinite(r_blk)).sum() + (~np.isfinite(c_blk)).sum())
            non_finite += nf_blk
            if non_finite == 0:
                r_shift = r_blk - np.max(r_blk, axis=-1, keepdims=True)
                c_shift = c_blk - np.max(c_blk, axis=-1, keepdims=True)
                r_log_p = r_shift - np.log(np.sum(np.exp(r_shift), axis=-1, keepdims=True))
                c_log_q = c_shift - np.log(np.sum(np.exp(c_shift), axis=-1, keepdims=True))
                r_p = np.exp(r_log_p)
                kl_sum += float(np.sum(r_p * (r_log_p - c_log_q), dtype=np.float64))
                top1_matches += int(
                    np.sum(np.argmax(r_blk, axis=-1) == np.argmax(c_blk, axis=-1))
                )

        if non_finite > 0:
            return {
                "mean_kl": float("nan"),
                "top1_match_pct": float("nan"),
                "non_finite_count": non_finite,
                "tokens_evaluated": total_tokens,
                "exact_bytes_match": bool(bytes_identical),
                "ref_dtype": ref_dtype,
                "cand_dtype": cand_dtype,
                "ref_shape": list(ref_raw.shape),
                "cand_shape": list(cand_raw.shape),
            }
        return {
            "mean_kl": float(kl_sum / float(total_tokens)),
            "top1_match_pct": float((top1_matches * 100.0) / float(total_tokens)),
            "non_finite_count": 0,
            "tokens_evaluated": total_tokens,
            "exact_bytes_match": bool(bytes_identical),
            "ref_dtype": ref_dtype,
            "cand_dtype": cand_dtype,
            "ref_shape": list(ref_raw.shape),
            "cand_shape": list(cand_raw.shape),
        }
    finally:
        if r_handle is not None:
            r_handle.close()
        if c_handle is not None:
            c_handle.close()


def evaluate_gate(
    *,
    ref_path: str | None,
    cand_path: str | None,
    mean_kl: Any,
    top1_match_pct: Any,
    non_finite_count: Any,
    tokens_evaluated: Any = None,
    cumulative_kl: Any = None,
    prompt_sha_ref: str | None = None,
    prompt_sha_cand: str | None = None,
    exactness_class: str = "C",
    max_mean_kl: float = CLASS_C_MAX_MEAN_KL,
    min_top1_pct: float = CLASS_C_MIN_TOP1_PCT,
    max_cumulative_kl: float = CLASS_C_MAX_CUMULATIVE_KL,
    min_tokens: int = DEFAULT_MIN_TOKENS,
    require_top1: bool = True,
    require_distinct_paths: bool = True,
    logits_ref_path: str | None = None,
    logits_cand_path: str | None = None,
    exact_bytes_match: Any = None,
    ref_dtype: str | None = None,
    cand_dtype: str | None = None,
    ref_shape: list[int] | tuple[int, ...] | None = None,
    cand_shape: list[int] | tuple[int, ...] | None = None,
) -> dict[str, Any]:
    failures: list[str] = []
    checks: dict[str, Any] = {}
    cls_upper = exactness_class.upper()

    if require_distinct_paths:
        if not ref_path or not cand_path:
            failures.append("missing_ref_or_cand_path")
        else:
            ref_real = os.path.realpath(ref_path)
            cand_real = os.path.realpath(cand_path)
            checks["ref_realpath"] = ref_real
            checks["cand_realpath"] = cand_real
            if ref_real == cand_real:
                failures.append(
                    f"self-KL rejected: ref and cand resolve to the same path ({ref_real})"
                )
        if logits_ref_path is not None or logits_cand_path is not None:
            if not logits_ref_path or not logits_cand_path:
                failures.append("missing_logits_ref_or_cand_path")
            else:
                lref_real = os.path.realpath(logits_ref_path)
                lcand_real = os.path.realpath(logits_cand_path)
                checks["logits_ref_realpath"] = lref_real
                checks["logits_cand_realpath"] = lcand_real
                if lref_real == lcand_real:
                    failures.append(
                        "self-KL rejected: logits_ref and logits_cand resolve to the same path "
                        f"({lref_real})"
                    )

    if prompt_sha_ref is not None or prompt_sha_cand is not None:
        checks["prompt_sha256_ref"] = prompt_sha_ref
        checks["prompt_sha256_cand"] = prompt_sha_cand
        if not prompt_sha_ref or not prompt_sha_cand or prompt_sha_ref != prompt_sha_cand:
            failures.append(
                f"prompt_hash_mismatch: ref={prompt_sha_ref!r} cand={prompt_sha_cand!r}"
            )

    nf_int: int | None = None
    if non_finite_count is None:
        failures.append("missing_non_finite_count")
    elif isinstance(non_finite_count, bool):
        failures.append("invalid_non_finite_count_bool")
    else:
        try:
            nf_int = int(non_finite_count)
        except (TypeError, ValueError):
            failures.append(f"invalid_non_finite_count:{non_finite_count!r}")
        else:
            checks["non_finite_count"] = nf_int
            if nf_int < 0:
                failures.append(f"negative_non_finite_count:{nf_int}")
            elif nf_int > 0:
                failures.append(f"non_finite_logits_detected:{nf_int}")

    kl_val = _to_finite_float(mean_kl)
    checks["mean_kl"] = kl_val
    if kl_val is None:
        failures.append(f"non_finite_or_missing_mean_kl:{mean_kl!r}")
    else:
        if kl_val < -1e-6:
            failures.append(f"negative_mean_kl:{kl_val:.6f}")
        kl_cap = 0.0 if exactness_class.upper() == "A" else max_mean_kl
        checks["max_mean_kl"] = kl_cap
        if kl_val > kl_cap:
            failures.append(
                f"mean_kl_exceeds_class_{exactness_class.upper()}_cap: {kl_val:.6f} > {kl_cap:.6f} nats"
            )

    if require_top1:
        top1_val = _to_finite_float(top1_match_pct)
        checks["top1_match_pct"] = top1_val
        top1_floor = 100.0 if exactness_class.upper() == "A" else min_top1_pct
        checks["min_top1_pct"] = top1_floor
        if top1_val is None:
            failures.append(f"non_finite_or_missing_top1_match_pct:{top1_match_pct!r}")
        elif top1_val < top1_floor:
            failures.append(
                f"top1_match_below_cap: {top1_val:.3f}% < {top1_floor:.3f}%"
            )

    if cumulative_kl is not None:
        cum_val = _to_finite_float(cumulative_kl)
        checks["cumulative_kl"] = cum_val
        checks["max_cumulative_kl"] = max_cumulative_kl
        if cum_val is None:
            failures.append(f"non_finite_cumulative_kl:{cumulative_kl!r}")
        elif cum_val > max_cumulative_kl:
            failures.append(
                f"cumulative_kl_exceeds_cap: {cum_val:.6f} > {max_cumulative_kl:.6f} nats"
            )

    if cls_upper == "A":
        checks["exact_bytes_match"] = exact_bytes_match
        if ref_dtype is not None or cand_dtype is not None:
            checks["ref_dtype"] = ref_dtype
            checks["cand_dtype"] = cand_dtype
            if ref_dtype != cand_dtype:
                failures.append(
                    f"class_a_dtype_mismatch: ref={ref_dtype!r} cand={cand_dtype!r}"
                )
        if ref_shape is not None or cand_shape is not None:
            r_sh = list(ref_shape) if ref_shape is not None else None
            c_sh = list(cand_shape) if cand_shape is not None else None
            checks["ref_shape"] = r_sh
            checks["cand_shape"] = c_sh
            if r_sh != c_sh:
                failures.append(f"class_a_shape_mismatch: ref={r_sh!r} cand={c_sh!r}")
        if exact_bytes_match is None:
            failures.append("class_a_missing_exact_bytes_match")
        elif exact_bytes_match is not True:
            failures.append("class_a_logit_bytes_mismatch")

    if min_tokens > 0:
        checks["min_tokens"] = min_tokens
        if tokens_evaluated is None:
            failures.append(f"missing_tokens_evaluated (min_tokens={min_tokens})")
        elif isinstance(tokens_evaluated, bool):
            failures.append("invalid_tokens_evaluated_bool")
        else:
            try:
                tok_int = int(tokens_evaluated)
            except (TypeError, ValueError):
                failures.append(f"invalid_tokens_evaluated:{tokens_evaluated!r}")
            else:
                checks["tokens_evaluated"] = tok_int
                if tok_int < min_tokens:
                    failures.append(
                        f"insufficient_tokens: {tok_int} < {min_tokens}"
                    )

    return {
        "passed": len(failures) == 0,
        "exactness_class": cls_upper,
        "checks": checks,
        "failures": failures,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Class-C KL exactness, non-finite logit count, and anti-self-KL."
    )
    parser.add_argument("--report", help="JSON report file containing KLD fields.")
    parser.add_argument("--ref", help="Reference model / checkpoint path.")
    parser.add_argument("--cand", help="Candidate model / checkpoint path.")
    parser.add_argument(
        "--logits-ref",
        help="Optional float32/16 reference logits .npy (mmap-streamed) or .npz (loaded eagerly).",
    )
    parser.add_argument(
        "--logits-cand",
        help="Optional float32/16 candidate logits .npy (mmap-streamed) or .npz (loaded eagerly).",
    )
    parser.add_argument("--mean-kl", type=float, default=None, help="Mean KL in nats.")
    parser.add_argument("--cumulative-kl", type=float, default=None, help="Cumulative KL in nats.")
    parser.add_argument("--top1-match-pct", type=float, default=None, help="Top-1 agreement %% (0..100).")
    parser.add_argument("--non-finite", type=int, default=None, help="Count of non-finite logits.")
    parser.add_argument(
        "--tokens",
        type=int,
        default=None,
        help="Total evaluated token count (ignored when --logits-ref/--logits-cand are supplied).",
    )
    parser.add_argument("--prompt-sha-ref", default=None, help="Reference prompt SHA-256.")
    parser.add_argument("--prompt-sha-cand", default=None, help="Candidate prompt SHA-256.")
    parser.add_argument(
        "--exactness-class",
        choices=("A", "C", "a", "c"),
        default="C",
        help="Exactness class to enforce (default: C).",
    )
    parser.add_argument(
        "--max-mean-kl",
        type=float,
        default=CLASS_C_MAX_MEAN_KL,
        help=f"Maximum allowed mean KL in nats (default: {CLASS_C_MAX_MEAN_KL}).",
    )
    parser.add_argument(
        "--min-top1-pct",
        type=float,
        default=CLASS_C_MIN_TOP1_PCT,
        help=f"Minimum allowed top-1 match %% (default: {CLASS_C_MIN_TOP1_PCT}).",
    )
    parser.add_argument(
        "--max-cumulative-kl",
        type=float,
        default=CLASS_C_MAX_CUMULATIVE_KL,
        help=f"Maximum allowed cumulative KL in nats (default: {CLASS_C_MAX_CUMULATIVE_KL}).",
    )
    parser.add_argument(
        "--min-tokens",
        type=int,
        default=DEFAULT_MIN_TOKENS,
        help=f"Minimum required evaluated tokens; 0 disables floor (default: {DEFAULT_MIN_TOKENS}).",
    )
    parser.add_argument(
        "--chunk-tokens",
        type=int,
        default=DEFAULT_CHUNK_TOKENS,
        help=f"Token block size for chunked .npz/.npy KL computation (default: {DEFAULT_CHUNK_TOKENS}).",
    )
    parser.add_argument(
        "--exact-bytes-match",
        action="store_true",
        default=None,
        help="Explicitly certify bit-identical logit bytes for direct Class-A checks (ignored when --logits-ref/--logits-cand are supplied).",
    )
    parser.add_argument(
        "--skip-top1",
        action="store_true",
        help="Do not require top1_match_pct (non-runtime weight reports only).",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON verdict.")
    args = parser.parse_args(argv)

    data: dict[str, Any] = {}
    if args.report:
        try:
            loaded = json.loads(pathlib.Path(args.report).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"usage error: could not read --report: {exc}", file=sys.stderr)
            return 2
        if not isinstance(loaded, dict):
            print("usage error: --report JSON must be an object", file=sys.stderr)
            return 2
        data.update(loaded)

    raw_logits_computed: dict[str, Any] | None = None
    if args.logits_ref or args.logits_cand:
        if not (args.logits_ref and args.logits_cand):
            print("usage error: pass both --logits-ref and --logits-cand", file=sys.stderr)
            return 2
        try:
            computed = _compute_from_npz(
                pathlib.Path(args.logits_ref),
                pathlib.Path(args.logits_cand),
                chunk_tokens=args.chunk_tokens,
            )
        except Exception as exc:
            print(f"usage error: failed computing KL from logits files: {exc}", file=sys.stderr)
            return 2
        raw_logits_computed = computed
        data.update(computed)
        data.setdefault("ref_path", args.logits_ref)
        data.setdefault("cand_path", args.logits_cand)
        data["logits_ref_path"] = args.logits_ref
        data["logits_cand_path"] = args.logits_cand

    ref_path = args.ref if args.ref is not None else (data.get("ref_path") or data.get("ref"))
    cand_path = args.cand if args.cand is not None else (data.get("cand_path") or data.get("cand"))
    logits_ref_path = (
        args.logits_ref
        if args.logits_ref is not None
        else (data.get("logits_ref_path") or data.get("logits_ref"))
    )
    logits_cand_path = (
        args.logits_cand
        if args.logits_cand is not None
        else (data.get("logits_cand_path") or data.get("logits_cand"))
    )
    if raw_logits_computed is not None:
        # Raw logit files are authoritative: never let CLI flags override byte
        # verification, computed KL/top1/non-finite counts, or actual row count.
        mean_kl = raw_logits_computed["mean_kl"]
        top1 = raw_logits_computed["top1_match_pct"]
        non_finite = raw_logits_computed["non_finite_count"]
        tokens = raw_logits_computed["tokens_evaluated"]
        exact_bytes_match = raw_logits_computed["exact_bytes_match"]
    else:
        mean_kl = args.mean_kl if args.mean_kl is not None else data.get("mean_kl")
        top1 = args.top1_match_pct if args.top1_match_pct is not None else data.get("top1_match_pct")
        non_finite = args.non_finite if args.non_finite is not None else data.get("non_finite_count", data.get("non_finite"))
        tokens = args.tokens if args.tokens is not None else data.get("tokens_evaluated", data.get("tokens"))
        exact_bytes_match = (
            args.exact_bytes_match
            if args.exact_bytes_match is not None
            else data.get("exact_bytes_match")
        )
    cum_kl = args.cumulative_kl if args.cumulative_kl is not None else data.get("cumulative_kl")
    sha_ref = args.prompt_sha_ref if args.prompt_sha_ref is not None else data.get("prompt_sha256_ref")
    sha_cand = args.prompt_sha_cand if args.prompt_sha_cand is not None else data.get("prompt_sha256_cand")

    if not args.report and not args.logits_ref and mean_kl is None and ref_path is None:
        parser.print_usage(sys.stderr)
        print("usage error: supply --report, --logits-ref/--logits-cand, or direct metric flags", file=sys.stderr)
        return 2

    verdict = evaluate_gate(
        ref_path=ref_path,
        cand_path=cand_path,
        mean_kl=mean_kl,
        top1_match_pct=top1,
        non_finite_count=non_finite,
        tokens_evaluated=tokens,
        cumulative_kl=cum_kl,
        prompt_sha_ref=sha_ref,
        prompt_sha_cand=sha_cand,
        exactness_class=args.exactness_class,
        max_mean_kl=args.max_mean_kl,
        min_top1_pct=args.min_top1_pct,
        max_cumulative_kl=args.max_cumulative_kl,
        min_tokens=args.min_tokens,
        require_top1=not args.skip_top1,
        logits_ref_path=logits_ref_path,
        logits_cand_path=logits_cand_path,
        exact_bytes_match=exact_bytes_match,
        ref_dtype=data.get("ref_dtype"),
        cand_dtype=data.get("cand_dtype"),
        ref_shape=data.get("ref_shape"),
        cand_shape=data.get("cand_shape"),
    )

    if args.json:
        print(json.dumps(verdict, indent=2, sort_keys=True))
    else:
        status = "PASS" if verdict["passed"] else "FAIL"
        kl_s = verdict["checks"].get("mean_kl")
        top1_s = verdict["checks"].get("top1_match_pct")
        nf_s = verdict["checks"].get("non_finite_count")
        print(
            f"[{status}] Class-{verdict['exactness_class']} KLD gate: "
            f"mean_kl={kl_s} top1={top1_s}% non_finite={nf_s}"
        )
        for fail in verdict["failures"]:
            print(f"  - {fail}")

    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
