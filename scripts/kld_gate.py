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


def _to_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _compute_from_npz(ref_npz: pathlib.Path, cand_npz: pathlib.Path) -> dict[str, Any]:
    import numpy as np

    r_data = np.load(ref_npz)
    c_data = np.load(cand_npz)
    r_key = "logits" if "logits" in r_data else r_data.files[0]
    c_key = "logits" if "logits" in c_data else c_data.files[0]
    ref_logits = np.asarray(r_data[r_key], dtype=np.float32)
    cand_logits = np.asarray(c_data[c_key], dtype=np.float32)
    if ref_logits.shape != cand_logits.shape:
        raise ValueError(f"logit shape mismatch: {ref_logits.shape} vs {cand_logits.shape}")
    if ref_logits.ndim < 2:
        raise ValueError(f"expected at least 2D logits [..., vocab], got {ref_logits.shape}")

    non_finite = int((~np.isfinite(ref_logits)).sum() + (~np.isfinite(cand_logits)).sum())
    if non_finite > 0:
        return {
            "mean_kl": float("nan"),
            "top1_match_pct": float("nan"),
            "non_finite_count": non_finite,
            "tokens_evaluated": int(ref_logits.size // ref_logits.shape[-1]),
        }

    ref_2d = ref_logits.reshape(-1, ref_logits.shape[-1])
    cand_2d = cand_logits.reshape(-1, cand_logits.shape[-1])
    ref_shift = ref_2d - np.max(ref_2d, axis=-1, keepdims=True)
    cand_shift = cand_2d - np.max(cand_2d, axis=-1, keepdims=True)
    ref_log_p = ref_shift - np.log(np.sum(np.exp(ref_shift), axis=-1, keepdims=True))
    cand_log_q = cand_shift - np.log(np.sum(np.exp(cand_shift), axis=-1, keepdims=True))
    ref_p = np.exp(ref_log_p)
    kl_per_tok = np.sum(ref_p * (ref_log_p - cand_log_q), axis=-1)
    top1_match = float(np.mean(np.argmax(ref_2d, axis=-1) == np.argmax(cand_2d, axis=-1)) * 100.0)
    return {
        "mean_kl": float(np.mean(kl_per_tok)),
        "top1_match_pct": top1_match,
        "non_finite_count": 0,
        "tokens_evaluated": int(ref_2d.shape[0]),
    }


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
) -> dict[str, Any]:
    failures: list[str] = []
    checks: dict[str, Any] = {}

    if require_distinct_paths:
        if not ref_path or not cand_path:
            failures.append("missing_ref_or_cand_path")
        else:
            ref_real = os.path.realpath(ref_path)
            cand_real = os.path.realpath(cand_path)
            checks["ref_realpath"] = ref_real
            checks["cand_realpath"] = cand_real
            try:
                assert ref_real != cand_real, (
                    f"self-KL rejected: ref and cand resolve to the same path ({ref_real})"
                )
            except AssertionError as exc:
                failures.append(str(exc))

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

    if min_tokens > 0:
        if tokens_evaluated is not None:
            try:
                tok_int = int(tokens_evaluated)
            except (TypeError, ValueError):
                failures.append(f"invalid_tokens_evaluated:{tokens_evaluated!r}")
            else:
                checks["tokens_evaluated"] = tok_int
                checks["min_tokens"] = min_tokens
                if tok_int < min_tokens:
                    failures.append(
                        f"insufficient_tokens: {tok_int} < {min_tokens}"
                    )

    return {
        "passed": len(failures) == 0,
        "exactness_class": exactness_class.upper(),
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
    parser.add_argument("--logits-ref", help="Optional float32/16 reference logits .npz.")
    parser.add_argument("--logits-cand", help="Optional float32/16 candidate logits .npz.")
    parser.add_argument("--mean-kl", type=float, default=None, help="Mean KL in nats.")
    parser.add_argument("--cumulative-kl", type=float, default=None, help="Cumulative KL in nats.")
    parser.add_argument("--top1-match-pct", type=float, default=None, help="Top-1 agreement %% (0..100).")
    parser.add_argument("--non-finite", type=int, default=None, help="Count of non-finite logits.")
    parser.add_argument("--tokens", type=int, default=None, help="Total evaluated token count.")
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
        help=f"Minimum evaluated tokens when token count is present (default: {DEFAULT_MIN_TOKENS}).",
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

    if args.logits_ref or args.logits_cand:
        if not (args.logits_ref and args.logits_cand):
            print("usage error: pass both --logits-ref and --logits-cand", file=sys.stderr)
            return 2
        try:
            computed = _compute_from_npz(pathlib.Path(args.logits_ref), pathlib.Path(args.logits_cand))
        except Exception as exc:
            print(f"usage error: failed computing KL from .npz: {exc}", file=sys.stderr)
            return 2
        data.update(computed)
        data.setdefault("ref_path", args.logits_ref)
        data.setdefault("cand_path", args.logits_cand)

    ref_path = args.ref if args.ref is not None else (data.get("ref_path") or data.get("ref"))
    cand_path = args.cand if args.cand is not None else (data.get("cand_path") or data.get("cand"))
    mean_kl = args.mean_kl if args.mean_kl is not None else data.get("mean_kl")
    top1 = args.top1_match_pct if args.top1_match_pct is not None else data.get("top1_match_pct")
    non_finite = args.non_finite if args.non_finite is not None else data.get("non_finite_count", data.get("non_finite"))
    tokens = args.tokens if args.tokens is not None else data.get("tokens_evaluated", data.get("tokens"))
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
