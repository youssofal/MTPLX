#!/usr/bin/env python3
"""Generate the published models manifest (site payload models.json).

The manifest is the bless-list `mtplx models --check` and the app consult:
for each official pack it pins the exact HF commit users should update
into, the minimum engine version that can load it, and a one-line note
shown next to the update button. Run AFTER the pack uploads so the pinned
revisions are the post-upload commits. Before the two 2.12.0 uploads, repeat
``--not-yet-published REPO`` for each unavailable new repo. Every other lookup
failure is an error; an unresolved marked repo is recorded separately, never
published with a fabricated revision. audit_catalog_sizes.py uses the same flag.

Usage:
  .venv/bin/python scripts/gen_models_manifest.py \
      --out site/releases/models.json \
      --note-38 "Quantized MTP draft head: smaller download, faster decode."
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Every repo the manifest blesses, with the engine floor that can load it.
# The Qwen 3.8 packs carry prequantized MTP heads (loader >= 2.0.1) and need
# the 3.8 family support that landed in 2.7.0.
BLESSED = {
    # Mistral 5 Nano (nemochonk): the first engine that knows the family.
    "Youssofal/Mistral-5-Nano-MTPLX-Bare-Speed": "3.2.0",
    "Youssofal/Mistral-5-Nano-MTPLX-Optimized-Speed": "3.2.0",
    "Youssofal/Mistral-5-Nano-MTPLX-Optimized-Quality": "3.2.0",
    "Youssofal/Mistral-5-Nano-MTPLX-Bare-Speed-FP16": "3.2.0",
    "Youssofal/Mistral-5-Nano-MTPLX-Optimized-Speed-FP16": "3.2.0",
    "Youssofal/Mistral-5-Nano-MTPLX-Optimized-Quality-FP16": "3.2.0",
    "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed": "2.13.0",
    "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed": "2.13.0",
    "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality": "2.13.0",
    "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed-FP16": "2.13.0",
    "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed-FP16": "2.13.0",
    "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality-FP16": "2.13.0",
    "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Quality": "2.12.0",
    "Youssofal/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed": "2.12.0",
    # MiMo V2.6 Qwen 9B joined the catalog in 2.12.0, the engine that keys the
    # MiMo family on the checkpoint's architecture instead of its folder name.
    "Youssofal/MiMo-V2.6-Qwen-9B-MTPLX-Optimized-Speed": "2.12.0",
    # Flash-Next (qwen4_exp) needs the family backend + streamed n-gram
    # accounting that ship in 2.10.0.
    "Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed": "2.10.0",
    "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed": "2.10.0",
    "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed": "2.7.0",
    "Youssofal/Qwen3.8-27B-MTPLX-Bare-Speed": "2.7.0",
    "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality": "2.7.0",
    "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed-FP16": "2.7.0",
    "Youssofal/Qwen3.8-27B-MTPLX-Bare-Speed-FP16": "2.7.0",
    "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality-FP16": "2.7.0",
    "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed": "2.0.1",
    "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed-V2": "2.5.1",
    "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Quality": "2.0.1",
    "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed-FP16": "2.0.1",
    "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Quality-FP16": "2.0.1",
    "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed": "2.0.1",
    "Youssofal/Qwen3.5-9B-MTPLX-Optimized-Speed": "1.0.0",
    "Youssofal/Qwen3.5-9B-MTPLX-Optimized-Speed-FP16": "1.0.0",
    "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2": "3.0.1",
    "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16": "3.0.1",
    "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed": "1.0.0",
    "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Quality": "1.0.0",
    # Gemma's target image encoder requires the 3.0 image loader.
    "Youssofal/Gemma4-MTPLX-Optimized-Speed": "3.0.0",
}

QWEN38_NOTE_DEFAULT = (
    "Quantized MTP draft head: smaller download, same answers, faster decode."
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--note-38", default=QWEN38_NOTE_DEFAULT)
    from scripts.model_release_policy import NOT_YET_PUBLISHED_REPOS, add_not_yet_published_argument
    from mtplx.model_catalog import catalog_model_matching

    add_not_yet_published_argument(ap)
    args = ap.parse_args()

    from huggingface_hub import HfApi

    api = HfApi()
    models: dict[str, dict] = {}
    pending: list[str] = []
    errors: list[str] = []
    for repo, min_engine in BLESSED.items():
        try:
            info = api.model_info(repo_id=repo)
        except Exception as exc:
            if repo in args.not_yet_published:
                pending.append(repo)
                print(f"NOT YET PUBLISHED {repo}: {exc}", file=sys.stderr)
            else:
                errors.append(repo)
                print(f"ERROR {repo}: {exc}", file=sys.stderr)
            continue
        if not info.sha:
            errors.append(repo)
            print(f"ERROR {repo}: missing revision", file=sys.stderr)
            continue
        entry: dict = {
            "revision": info.sha,
            "min_engine_version": min_engine,
        }
        if repo in NOT_YET_PUBLISHED_REPOS or repo.startswith(
            ("Youssofal/Inkling-2-Mini-MTPLX-", "Youssofal/Mistral-5-Nano-MTPLX-")
        ):
            entry["note"] = catalog_model_matching(repo).detail
        elif "/Qwen3.8-" in f"/{repo.split('/', 1)[1]}" or repo.split("/", 1)[1].startswith(
            "Qwen3.8-"
        ):
            entry["note"] = args.note_38
        models[repo] = entry
        print(f"{repo} -> {info.sha[:12]}")

    if errors:
        raise SystemExit(f"Failed to resolve {len(errors)} repositories; manifest was not written.")

    payload = {
        "schema": 1,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "models": models,
        "not_yet_published": sorted(pending),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({len(models)} models)")


if __name__ == "__main__":
    main()
