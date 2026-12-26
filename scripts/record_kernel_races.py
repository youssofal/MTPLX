#!/usr/bin/env python3
"""Which of two kernels was faster when nothing else ran: writes ``mtplx/data/quiet_races.json``.

    python scripts/record_kernel_races.py PROOFS [PROOFS ...] [--out FILE]

PROOFS is a folder of saved proofs (``~/.mtplx/cache/kernel-proofs``, or ``MTPLX_KERNEL_PROOF_DIR``). Start the packs once on a
quiet Mac, with ``MLX_METAL_GPU_ARCH`` for each GPU generation, then run this. A start that finds the Mac busy and its pairs in
disagreement asks this table (``kernels/first_use.py``). It says what this Mac measured under another generation's kernels, not
what that generation's own GPU would: it only settles races the owner's Mac could not.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import median


def quiet(race: dict) -> float | None:
    """What the new kernel cost more, or None: the race was not a quiet one."""
    if "apart" in race:
        return race["apart"] if race["confirmed"] else None
    price = "encode_" if race.get("price_metric") == "encode_plus_gpu" else ""  # saved before 3.2: the ends of each range
    low, high = ([race.get(f"{arm}_{price}gpu_{end}ns") for arm in ("stock", "candidate")] for end in ("", "max_"))
    if None in low + high or any(h > 1.15 * l for l, h in zip(low, high)):
        return None
    return low[1] / low[0] - 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("proofs", nargs="+", type=Path)
    p.add_argument("--packs", default="MTPLX", help="only packs whose folder name matches this pattern")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "mtplx/data/quiet_races.json")
    args = p.parse_args()
    found: dict[tuple[str, str, str], list[float]] = {}
    for marker in (m for root in args.proofs for m in root.glob("*/identity.json")):
        start = json.loads(marker.read_text())
        generation = re.search(r"g(\d+)", start["identity"].get("architecture_override") or start["identity"].get("architecture") or "")
        if generation is None or not re.search(args.packs, Path(start["pack_path"] or "").name):
            continue
        for path in marker.parent.glob("*.json"):
            saved = json.loads(path.read_text())
            size = json.dumps(saved.get("shape"), separators=(",", ":"))
            if not (race := saved.get("race")) or re.search(r'"[0-9a-f]{64}"', size):  # named after one build of one pack
                continue
            if (apart := quiet(race)) is not None:
                found.setdefault((saved["cut"], size, generation[1]), []).append(apart)
    table: dict[str, dict[str, dict[str, float]]] = {}
    for (cut, size, generation), seen in sorted(found.items()):
        table.setdefault(cut, {}).setdefault(size, {})[generation] = round(median(seen), 3)
    args.out.write_text(json.dumps({"measured_on": "Apple M5 Max, acting as each generation", "apart": table}, indent=0) + "\n")
    print(f"{sum(map(len, table.values()))} sizes of {len(table)} kernels from {sum(map(len, found.values()))} races in {args.out}")


if __name__ == "__main__":
    main()
