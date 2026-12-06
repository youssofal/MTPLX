"""Static guard forbidding weakened ``launch_cuts.serves`` monkeypatches in tests.

Monkeypatching ``launch_cuts.serves`` to return ``True`` masks real GPU proof /
lowering failures (such as a bfloat16 gate-lowering mismatch after a CPU fixture).
Negative/spy admission stubs that return ``False`` to assert a kernel is NOT
admitted are distinct from truthy overrides that bypass real ``launch_cuts`` proofs.
"""

from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
TESTS_DIR = ROOT / "tests"

SERVES_PATCH_RE = re.compile(
    r"""monkeypatch\.setattr\(\s*[\w.]*launch_cuts\s*,\s*["']serves["']\s*,\s*(.+)\)"""
)


def find_weakened_launch_cuts_serves_patches(tests_dir: pathlib.Path = TESTS_DIR) -> list[str]:
    """Return ``file:line: snippet`` for tests monkeypatching ``launch_cuts.serves`` to truthy."""
    violations: list[str] = []
    for path in sorted(tests_dir.rglob("*.py")):
        if path.name == pathlib.Path(__file__).name:
            continue
        rel = path.relative_to(tests_dir.parent).as_posix()
        for idx, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            m = SERVES_PATCH_RE.search(line)
            if not m:
                continue
            rhs = m.group(1).strip()
            # Explicit negative spy stubs returning False assert refusal, not fake admission.
            if re.search(r"\bor\s+False\s*$", rhs) or re.fullmatch(r"lambda\s+[^:]+:\s*False", rhs):
                continue
            violations.append(f"{rel}:{idx}: {line.strip()}")
    return violations


def test_no_weakened_launch_cuts_serves_monkeypatch() -> None:
    violations = find_weakened_launch_cuts_serves_patches(TESTS_DIR)
    assert not violations, (
        "Tests must not monkeypatch launch_cuts.serves to force admission "
        "(use real launch_cuts.ENV switches or fix the underlying lowering/cache bug):\n  "
        + "\n  ".join(violations)
    )
