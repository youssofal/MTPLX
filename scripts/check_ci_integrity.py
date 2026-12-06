#!/usr/bin/env python3
"""Repository CI integrity and release-hygiene gate.

Checks performed:
1. ``release_skip_flags``: zero ``MTPLX_RELEASE_SKIP_*`` bypasses in
   ``scripts/release_macos_v1.sh`` (and ``.github/workflows/*.yml``).
2. ``em_dashes``: zero ``U+2014`` em dashes in ``apps/MTPLXApp/Sources/`` and
   any ``*.lproj`` localization files (reports separate counts for ``.lproj``,
   Swift code lines, and Swift comment lines).
3. ``live_thermalforge_in_tests``: ensures ``tests/conftest.py`` defaults
   ``MTPLX_THERMALFORGE_FORBID_LIVE=1`` and flags any unmocked live
   ``thermalforge`` subprocess invocations in Python/Swift tests.
4. ``leaked_secrets``: flags hardcoded token literals matching ``HF_TOKEN``,
   ``CIVITAI_*``, ``*_API_KEY``, ``*_SECRET``, or common bearer token prefixes.
5. ``launch_cuts_monkeypatch``: flags weakened
   ``monkeypatch.setattr(...launch_cuts..., "serves", ...)`` calls in ``tests/``.
6. ``ai_attribution``: runs ``scripts/check_ai_attribution.py``.

Exit codes:
  0: PASS
  1: FAIL (one or more violations)
  2: USAGE
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
from typing import Any

EM_DASH = "\u2014"
RELEASE_SKIP_RE = re.compile(r"\bMTPLX_RELEASE_SKIP_[A-Z0-9_]*\b")
SECRET_ASSIGN_RE = re.compile(
    r"""(?x)
    \b(HF_TOKEN|CIVITAI_[A-Z0-9_]*|[A-Z0-9_]+_API_KEY|[A-Z0-9_]+_SECRET)\b
    \s*[:=]\s*
    (["'])([^"'\n]{12,})\2
    """
)
TOKEN_LITERAL_RE = re.compile(
    r"""\b(?:hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9]{24,})\b"""
)
PLACEHOLDER_VALUE_RE = re.compile(
    r"(?i)(?:dummy|fake|test|example|placeholder|changeme|redacted|your[-_]|xxx|0000|1234|stub|mock|sample|token|secret|key)"
)
LIVE_TF_CALL_RE = re.compile(
    r"""(?:subprocess\.(?:run|Popen|check_call|check_output)|os\.system)\s*\([^)]*thermalforge""",
    re.IGNORECASE,
)
SWIFT_LIVE_TF_RE = re.compile(r"""executableURL\s*=\s*URL\([^)]*thermalforge""", re.IGNORECASE)
LAUNCH_CUTS_SERVES_PATCH_RE = re.compile(
    r"""monkeypatch\.setattr\(\s*[\w.]*launch_cuts\s*,\s*["']serves["']"""
)

ALL_CHECKS = (
    "release_skip_flags",
    "em_dashes",
    "live_thermalforge_in_tests",
    "leaked_secrets",
    "launch_cuts_monkeypatch",
    "ai_attribution",
)

SKIP_DIRS = frozenset({".git", ".venv", ".build", "outputs", "__pycache__", "node_modules", "dist"})
SCAN_SUFFIXES = frozenset({".py", ".sh", ".swift", ".strings", ".yml", ".yaml", ".toml", ".json", ".mm", ".cpp", ".metal"})


def check_release_skip_flags(root: pathlib.Path) -> dict[str, Any]:
    hits: list[str] = []
    targets = [root / "scripts" / "release_macos_v1.sh"]
    wf_dir = root / ".github" / "workflows"
    if wf_dir.is_dir():
        targets.extend(sorted(wf_dir.glob("*.yml")))
        targets.extend(sorted(wf_dir.glob("*.yaml")))
    for path in targets:
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            for m in RELEASE_SKIP_RE.finditer(line):
                hits.append(f"{rel}:{i}: {m.group(0)}")
    return {"passed": not hits, "count": len(hits), "hits": hits[:50]}


def check_em_dashes(root: pathlib.Path, *, user_facing_only: bool = False) -> dict[str, Any]:
    sources_dir = root / "apps" / "MTPLXApp" / "Sources"
    lproj_hits: list[str] = []
    swift_code_hits: list[str] = []
    swift_comment_hits: list[str] = []

    if sources_dir.is_dir():
        for path in sorted(sources_dir.rglob("*")):
            if not path.is_file() or any(part in SKIP_DIRS for part in path.parts):
                continue
            rel = path.relative_to(root)
            is_lproj = path.suffix in (".strings", ".stringsdict") or any(
                part.endswith(".lproj") for part in path.parts
            )
            if not is_lproj and path.suffix not in (".swift", ".plist"):
                continue
            for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if EM_DASH not in line:
                    continue
                entry = f"{rel}:{i}: {line.strip()[:100]}"
                if is_lproj:
                    lproj_hits.append(entry)
                elif path.suffix == ".swift":
                    stripped = line.lstrip()
                    if stripped.startswith("//") or stripped.startswith("/*") or stripped.startswith("*"):
                        swift_comment_hits.append(entry)
                    else:
                        swift_code_hits.append(entry)
                else:
                    lproj_hits.append(entry)

    active_count = len(lproj_hits) + len(swift_code_hits) + (0 if user_facing_only else len(swift_comment_hits))
    sample = (lproj_hits[:15] + swift_code_hits[:15] + ([] if user_facing_only else swift_comment_hits[:10]))
    return {
        "passed": active_count == 0,
        "count": active_count,
        "breakdown": {
            "lproj": len(lproj_hits),
            "swift_code": len(swift_code_hits),
            "swift_comment": len(swift_comment_hits),
        },
        "user_facing_only": user_facing_only,
        "hits": sample,
    }


def check_live_thermalforge_in_tests(root: pathlib.Path) -> dict[str, Any]:
    hits: list[str] = []
    conftest = root / "tests" / "conftest.py"
    if conftest.is_file():
        text = conftest.read_text(encoding="utf-8", errors="replace")
        if "MTPLX_THERMALFORGE_FORBID_LIVE" not in text:
            hits.append("tests/conftest.py: missing default MTPLX_THERMALFORGE_FORBID_LIVE=1 guard")

    py_tests = root / "tests"
    if py_tests.is_dir():
        for path in sorted(py_tests.rglob("*.py")):
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if "thermalforge" not in text.lower():
                continue
            has_guard = "MTPLX_THERMALFORGE_FORBID_LIVE" in text or "monkeypatch" in text
            for i, line in enumerate(text.splitlines(), 1):
                if LIVE_TF_CALL_RE.search(line) and not has_guard:
                    hits.append(f"{path.relative_to(root)}:{i}: unguarded thermalforge subprocess call")

    swift_tests = root / "apps" / "MTPLXApp" / "Tests"
    if swift_tests.is_dir():
        for path in sorted(swift_tests.rglob("*.swift")):
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if "thermalforge" not in text.lower():
                continue
            has_guard = "MTPLX_THERMALFORGE_FORBID_LIVE" in text or "XCTestConfigurationFilePath" in text
            for i, line in enumerate(text.splitlines(), 1):
                if SWIFT_LIVE_TF_RE.search(line) and not has_guard:
                    hits.append(f"{path.relative_to(root)}:{i}: unguarded Swift thermalforge Process call")

    return {"passed": not hits, "count": len(hits), "hits": hits[:50]}


def check_leaked_secrets(root: pathlib.Path) -> dict[str, Any]:
    hits: list[str] = []
    scan_roots = [
        root / "mtplx",
        root / "scripts",
        root / "tests",
        root / "apps" / "MTPLXApp" / "Sources",
        root / ".github",
    ]
    self_path = pathlib.Path(__file__).resolve()
    for base in scan_roots:
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix not in SCAN_SUFFIXES:
                continue
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if path.resolve() == self_path:
                continue
            rel = path.relative_to(root)
            text = path.read_text(encoding="utf-8", errors="replace")
            for i, line in enumerate(text.splitlines(), 1):
                if "${" in line or "$(" in line:
                    continue
                for m in SECRET_ASSIGN_RE.finditer(line):
                    key, _, val = m.groups()
                    if val.startswith(("/", ".", "http://", "https://", "MTPLX_", "com.")):
                        continue
                    if PLACEHOLDER_VALUE_RE.search(val):
                        continue
                    if len(set(val)) < 6:
                        continue
                    hits.append(f"{rel}:{i}: hardcoded {key}=<redacted len={len(val)}>")
                for m in TOKEN_LITERAL_RE.finditer(line):
                    tok = m.group(0)
                    if PLACEHOLDER_VALUE_RE.search(tok) or len(set(tok[4:])) < 5:
                        continue
                    hits.append(f"{rel}:{i}: token literal prefix={tok[:4]}... len={len(tok)}")
    return {"passed": not hits, "count": len(hits), "hits": hits[:50]}


def check_launch_cuts_monkeypatch(root: pathlib.Path) -> dict[str, Any]:
    hits: list[str] = []
    tests_dir = root / "tests"
    if tests_dir.is_dir():
        for path in sorted(tests_dir.rglob("*.py")):
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if path.name == "test_launch_cuts_no_weakening.py":
                continue
            rel = path.relative_to(root)
            for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if LAUNCH_CUTS_SERVES_PATCH_RE.search(line):
                    hits.append(f"{rel}:{i}: {line.strip()[:100]}")
    return {"passed": not hits, "count": len(hits), "hits": hits[:50]}


def check_ai_attribution(root: pathlib.Path, *, git_range: str = "HEAD") -> dict[str, Any]:
    script = root / "scripts" / "check_ai_attribution.py"
    if not script.is_file():
        return {"passed": False, "count": 1, "hits": ["scripts/check_ai_attribution.py missing"]}
    proc = subprocess.run(
        [sys.executable, str(script), "--range", git_range],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        return {"passed": True, "count": 0, "hits": []}
    lines = [ln for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if ln.strip()]
    return {"passed": False, "count": max(1, len(lines)), "hits": lines[:30]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run MTPLX CI integrity and hygiene checks.")
    parser.add_argument(
        "--root",
        default=str(pathlib.Path(__file__).resolve().parents[1]),
        help="Repository root directory.",
    )
    parser.add_argument(
        "--only",
        action="append",
        choices=ALL_CHECKS,
        default=None,
        help="Run only the named check(s) (repeatable).",
    )
    parser.add_argument(
        "--skip-attribution",
        action="store_true",
        help="Skip git history AI attribution scan (e.g. non-git fixtures).",
    )
    parser.add_argument(
        "--range",
        dest="git_range",
        default="HEAD",
        help="Commit range passed to scripts/check_ai_attribution.py (default: HEAD).",
    )
    parser.add_argument(
        "--user-facing-em-dashes-only",
        action="store_true",
        help="Fail em-dash check on .lproj and Swift code lines only (still reports comment count).",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report.")
    args = parser.parse_args(argv)

    root = pathlib.Path(args.root).resolve()
    if not root.is_dir():
        print(f"usage error: root directory not found: {root}", file=sys.stderr)
        return 2

    selected = list(args.only) if args.only else list(ALL_CHECKS)
    if args.skip_attribution and "ai_attribution" in selected:
        selected.remove("ai_attribution")

    results: dict[str, dict[str, Any]] = {}
    for name in selected:
        if name == "release_skip_flags":
            results[name] = check_release_skip_flags(root)
        elif name == "em_dashes":
            results[name] = check_em_dashes(root, user_facing_only=args.user_facing_em_dashes_only)
        elif name == "live_thermalforge_in_tests":
            results[name] = check_live_thermalforge_in_tests(root)
        elif name == "leaked_secrets":
            results[name] = check_leaked_secrets(root)
        elif name == "launch_cuts_monkeypatch":
            results[name] = check_launch_cuts_monkeypatch(root)
        elif name == "ai_attribution":
            results[name] = check_ai_attribution(root, git_range=args.git_range)

    all_passed = all(r["passed"] for r in results.values())
    payload = {"passed": all_passed, "root": str(root), "checks": results}

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for name, res in results.items():
            badge = "PASS" if res["passed"] else "FAIL"
            extra = ""
            if "breakdown" in res:
                b = res["breakdown"]
                extra = f" (lproj={b['lproj']}, swift_code={b['swift_code']}, swift_comment={b['swift_comment']})"
            print(f"[{badge}] {name}: {res['count']} hit(s){extra}")
            for h in res["hits"][:10]:
                print(f"  - {h}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
