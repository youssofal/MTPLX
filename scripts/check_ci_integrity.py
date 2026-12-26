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
import ast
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
    targets = [root / "scripts" / name for name in ("release_macos_v1.sh", "finish_macos_release.sh", "sign_update_feed.sh")]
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


_SUBPROCESS_FUNCS = frozenset({"run", "Popen", "check_call", "check_output", "call"})
_ASYNCIO_SUBPROCESS_FUNCS = frozenset({"create_subprocess_exec", "create_subprocess_shell"})
_PATCH_TARGET_PREFIXES = (
    "subprocess.",
    "os.system",
    "asyncio.create_subprocess_exec",
    "asyncio.create_subprocess_shell",
)


def _node_mentions_token(node: ast.AST, token_lower: str) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            if token_lower in sub.value.lower():
                return True
    return False


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else None
    return None


def _collect_subprocess_aliases(
    tree: ast.Module,
) -> tuple[set[str], set[str], set[str], dict[str, str]]:
    sp_mods = {"subprocess"}
    os_mods = {"os"}
    aio_mods = {"asyncio"}
    direct_fns: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name
                if alias.name == "subprocess":
                    sp_mods.add(bound)
                elif alias.name == "os":
                    os_mods.add(bound)
                elif alias.name == "asyncio":
                    aio_mods.add(bound)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                bound = alias.asname or alias.name
                if mod == "subprocess" and alias.name in _SUBPROCESS_FUNCS:
                    direct_fns[bound] = f"subprocess.{alias.name}"
                elif mod == "os" and alias.name == "system":
                    direct_fns[bound] = "os.system"
                elif mod == "asyncio" and alias.name in _ASYNCIO_SUBPROCESS_FUNCS:
                    direct_fns[bound] = f"asyncio.{alias.name}"
    return sp_mods, os_mods, aio_mods, direct_fns


def _subprocess_call_target(
    call: ast.Call,
    sp_mods: set[str],
    os_mods: set[str],
    aio_mods: set[str],
    direct_fns: dict[str, str],
) -> str | None:
    func = call.func
    if isinstance(func, ast.Name) and func.id in direct_fns:
        return direct_fns[func.id]
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        mod, attr = func.value.id, func.attr
        if mod in sp_mods and attr in _SUBPROCESS_FUNCS:
            return f"subprocess.{attr}"
        if mod in os_mods and attr == "system":
            return "os.system"
        if mod in aio_mods and attr in _ASYNCIO_SUBPROCESS_FUNCS:
            return f"asyncio.{attr}"
    return None


def _canonical_patch_target(raw_target: str) -> str | None:
    target = raw_target.strip()
    if target == "os.system":
        return "os.system"
    if target in ("asyncio.create_subprocess_exec", "asyncio.create_subprocess_shell"):
        return target
    if target.startswith("subprocess."):
        attr = target.split(".", 1)[1]
        if attr in _SUBPROCESS_FUNCS:
            return f"subprocess.{attr}"
    return None


def _object_patch_target(
    obj: ast.AST,
    attr_node: ast.AST,
    sp_mods: set[str],
    os_mods: set[str],
    aio_mods: set[str],
) -> str | None:
    if not (
        isinstance(obj, ast.Name)
        and isinstance(attr_node, ast.Constant)
        and isinstance(attr_node.value, str)
    ):
        return None
    attr = attr_node.value.strip()
    if obj.id in sp_mods and attr in _SUBPROCESS_FUNCS:
        return f"subprocess.{attr}"
    if obj.id in os_mods and attr == "system":
        return "os.system"
    if obj.id in aio_mods and attr in _ASYNCIO_SUBPROCESS_FUNCS:
        return f"asyncio.{attr}"
    return None


def _patch_call_targets(
    call: ast.Call, sp_mods: set[str], os_mods: set[str], aio_mods: set[str]
) -> frozenset[str]:
    """Return canonical subprocess target(s) for a mock.patch / patch.object call."""
    callee = _dotted_name(call.func) or ""
    args = call.args
    if callee in ("patch", "mock.patch", "unittest.mock.patch"):
        target_node = args[0] if args else next(
            (kw.value for kw in call.keywords if kw.arg == "target"), None
        )
        if isinstance(target_node, ast.Constant) and isinstance(target_node.value, str):
            canon = _canonical_patch_target(target_node.value)
            if canon is not None:
                return frozenset({canon})
    if callee in ("patch.object", "mock.patch.object", "unittest.mock.patch.object"):
        obj_node = args[0] if len(args) >= 1 else next(
            (kw.value for kw in call.keywords if kw.arg == "target"), None
        )
        attr_node = args[1] if len(args) >= 2 else next(
            (kw.value for kw in call.keywords if kw.arg == "attribute"), None
        )
        if obj_node is not None and attr_node is not None:
            canon = _object_patch_target(obj_node, attr_node, sp_mods, os_mods, aio_mods)
            if canon is not None:
                return frozenset({canon})
    return frozenset()


def _immediate_mock_targets(
    call: ast.Call,
    sp_mods: set[str],
    os_mods: set[str],
    aio_mods: set[str],
    pending_patchers: dict[str, frozenset[str]],
) -> frozenset[str]:
    """Targets immediately activated by setattr(...) or patch(...).start()."""
    callee = _dotted_name(call.func) or ""
    args = call.args
    if callee.endswith(".setattr"):
        if len(args) >= 2:
            canon = _object_patch_target(args[0], args[1], sp_mods, os_mods, aio_mods)
            if canon is not None:
                return frozenset({canon})
        if args and isinstance(args[0], ast.Constant) and isinstance(args[0].value, str):
            canon = _canonical_patch_target(args[0].value)
            if canon is not None:
                return frozenset({canon})
        return frozenset()
    if (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "start"
        and not args
        and not call.keywords
    ):
        owner = call.func.value
        if isinstance(owner, ast.Call):
            return _patch_call_targets(owner, sp_mods, os_mods, aio_mods)
        if isinstance(owner, ast.Name):
            return pending_patchers.get(owner.id, frozenset())
    return frozenset()


def _find_unguarded_python_thermalforge_calls(text: str, rel: pathlib.Path) -> list[str]:
    hits: list[str] = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        for i, line in enumerate(text.splitlines(), 1):
            if LIVE_TF_CALL_RE.search(line):
                hits.append(f"{rel}:{i}: unguarded thermalforge subprocess call")
        return hits

    sp_mods, os_mods, aio_mods, direct_fns = _collect_subprocess_aliases(tree)

    def _scan_expr(expr: ast.AST | None, guarded: frozenset[str]) -> None:
        if expr is None:
            return
        for node in ast.walk(expr):
            if not isinstance(node, ast.Call):
                continue
            target = _subprocess_call_target(node, sp_mods, os_mods, aio_mods, direct_fns)
            if target is None or "*" in guarded or target in guarded:
                continue
            if any(
                _node_mentions_token(arg, "thermalforge")
                for arg in (*node.args, *(kw.value for kw in node.keywords))
            ):
                hits.append(
                    f"{rel}:{node.lineno}: unguarded thermalforge subprocess call ({target})"
                )

    def _scan_block(
        stmts: list[ast.stmt],
        guarded: frozenset[str],
        *,
        in_function: bool,
        pending: dict[str, frozenset[str]] | None = None,
    ) -> None:
        cur_guarded = guarded
        cur_pending = dict(pending) if pending else {}
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Sibling module/class functions start unguarded; nested helpers inside
                # an already-patched test function inherit that test's active patch state.
                fn_guarded = cur_guarded if in_function else frozenset()
                for dec in stmt.decorator_list:
                    _scan_expr(dec, cur_guarded)
                    if isinstance(dec, ast.Call):
                        fn_guarded |= _patch_call_targets(dec, sp_mods, os_mods, aio_mods)
                _scan_block(
                    stmt.body,
                    fn_guarded,
                    in_function=True,
                    pending=cur_pending if in_function else None,
                )
            elif isinstance(stmt, ast.ClassDef):
                for dec in stmt.decorator_list:
                    _scan_expr(dec, cur_guarded)
                _scan_block(stmt.body, frozenset(), in_function=False)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                with_guarded = cur_guarded
                for item in stmt.items:
                    _scan_expr(item.context_expr, with_guarded)
                    if isinstance(item.context_expr, ast.Call):
                        with_guarded |= _patch_call_targets(
                            item.context_expr, sp_mods, os_mods, aio_mods
                        )
                    elif isinstance(item.context_expr, ast.Name):
                        with_guarded |= cur_pending.get(item.context_expr.id, frozenset())
                _scan_block(
                    stmt.body, with_guarded, in_function=in_function, pending=cur_pending
                )
            elif isinstance(stmt, ast.If):
                _scan_expr(stmt.test, cur_guarded)
                branch_guarded = (
                    cur_guarded | {"*"}
                    if _node_mentions_token(stmt.test, "mtplx_thermalforge_forbid_live")
                    else cur_guarded
                )
                _scan_block(
                    stmt.body, branch_guarded, in_function=in_function, pending=cur_pending
                )
                _scan_block(
                    stmt.orelse, cur_guarded, in_function=in_function, pending=cur_pending
                )
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                _scan_expr(stmt.iter, cur_guarded)
                _scan_block(
                    stmt.body, cur_guarded, in_function=in_function, pending=cur_pending
                )
                _scan_block(
                    stmt.orelse, cur_guarded, in_function=in_function, pending=cur_pending
                )
            elif isinstance(stmt, ast.While):
                _scan_expr(stmt.test, cur_guarded)
                _scan_block(
                    stmt.body, cur_guarded, in_function=in_function, pending=cur_pending
                )
                _scan_block(
                    stmt.orelse, cur_guarded, in_function=in_function, pending=cur_pending
                )
            elif isinstance(stmt, ast.Try):
                _scan_block(
                    stmt.body, cur_guarded, in_function=in_function, pending=cur_pending
                )
                for handler in stmt.handlers:
                    _scan_block(
                        handler.body, cur_guarded, in_function=in_function, pending=cur_pending
                    )
                _scan_block(
                    stmt.orelse, cur_guarded, in_function=in_function, pending=cur_pending
                )
                _scan_block(
                    stmt.finalbody, cur_guarded, in_function=in_function, pending=cur_pending
                )
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                _scan_expr(stmt.value, cur_guarded)
                if in_function:
                    cur_guarded |= _immediate_mock_targets(
                        stmt.value, sp_mods, os_mods, aio_mods, cur_pending
                    )
                    func = stmt.value.func
                    if (
                        isinstance(func, ast.Attribute)
                        and func.attr == "stop"
                        and isinstance(func.value, ast.Name)
                        and func.value.id in cur_pending
                    ):
                        cur_guarded = (cur_guarded - cur_pending[func.value.id]) | guarded
            elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                _scan_expr(stmt.value, cur_guarded)
                if in_function and isinstance(stmt.value, ast.Call):
                    name = stmt.targets[0].id
                    imm = _immediate_mock_targets(
                        stmt.value, sp_mods, os_mods, aio_mods, cur_pending
                    )
                    if imm:
                        cur_guarded |= imm
                    deferred = _patch_call_targets(stmt.value, sp_mods, os_mods, aio_mods)
                    if deferred:
                        cur_pending[name] = deferred
                    else:
                        cur_pending.pop(name, None)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                _scan_expr(stmt.value, cur_guarded)
                if in_function and isinstance(stmt.value, ast.Call):
                    name = stmt.target.id
                    imm = _immediate_mock_targets(
                        stmt.value, sp_mods, os_mods, aio_mods, cur_pending
                    )
                    if imm:
                        cur_guarded |= imm
                    deferred = _patch_call_targets(stmt.value, sp_mods, os_mods, aio_mods)
                    if deferred:
                        cur_pending[name] = deferred
                    else:
                        cur_pending.pop(name, None)
            else:
                _scan_expr(stmt, cur_guarded)

    _scan_block(tree.body, frozenset(), in_function=False)
    return hits


_SWIFT_FUNC_DECL_RE = re.compile(r"^\s*(?:@\w+(?:\([^)]*\))?\s+)*(?:private\s+|fileprivate\s+|internal\s+|public\s+|open\s+|override\s+|static\s+|class\s+|final\s+)*func\s+")


def _find_unguarded_swift_thermalforge_calls(text: str, rel: pathlib.Path) -> list[str]:
    hits: list[str] = []
    lines = text.splitlines()
    func_ranges: list[tuple[int, int]] = []
    idx = 0
    while idx < len(lines):
        if _SWIFT_FUNC_DECL_RE.search(lines[idx]):
            start = idx
            depth = 0
            seen_open = False
            end = idx
            for j in range(idx, len(lines)):
                depth += lines[j].count("{") - lines[j].count("}")
                if "{" in lines[j]:
                    seen_open = True
                if seen_open and depth <= 0:
                    end = j
                    break
            else:
                end = len(lines) - 1
            func_ranges.append((start, end))
            idx = end + 1
            continue
        idx += 1

    for i, line in enumerate(lines):
        if not SWIFT_LIVE_TF_RE.search(line):
            continue
        scope_text = line
        for start, end in func_ranges:
            if start <= i <= end:
                scope_text = "\n".join(lines[start : end + 1])
                break
        if (
            "MTPLX_THERMALFORGE_FORBID_LIVE" not in scope_text
            and "XCTestConfigurationFilePath" not in scope_text
        ):
            hits.append(f"{rel}:{i + 1}: unguarded Swift thermalforge Process call")
    return hits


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
            hits.extend(_find_unguarded_python_thermalforge_calls(text, path.relative_to(root)))

    swift_tests = root / "apps" / "MTPLXApp" / "Tests"
    if swift_tests.is_dir():
        for path in sorted(swift_tests.rglob("*.swift")):
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if "thermalforge" not in text.lower():
                continue
            hits.extend(_find_unguarded_swift_thermalforge_calls(text, path.relative_to(root)))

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
