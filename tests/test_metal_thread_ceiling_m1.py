"""Static scanner enforcing the Apple M1 (Apple7) 704-thread threadgroup ceiling.

Apple M1 GPUs (Apple7) enforce a hard 704-thread pipeline ceiling on high-register
Metal kernels (issue #706). Launching ``threadgroup=(1024, 1, 1)`` without a
chip-tier / NAX gate or runtime ``maxTotalThreadsPerThreadgroup`` / ``launch_limits``
clamp crashes or rejects at dispatch time on M1 Macs.

This module:
- Scans all ``.metal``, ``.h``/``.hpp``/``.mm``/``.cpp``, and Python-embedded Metal
  kernel sources (via function-scoped AST constant folding for ``threadgroup=(...)``
  plus regex checks for ``max_total_threads_per_threadgroup(N)``).
- Classifies each ``> 704`` site as ``guarded`` (explicit NAX/M5-only return gate,
  ``launch_limits`` runtime refusal wrapper, or runtime threadgroup ceiling clamp)
  or ``unguarded``.
- Asserts ZERO unguarded ``> 704`` sites across all native ``.metal`` / C++ / ObjC++
  sources.
- Enforces a strict ratchet on legacy Python-embedded ``1024``-thread sites
  (cataloged in ``ISSUE_REGRESSION_AUDIT.md``): fails if ANY new unguarded site
  appears, AND fails if a fixed legacy site is still left in the ratchet table so
  the count only ever shrinks toward zero.

Run directly to dump the full repository inventory:
  python3 tests/test_metal_thread_ceiling_m1.py
"""

from __future__ import annotations

import ast
import json
import os
import pathlib
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass

from tests.metal_source import belongs_to_a_module, module_source

M1_MAX_THREADS_PER_THREADGROUP = 704

ROOT = pathlib.Path(__file__).resolve().parents[1]
SKIP_DIRS = frozenset(
    {"outputs", "__pycache__", "node_modules", "tests", "docs", "dist", "build"}
)
METAL_EXTS = frozenset({".metal", ".mm", ".cpp", ".hpp", ".h"})

MAX_TG_ATTR_RE = re.compile(r"max_total_threads_per_threadgroup\s*\(\s*(\d+)\s*\)")
MTL_SIZE_RE = re.compile(
    r"MTLSizeMake\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)"
)
C_TG_CONST_RE = re.compile(
    r"(?:constexpr\s+\w+\s+|#define\s+)(?:TG_SIZE|THREADGROUP_SIZE|THREADS_PER_TG|NUM_THREADS|TOTAL_THREADS)\s*=?\s*(\d+)\b"
)


@dataclass(frozen=True, order=True)
class ThreadgroupSite:
    rel_path: str
    line: int
    threads: int
    expr: str
    guarded: bool
    guard_reason: str


def _eval_int_node(node: ast.AST, env: dict[str, int]) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _eval_int_node(node.operand, env)
        return -inner if inner is not None else None
    if isinstance(node, ast.BinOp):
        left = _eval_int_node(node.left, env)
        right = _eval_int_node(node.right, env)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.FloorDiv) and right != 0:
            return left // right
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "int":
        if len(node.args) == 1:
            return _eval_int_node(node.args[0], env)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        # e.g. os.environ.get("MTPLX_...", "32")
        if node.func.attr == "get" and len(node.args) >= 2:
            arg = node.args[1]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.isdigit():
                return int(arg.value)
            if isinstance(arg, ast.Name) and arg.id in env:
                return env[arg.id]
    return None


def _eval_max_int_node(node: ast.AST, env: dict[str, int]) -> int | None:
    """Evaluate simple integer constant or max of ternary branches."""
    if isinstance(node, ast.IfExp):
        vals = [v for v in (_eval_max_int_node(node.body, env), _eval_max_int_node(node.orelse, env)) if v is not None]
        return max(vals) if vals else None
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.isdigit():
        return int(node.value)
    return _eval_int_node(node, env)


def _tuple_thread_count(node: ast.AST, env: dict[str, int]) -> int | None:
    if isinstance(node, (ast.Tuple, ast.List)) and node.elts:
        prod = 1
        for elt in node.elts:
            val = _eval_max_int_node(elt, env)
            if val is None or val <= 0:
                return None
            prod *= val
        return prod
    return None


def _classify_python_guard(src: str, func_src: str) -> tuple[bool, str]:
    """Detect genuine M1/Apple7 protection (not incidental comments)."""
    # 1. Explicit NAX-only early return gate (M5 / Apple10+ only, never runs on M1).
    if re.search(r"if\s+not\s+(?:[\w.]+\.)?nax_available\s*\(\s*\)\s*:\s*\n\s*return\b", src):
        return True, "nax_only_early_return"
    # 2. Inkling launch_limits runtime GroupRefused / pipeline qualification wrapper (#706).
    if "launch_limits" in src and ("GroupRefused" in src or "launch_limits.kernel" in src):
        return True, "runtime_launch_limits_guard"
    if re.search(r"\bA\._kernel\s*\(", func_src) and "from . import attend as A" in src:
        return True, "delegates_to_attend_launch_limits"
    # 3. Direct runtime maxTotalThreadsPerThreadgroup or explicit <= 704 / 512 clamp in scope.
    if re.search(r"maxTotalThreadsPerThreadgroup|device_threadgroup_cap|M1_MAX_THREADS", func_src):
        return True, "runtime_threadgroup_clamp"
    if re.search(r"min\s*\([^)]*(?:704|512|max_threads|tg_cap)", func_src):
        return True, "explicit_min_clamp"
    if re.search(r"(?:apple7|gpu_gen\s*<\s*1[45]|chip_tier)", func_src, re.IGNORECASE):
        return True, "chip_tier_guard"
    return False, "unguarded"


def _collect_scope_consts(body: list[ast.stmt], base: dict[str, int]) -> dict[str, int]:
    env = dict(base)
    for node in body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            val = _eval_max_int_node(node.value, env)
            if val is not None:
                env[node.targets[0].id] = val
        elif isinstance(node, ast.Try):
            # Capture default assignment inside try/except (e.g. env parse with fallback).
            sub_env = _collect_scope_consts(node.body, env)
            for k, v in sub_env.items():
                env[k] = max(env.get(k, v), v)
    return env


def scan_python_source(rel_path: str, src: str) -> list[ThreadgroupSite]:
    hits: list[ThreadgroupSite] = []
    if "threadgroup" not in src and "max_total_threads_per_threadgroup" not in src:
        return hits

    lines = src.splitlines()
    for idx, line in enumerate(lines, 1):
        m = MAX_TG_ATTR_RE.search(line)
        if m and int(m.group(1)) > M1_MAX_THREADS_PER_THREADGROUP:
            guarded, reason = _classify_python_guard(src, line)
            hits.append(
                ThreadgroupSite(rel_path, idx, int(m.group(1)), m.group(0), guarded, reason)
            )

    try:
        tree = ast.parse(src, filename=rel_path)
    except SyntaxError:
        return hits

    module_env = _collect_scope_consts(tree.body, {})

    def _visit_call(call: ast.Call, env: dict[str, int], scope_src: str) -> None:
        for kw in call.keywords:
            if kw.arg != "threadgroup":
                continue
            candidates: list[tuple[int, ast.AST]] = []
            if isinstance(kw.value, ast.IfExp):
                for br in (kw.value.body, kw.value.orelse):
                    cnt = _tuple_thread_count(br, env)
                    if cnt is not None:
                        candidates.append((cnt, br))
            else:
                cnt = _tuple_thread_count(kw.value, env)
                if cnt is not None:
                    candidates.append((cnt, kw.value))
            for cnt, expr_node in candidates:
                if cnt > M1_MAX_THREADS_PER_THREADGROUP:
                    guarded, reason = _classify_python_guard(src, scope_src)
                    hits.append(
                        ThreadgroupSite(
                            rel_path,
                            expr_node.lineno,
                            cnt,
                            ast.unparse(kw.value),
                            guarded,
                            reason,
                        )
                    )

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_env = _collect_scope_consts(node.body, module_env)
            fn_src = "\n".join(lines[node.lineno - 1 : (node.end_lineno or node.lineno)])
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    _visit_call(sub, fn_env, fn_src)

    # Deduplicate (nested defs visited once per enclosing def).
    dedup: dict[tuple[str, int, str], ThreadgroupSite] = {}
    for item in hits:
        key = (item.rel_path, item.line, item.expr)
        prev = dedup.get(key)
        if prev is None or (item.guarded and not prev.guarded):
            dedup[key] = item
    return sorted(dedup.values())


def scan_metal_source(rel_path: str, src: str) -> list[ThreadgroupSite]:
    hits: list[ThreadgroupSite] = []
    has_runtime_clamp = bool(
        re.search(r"(?:\.|->)\s*maxTotalThreadsPerThreadgroup\b", src)
        or re.search(r"\b(?:std::)?min\s*\([^)]*(?:704|512|max_total_threads_per_threadgroup)", src)
    )
    for idx, line in enumerate(src.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("//") or stripped.startswith("*"):
            continue
        for m in MAX_TG_ATTR_RE.finditer(line):
            val = int(m.group(1))
            if val > M1_MAX_THREADS_PER_THREADGROUP:
                hits.append(
                    ThreadgroupSite(
                        rel_path,
                        idx,
                        val,
                        m.group(0),
                        has_runtime_clamp,
                        "runtime_pso_clamp" if has_runtime_clamp else "unguarded",
                    )
                )
        if "thread" in line.lower():
            for m in MTL_SIZE_RE.finditer(line):
                prod = int(m.group(1)) * int(m.group(2)) * int(m.group(3))
                if prod > M1_MAX_THREADS_PER_THREADGROUP:
                    hits.append(
                        ThreadgroupSite(
                            rel_path,
                            idx,
                            prod,
                            m.group(0),
                            has_runtime_clamp,
                            "runtime_pso_clamp" if has_runtime_clamp else "unguarded",
                        )
                    )
        for m in C_TG_CONST_RE.finditer(line):
            val = int(m.group(1))
            if M1_MAX_THREADS_PER_THREADGROUP < val <= 4096:
                hits.append(
                    ThreadgroupSite(
                        rel_path,
                        idx,
                        val,
                        m.group(0),
                        has_runtime_clamp,
                        "runtime_pso_clamp" if has_runtime_clamp else "unguarded",
                    )
                )
    return hits


def _own_files(root: pathlib.Path) -> Iterator[pathlib.Path]:
    """The release runs in a checkout people work in: old environments and builds lie there too, each with an MTPLX of its own."""
    for folder, below, names in os.walk(root):
        below[:] = [name for name in below if name not in SKIP_DIRS and not name.startswith((".", "dist-"))]
        yield from (pathlib.Path(folder, name) for name in names)


def scan_repo_threadgroups(root: pathlib.Path = ROOT) -> list[ThreadgroupSite]:
    sites: list[ThreadgroupSite] = []
    for path in _own_files(root):
        rel = path.relative_to(root).as_posix()
        if not path.is_file() or belongs_to_a_module(path):
            continue
        if path.suffix == ".py":
            sites.extend(scan_python_source(rel, module_source(path)))
        elif path.suffix in METAL_EXTS:
            sites.extend(scan_metal_source(rel, path.read_text(encoding="utf-8", errors="replace")))
    return sorted(sites)


# All 24 legacy unguarded >704-thread Python Metal call sites (base SHA 2a94670b4)
# have been clamped/guarded via device_threadgroup_cap() (512 on M1/M2 & fallback,
# 1024 on M3+). Keep this ratchet empty so zero unguarded >704 sites ever return.
LEGACY_UNGUARDED_PYTHON_COUNTS: dict[str, int] = {}


# --- Unit tests for the scanner itself --------------------------------------


def test_scanner_flags_unguarded_python_1024_and_variable_tgy() -> None:
    sample = """
def bad_literal(k):
    return k(threadgroup=(1024, 1, 1))

def bad_var(k):
    tgy = 32
    return k(threadgroup=(32, tgy, 1))

def ok_m1(k):
    return k(threadgroup=(512, 1, 1))

def ok_704(k):
    return k(threadgroup=(32, 22, 1))
"""
    hits = scan_python_source("synthetic.py", sample)
    assert [(h.threads, h.guarded) for h in hits] == [(1024, False), (1024, False)]


def test_scanner_accepts_nax_guarded_python_kernel() -> None:
    sample = """
def run(k):
    if not nax_available():
        return None
    return k(threadgroup=(1024, 1, 1))
"""
    hits = scan_python_source("synthetic_nax.py", sample)
    assert len(hits) == 1 and hits[0].guarded is True


def test_scanner_flags_unguarded_metal_attribute_and_mtlsize() -> None:
    sample = """
[[kernel, max_total_threads_per_threadgroup(896)]]
void k_bad() {}
void host() {
    auto threadsPerThreadgroup = MTLSizeMake(1024, 1, 1);
}
[[kernel, max_total_threads_per_threadgroup(512)]]
void k_ok() {}
"""
    hits = scan_metal_source("synthetic.metal", sample)
    assert [(h.threads, h.guarded) for h in hits] == [(896, False), (1024, False)]


def test_the_scan_reads_the_repository_and_no_old_copy_beside_it(tmp_path) -> None:
    for folder in ("mtplx/kernels", "build/lib/mtplx", ".venv-old/lib/python3.14/site-packages/mtplx", "dist-1/mtplx"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "wide.py").write_text("def run(k):\n    return k(threadgroup=(1024, 1, 1))\n")
    assert [site.rel_path for site in scan_repo_threadgroups(tmp_path)] == ["mtplx/kernels/wide.py"]


def test_device_threadgroup_cap_and_gdn_tgy_clamp(monkeypatch) -> None:
    from mtplx import gdn_capture, nax_detect
    from mtplx.kernels import hc_prefill

    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    for arch, expected in (
        ("applegpu_g13g", 512),
        ("applegpu_g13d", 512),
        ("applegpu_g14g", 512),
        ("applegpu_g14s", 512),
        ("", 512),
        (None, 512),
        ("applegpu_g15g", 1024),
        ("applegpu_g16s", 1024),
        ("applegpu_g17s", 1024),
        ("applegpu_g18d", 1024),
    ):
        monkeypatch.setattr(nax_detect, "gpu_architecture", lambda a=arch: a)
        hc_prefill.device_threadgroup_cap.cache_clear()
        assert hc_prefill.device_threadgroup_cap() == expected, arch

    # Rehearsal switch forces M1/M2 safety ceiling even on M5 and clamps GDN env override to <= 8 (256 threads).
    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g17s")
    hc_prefill.device_threadgroup_cap.cache_clear()
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    assert hc_prefill.device_threadgroup_cap() == 512
    assert hc_prefill.device_high_register_threadgroup_cap() == 256
    assert gdn_capture._safe_gdn_tgy(128, 32) == 8
    monkeypatch.setenv("MTPLX_LINEAR_GDN_FROM_CONV_TGY", "32")
    assert gdn_capture._safe_gdn_tgy(128, 8) == 8
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    assert gdn_capture._safe_gdn_tgy(128, 32) == 32


def test_qsa_kernels_static_assert_matches_m1_704_ceiling() -> None:
    for rel in (
        "native_extensions/qsa_kernels/kernels/steel_qwen4_qsa_sparse_gqa.h",
        "native_extensions/qsa_kernels/qwen4_qsa_sparse_gqa.cpp",
    ):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert re.search(r"static_assert\s*\(\s*(?:WM|wm)\s*\*\s*32\s*<=\s*704\b", text), rel


# --- Repository ceiling gates -----------------------------------------------


def test_native_metal_sources_have_zero_unguarded_sites_above_m1_ceiling() -> None:
    all_sites = scan_repo_threadgroups(ROOT)
    bad_native = [
        s
        for s in all_sites
        if pathlib.Path(s.rel_path).suffix in METAL_EXTS and not s.guarded
    ]
    assert not bad_native, (
        f"Found unguarded native Metal/C++ threadgroup > {M1_MAX_THREADS_PER_THREADGROUP}: "
        f"{bad_native}"
    )


def test_no_new_unguarded_python_metal_kernels_above_m1_ceiling() -> None:
    all_sites = scan_repo_threadgroups(ROOT)
    unguarded_py = [
        s
        for s in all_sites
        if s.rel_path.endswith(".py") and not s.guarded
    ]
    observed: dict[str, int] = {}
    for site in unguarded_py:
        observed[site.rel_path] = observed.get(site.rel_path, 0) + 1

    new_or_grown = {
        path: (observed[path], LEGACY_UNGUARDED_PYTHON_COUNTS.get(path, 0))
        for path in sorted(observed)
        if observed[path] > LEGACY_UNGUARDED_PYTHON_COUNTS.get(path, 0)
    }
    assert not new_or_grown, (
        f"New unguarded Metal threadgroup > {M1_MAX_THREADS_PER_THREADGROUP} (M1 Apple7 ceiling)! "
        f"(observed, allowed_legacy): {new_or_grown}"
    )

    shrunk = {
        path: (observed.get(path, 0), count)
        for path, count in sorted(LEGACY_UNGUARDED_PYTHON_COUNTS.items())
        if observed.get(path, 0) < count
    }
    assert not shrunk, (
        "Legacy >704-thread kernel(s) were clamped -- update LEGACY_UNGUARDED_PYTHON_COUNTS "
        f"to ratchet down the ceiling: {shrunk}"
    )


if __name__ == "__main__":
    sites = scan_repo_threadgroups(ROOT)
    if "--json" in sys.argv:
        print(json.dumps([s.__dict__ for s in sites], indent=2))
    else:
        unguarded = [s for s in sites if not s.guarded]
        guarded = [s for s in sites if s.guarded]
        print(
            f"Scanned {ROOT}: {len(sites)} sites > {M1_MAX_THREADS_PER_THREADGROUP} threads "
            f"({len(unguarded)} unguarded, {len(guarded)} guarded)"
        )
        for label, group in (("UNGUARDED", unguarded), ("GUARDED", guarded)):
            print(f"\n[{label}] ({len(group)})")
            for s in group:
                print(f"  {s.rel_path}:{s.line}  threads={s.threads}  expr={s.expr}  ({s.guard_reason})")
