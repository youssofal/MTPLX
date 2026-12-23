# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Cross-family (Qwen 3.5/3.6/4, Gemma 4, Inkling 2 Mini) & M1-M5 portability gates.

CPU-only static + mocked-hardware test suite (zero model loads, zero GPU kernel
compiles, zero live thermalforge calls, zero skipped gate tests):
  1. Repo-wide static scan for unguarded Metal 4 (``5002`` / ``metal4.0`` /
     ``<metal_tensor>`` / ``mpp::tensor_ops``) misuses under non-NAX / fallback.
  2. Repo-wide static scan for unguarded ``> 704`` threadgroup launches on
     non-NAX paths (Apple M1 / Apple7 ceiling).
  3. M1/M2 (Apple7/8, FP16, non-NAX), M3/M4 (Apple9, BF16, non-NAX), and
     M5/M6 (Apple10/11, BF16, NAX) fallback simulation with loud warnings and
     decline counters on every guarded error/fallback path.
  4. Law 1 vision fast-lane parity guards across ``qwen3_5_moe``, ``qwen3_6``,
     ``qwen4``, ``qwen4_moe``, ``gemma4``, and ``inkling2_loop``.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import logging
import pathlib
import re
import sys
import types
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import pytest

from mtplx import nax_detect
from mtplx.attention_context import attention_phase
from mtplx.backends import fences
from mtplx.kernels import gdn_rows_fused, hc_prefill, launch_cuts
from mtplx.models import qwen35_v3_wiring as wiring
from tests.metal_source import belongs_to_a_module, module_source

ROOT = pathlib.Path(__file__).resolve().parents[1]
SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        ".build",
        "outputs",
        "__pycache__",
        "node_modules",
        "tests",
        "docs",
        "dist",
    }
)
NATIVE_EXTS = frozenset({".metal", ".mm", ".cpp", ".hpp", ".h"})

M1_CEILING = fences.M1_MAX_THREADS_PER_THREADGROUP
assert M1_CEILING == 704

# ---------------------------------------------------------------------------
# Static scanners: Metal 4 misuse & M1 704-thread ceiling
# ---------------------------------------------------------------------------

_BAD_LANG_VER_5002_RE = re.compile(
    r"(?:language_version|languageVersion)\s*=\s*(?:\([^)]*\)\s*)?5002\b"
)
_BAD_METAL4_TIER_RE = re.compile(
    r"(?:supports_bfloat|is_nax|has_nax)\s*=\s*[^;\n]*(?:5002|MTLGPUFamilyMetal4|has_m4|supports_metal4)\b"
)
_ACTIVE_MPP_RE = re.compile(
    r"#include\s*<metal_tensor>|\bmetal::mpp\b|\bmpp::tensor_ops\b"
)
_PY_NAX_ROUTE_GUARD_RE = re.compile(
    r"\bnax_available\b"
    r"|\bqsa_indexer_select_nax_available\b"
    r"|\bgpu_family_fallback_forced\b"
    r"|\bdetect_device_profile\b"
    r"|#\s*if\s+MTPLX_HAS_METAL4_MPP\b"
)
_MAX_TG_ATTR_RE = re.compile(r"max_total_threads_per_threadgroup\s*\(\s*(\d+)\s*\)")
_MTL_SIZE_RE = re.compile(r"MTLSizeMake\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)")
_C_TG_CONST_RE = re.compile(
    r"(?:constexpr\s+\w+\s+|#define\s+)"
    r"(?:TG_SIZE|THREADGROUP_SIZE|THREADS_PER_TG|NUM_THREADS|TOTAL_THREADS)\s*=?\s*(\d+)\b"
)


@dataclass(frozen=True)
class Metal4Issue:
    rel_path: str
    line: int
    kind: str
    snippet: str


@dataclass(frozen=True)
class ThreadgroupIssue:
    rel_path: str
    line: int
    threads: int
    expr: str


def _strip_comments_c(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", text)


def scan_metal4_python(rel_path: str, src: str) -> list[Metal4Issue]:
    issues: list[Metal4Issue] = []
    lines = src.splitlines()
    for idx, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if _BAD_LANG_VER_5002_RE.search(line):
            issues.append(Metal4Issue(rel_path, idx, "language_version_5002", stripped))
        if _BAD_METAL4_TIER_RE.search(line):
            issues.append(Metal4Issue(rel_path, idx, "metal4_used_for_bf16_or_nax", stripped))

    if _ACTIVE_MPP_RE.search(src):
        has_route_guard = bool(_PY_NAX_ROUTE_GUARD_RE.search(src))
        if not has_route_guard:
            match = _ACTIVE_MPP_RE.search(src)
            line_no = src.count("\n", 0, match.start()) + 1 if match else 1
            issues.append(
                Metal4Issue(
                    rel_path,
                    line_no,
                    "unguarded_metal4_mpp_kernel",
                    lines[line_no - 1].strip(),
                )
            )
        elif (
            re.search(r"\bnax_hardware_available\b", src)
            and not re.search(r"\bnax_available\b|\bqsa_indexer_select_nax_available\b", src)
        ):
            match = re.search(r"\bnax_hardware_available\b", src)
            line_no = src.count("\n", 0, match.start()) + 1 if match else 1
            issues.append(
                Metal4Issue(
                    rel_path,
                    line_no,
                    "nax_hardware_only_ignores_fallback_switch",
                    lines[line_no - 1].strip(),
                )
            )
    return issues


def scan_metal4_native(rel_path: str, src: str) -> list[Metal4Issue]:
    issues: list[Metal4Issue] = []
    cleaned = _strip_comments_c(src)
    for idx, line in enumerate(cleaned.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        if _BAD_LANG_VER_5002_RE.search(line):
            issues.append(Metal4Issue(rel_path, idx, "language_version_5002", stripped))
        if _BAD_METAL4_TIER_RE.search(line):
            issues.append(Metal4Issue(rel_path, idx, "metal4_used_for_bf16_or_nax", stripped))
    return issues


def _eval_int(node: ast.AST, env: dict[str, int]) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _eval_int(node.operand, env)
        return -inner if inner is not None else None
    if isinstance(node, ast.BinOp):
        left = _eval_int(node.left, env)
        right = _eval_int(node.right, env)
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
    if isinstance(node, ast.IfExp):
        vals = [v for v in (_eval_int(node.body, env), _eval_int(node.orelse, env)) if v is not None]
        return max(vals) if vals else None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "int":
        if len(node.args) == 1:
            return _eval_int(node.args[0], env)
    return None


def _tuple_threads(node: ast.AST, env: dict[str, int]) -> int | None:
    if isinstance(node, (ast.Tuple, ast.List)) and node.elts:
        prod = 1
        for elt in node.elts:
            val = _eval_int(elt, env)
            if val is None or val <= 0:
                return None
            prod *= val
        return prod
    return None


def _is_py_tg_guarded(src: str, func_src: str) -> bool:
    if re.search(r"if\s+not\s+(?:[\w.]+\.)?nax_available\s*\(\s*\)\s*:\s*\n\s*return\b", src):
        return True
    if "launch_limits" in src and ("GroupRefused" in src or "launch_limits.kernel" in src):
        return True
    if re.search(r"\bA\._kernel\s*\(", func_src) and "from . import attend as A" in src:
        return True
    if re.search(r"maxTotalThreadsPerThreadgroup|device_threadgroup_cap|M1_MAX_THREADS", func_src):
        return True
    if re.search(r"min\s*\([^)]*(?:704|512|max_threads|tg_cap)", func_src):
        return True
    if re.search(r"(?:apple7|gpu_gen\s*<\s*1[45]|chip_tier)", func_src, re.IGNORECASE):
        return True
    return False


def _scope_ints(stmts: list[ast.stmt], base: dict[str, int]) -> dict[str, int]:
    env = dict(base)
    for node in stmts:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            val = _eval_int(node.value, env)
            if val is not None:
                env[node.targets[0].id] = val
    return env


def scan_unguarded_tg_python(rel_path: str, src: str) -> list[ThreadgroupIssue]:
    if "threadgroup" not in src and "max_total_threads_per_threadgroup" not in src:
        return []
    hits: dict[tuple[int, str], ThreadgroupIssue] = {}
    lines = src.splitlines()
    for idx, line in enumerate(lines, 1):
        m = _MAX_TG_ATTR_RE.search(line)
        if m and int(m.group(1)) > M1_CEILING and not _is_py_tg_guarded(src, line):
            hits[(idx, m.group(0))] = ThreadgroupIssue(rel_path, idx, int(m.group(1)), m.group(0))
    tree = ast.parse(src, filename=rel_path)
    mod_env = _scope_ints(tree.body, {})
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        fn_env = _scope_ints(node.body, mod_env)
        fn_src = "\n".join(lines[node.lineno - 1 : (node.end_lineno or node.lineno)])
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            for kw in sub.keywords:
                if kw.arg != "threadgroup":
                    continue
                branches = (kw.value.body, kw.value.orelse) if isinstance(kw.value, ast.IfExp) else (kw.value,)
                for br in branches:
                    cnt = _tuple_threads(br, fn_env)
                    if cnt is not None and cnt > M1_CEILING and not _is_py_tg_guarded(src, fn_src):
                        expr = ast.unparse(kw.value)
                        hits[(br.lineno, expr)] = ThreadgroupIssue(rel_path, br.lineno, cnt, expr)
    return list(hits.values())


def scan_unguarded_tg_native(rel_path: str, src: str) -> list[ThreadgroupIssue]:
    cleaned = _strip_comments_c(src)
    has_clamp = bool(
        re.search(r"(?:\.|->)\s*maxTotalThreadsPerThreadgroup\b", cleaned)
        or re.search(r"\b(?:std::)?min\s*\([^)]*(?:704|512|max_total_threads_per_threadgroup)", cleaned)
    )
    if has_clamp:
        return []
    issues: list[ThreadgroupIssue] = []
    for idx, line in enumerate(cleaned.splitlines(), 1):
        for m in _MAX_TG_ATTR_RE.finditer(line):
            val = int(m.group(1))
            if val > M1_CEILING:
                issues.append(ThreadgroupIssue(rel_path, idx, val, m.group(0)))
        if "thread" in line.lower():
            for m in _MTL_SIZE_RE.finditer(line):
                prod = int(m.group(1)) * int(m.group(2)) * int(m.group(3))
                if prod > M1_CEILING:
                    issues.append(ThreadgroupIssue(rel_path, idx, prod, m.group(0)))
        for m in _C_TG_CONST_RE.finditer(line):
            val = int(m.group(1))
            if M1_CEILING < val <= 4096:
                issues.append(ThreadgroupIssue(rel_path, idx, val, m.group(0)))
    return issues


def _iter_repo_sources() -> list[pathlib.Path]:
    out: list[pathlib.Path] = []
    for top in ("mtplx", "native", "native_extensions"):
        base = ROOT / top
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or not SKIP_DIRS.isdisjoint(path.relative_to(ROOT).parts):
                continue
            if (path.suffix == ".py" or path.suffix in NATIVE_EXTS) and not belongs_to_a_module(path):
                out.append(path)
    return out


# ---------------------------------------------------------------------------
# Sample family configs (pure dicts, zero disk model loads)
# ---------------------------------------------------------------------------


def _qwen_hybrid_config(
    *,
    model_type: str,
    text_model_type: str,
    dtype: str = "bfloat16",
    with_vision: bool = True,
    moe: bool = False,
    qwen4: bool = False,
    hidden_size: int = 2048,
    num_heads: int = 16,
    num_kv_heads: int = 4,
    head_dim: int = 256,
) -> dict[str, Any]:
    text: dict[str, Any] = {
        "model_type": text_model_type,
        "dtype": dtype,
        "hidden_size": hidden_size,
        "num_hidden_layers": 8,
        "full_attention_interval": 4,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ]
        * 2,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "vocab_size": 248_320,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
    }
    if moe:
        text.update(
            {
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
            }
        )
    else:
        text["intermediate_size"] = hidden_size * 3
    if qwen4:
        text.update(
            {
                "hc_count": 4,
                "hc_lowrank": 256,
                "indexer_n_heads": 4,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 128,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
            }
        )
    cfg: dict[str, Any] = {
        "model_type": model_type,
        "quantization": {"bits": 4, "group_size": 64},
        "text_config": text,
    }
    if with_vision:
        cfg["vision_config"] = {"depth": 27}
    return cfg


def _gemma4_config(*, dtype: str = "bfloat16", with_vision: bool = True, outer_dtype: str | None = None) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "dtype": dtype,
            "hidden_size": 5376,
            "num_hidden_layers": 60,
            "num_attention_heads": 32,
            "num_key_value_heads": 16,
            "head_dim": 256,
        },
    }
    if outer_dtype is not None:
        cfg["torch_dtype"] = outer_dtype
    if with_vision:
        cfg["vision_config"] = {"hidden_size": 1152}
    return cfg


def _inkling_config(*, dtype: str = "bfloat16", with_vision: bool = True, outer_dtype: str | None = None) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text",
            "dtype": dtype,
            "hidden_size": 2048,
            "num_hidden_layers": 24,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
        },
    }
    if outer_dtype is not None:
        cfg["torch_dtype"] = outer_dtype
    if with_vision:
        cfg["vision_config"] = {"depth": 24}
    return cfg


@pytest.fixture(autouse=True)
def _clean_counters():
    fences.reset_declines()
    wiring.reset_v3_dense_route_counts()
    hc_prefill.device_threadgroup_cap.cache_clear()
    nax_detect.nax_hardware_available.cache_clear()
    yield
    fences.reset_declines()
    wiring.reset_v3_dense_route_counts()
    hc_prefill.device_threadgroup_cap.cache_clear()
    nax_detect.nax_hardware_available.cache_clear()


# ---------------------------------------------------------------------------
# 1. Repo-wide static scan: zero Metal 4 misuses
# ---------------------------------------------------------------------------


def test_metal4_scanner_catches_synthetic_violations() -> None:
    bad_py = """
language_version = 5002
supports_bfloat = supports_metal4
SRC = '''
#include <metal_tensor>
'''
"""
    kinds = {issue.kind for issue in scan_metal4_python("bad.py", bad_py)}
    assert kinds == {
        "language_version_5002",
        "metal4_used_for_bf16_or_nax",
        "unguarded_metal4_mpp_kernel",
    }

    hw_only_py = """
from mtplx.nax_detect import nax_hardware_available
def run():
    if not nax_hardware_available():
        return None
    return "#if MTPLX_HAS_METAL4_MPP\\n#include <metal_tensor>\\n#endif"
"""
    assert [i.kind for i in scan_metal4_python("hw_only.py", hw_only_py)] == [
        "nax_hardware_only_ignores_fallback_switch"
    ]

    bad_mm = """
opts.languageVersion = (MTLLanguageVersion)5002;
caps_.supports_bfloat = has_m4;
"""
    assert {i.kind for i in scan_metal4_native("bad.mm", bad_mm)} == {
        "language_version_5002",
        "metal4_used_for_bf16_or_nax",
    }


def test_repo_zero_unguarded_metal4_misuses() -> None:
    issues: list[Metal4Issue] = []
    for path in _iter_repo_sources():
        rel = path.relative_to(ROOT).as_posix()
        text = module_source(path)
        if path.suffix == ".py":
            issues.extend(scan_metal4_python(rel, text))
        else:
            issues.extend(scan_metal4_native(rel, text))
    assert issues == [], f"Found Metal 4 misuse(s): {issues}"


def test_metal_registry_and_common_header_gate_apple9_bf16_and_apple10_nax() -> None:
    reg_src = (ROOT / "native/engine/v3_metal_registry.mm").read_text(encoding="utf-8")
    assert "caps_.supports_bfloat = has_apple9;" in reg_src
    assert "tier == mtplx::v3_abi::ChipTier::kM5Nax && caps_.supports_metal4" in reg_src
    assert "opts.languageVersion = (MTLLanguageVersion)0x40000;" in reg_src

    common_h = (ROOT / "native/kernels/v3/mtplx_v3_common.h").read_text(encoding="utf-8")
    assert (
        "#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)"
        in common_h
    )
    assert "#if defined(__HAVE_BFLOAT__)" in common_h

    # Raw MTLGPUFamilyMetal4 (5002) never grants BF16 or NAX in Python fences either.
    assert fences.classify_apple_chip_tier(gpu_family=5002, supports_metal4=True) is None
    assert fences.classify_apple_chip_tier(gpu_family="MTLGPUFamilyMetal4", supports_metal4=True) is None


# ---------------------------------------------------------------------------
# 2. Repo-wide static scan: zero unguarded > 704 threadgroup launches
# ---------------------------------------------------------------------------


def test_threadgroup_scanner_catches_synthetic_m1_overflow() -> None:
    bad_py = """
def bad(k):
    tgy = 24
    return k(threadgroup=(32, tgy, 1))
"""
    hits = scan_unguarded_tg_python("bad_tg.py", bad_py)
    assert len(hits) == 1 and hits[0].threads == 768

    ok_py = """
def ok(k):
    return k(threadgroup=(32, 22, 1))
"""
    assert scan_unguarded_tg_python("ok_tg.py", ok_py) == []


def test_repo_zero_unguarded_threadgroups_above_m1_704_ceiling() -> None:
    issues: list[ThreadgroupIssue] = []
    for path in _iter_repo_sources():
        rel = path.relative_to(ROOT).as_posix()
        text = module_source(path)
        if path.suffix == ".py":
            issues.extend(scan_unguarded_tg_python(rel, text))
        else:
            issues.extend(scan_unguarded_tg_native(rel, text))
    assert issues == [], f"Found unguarded > {M1_CEILING}-thread launch(es): {issues}"


def test_gdn_rows_fused_threadgroup_m1_clamp_and_zero_fail_closed(monkeypatch, caplog) -> None:
    assert all(t <= M1_CEILING for t in gdn_rows_fused.THREAD_LAYOUTS)
    assert gdn_rows_fused.threadgroup_memory_bytes(16, 128) <= 32 * 1024

    captured_threads: list[int] = []

    def _fake_kernel(eps: float, threads: int, hv: int, hk: int, hd: int):
        captured_threads.append(threads)

        def _invoke(**kwargs):
            assert kwargs["threadgroup"] == (threads, 1, 1)
            return tuple(None for _ in range(6))

        return _invoke

    monkeypatch.setattr(gdn_rows_fused, "_kernel", _fake_kernel)
    monkeypatch.setattr(gdn_rows_fused, "beta_table", lambda dt: dt)
    monkeypatch.setattr(gdn_rows_fused, "gate_table", lambda dt, ctx: (dt, ctx))
    launch_cuts.reset_for_tests()

    with mx.stream(mx.cpu):
        qkv = mx.zeros((4, 8192), dtype=mx.float16)
        z = mx.zeros((4, 4096), dtype=mx.float16)
        a = mx.zeros((4, 32), dtype=mx.float16)
        b = mx.zeros((4, 32), dtype=mx.float16)
        conv_state = mx.zeros((3, 8192), dtype=mx.float16)
        conv_w = mx.zeros((8192, 4), dtype=mx.float16)
        a_log = mx.zeros((32,), dtype=mx.float32)
        dt_bias = mx.zeros((32,), dtype=mx.float16)
        dstate = mx.zeros((32, 128, 128), dtype=mx.float32)
        norm_w = mx.ones((128,), dtype=mx.float16)

        # M1 (g13g): explicit threads=1024 must clamp to 512 with warning + decline.
        monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
        monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g13g")
        hc_prefill.device_threadgroup_cap.cache_clear()
        with caplog.at_level(logging.WARNING, logger=gdn_rows_fused.logger.name):
            gdn_rows_fused.rows_step(
                qkv, z, a, b, conv_state, conv_w, a_log, dt_bias, dstate, norm_w,
                eps=1e-6, context=launch_cuts.EAGER_VERIFY, threads=1024,
            )
        assert captured_threads[-1] == 512
        assert "clamping threadgroup 1024 to 512" in caplog.text
        assert launch_cuts.report()[gdn_rows_fused.CUT]["declined"]["threadgroup_clamped_1024_to_512"] == 1

        # M5 (g17s) with fallback switch ON: also clamps 1024 -> 512.
        monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g17s")
        monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
        hc_prefill.device_threadgroup_cap.cache_clear()
        gdn_rows_fused.rows_step(
            qkv, z, a, b, conv_state, conv_w, a_log, dt_bias, dstate, norm_w,
            eps=1e-6, context=launch_cuts.EAGER_VERIFY, threads=1024,
        )
        assert captured_threads[-1] == 512

        # M5 (g17s) normal mode: allows explicit 1024 (device cap 1024).
        monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
        hc_prefill.device_threadgroup_cap.cache_clear()
        gdn_rows_fused.rows_step(
            qkv, z, a, b, conv_state, conv_w, a_log, dt_bias, dstate, norm_w,
            eps=1e-6, context=launch_cuts.EAGER_VERIFY, threads=1024,
        )
        assert captured_threads[-1] == 1024

        # Zero threads fails closed instead of passing threadgroup=(0, 1, 1).
        with pytest.raises(RuntimeError, match="no dispatchable threadgroup layout"):
            gdn_rows_fused.rows_step(
                qkv, z, a, b, conv_state, conv_w, a_log, dt_bias, dstate, norm_w,
                eps=1e-6, context=launch_cuts.EAGER_VERIFY, threads=0,
            )
        assert launch_cuts.report()[gdn_rows_fused.CUT]["declined"]["no_serving_threadgroup_layout"] == 1
    launch_cuts.reset_for_tests()


# ---------------------------------------------------------------------------
# 3. M1-M5 mocked nax_detect fallback simulation across all families
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arch,macos,force_fb,exp_nax,exp_bf16,exp_backend",
    [
        ("applegpu_g13g", "26.2", False, False, False, "metal3_simd"),        # M1 (Apple7)
        ("applegpu_g14s", "26.2", False, False, False, "metal3_simd"),        # M2 (Apple8)
        ("applegpu_g15s", "26.2", False, False, True, "metal3_simd"),         # M3 (Apple9)
        ("applegpu_g16s", "26.2", False, False, True, "metal3_simd"),         # M4 (Apple9)
        ("applegpu_g17s", "26.2", False, True, True, "metal4_nax"),           # M5 Max (Apple10)
        ("applegpu_g17d", "26.2", False, True, True, "metal4_nax_splitk"),    # M5 Ultra (Apple10)
        ("applegpu_g18s", "26.2", False, True, True, "metal4_nax"),           # M6 (Apple11)
        ("applegpu_g17s", "26.2", True, False, True, "metal3_simd"),          # M5 rehearsal switch
    ],
)
def test_nax_detect_mocked_chip_tiers_route_all_families_cleanly(
    monkeypatch,
    arch: str,
    macos: str,
    force_fb: bool,
    exp_nax: bool,
    exp_bf16: bool,
    exp_backend: str,
) -> None:
    import platform

    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: arch)
    monkeypatch.setattr(platform, "mac_ver", lambda: (macos, ("", "", ""), "arm64"))
    if force_fb:
        monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    else:
        monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    nax_detect.nax_available.cache_clear()

    assert nax_detect.nax_available() is exp_nax

    # Match dtype to chip capability: FP16 sibling on M1/M2, BF16 on M3-M6.
    dtype = "bfloat16" if exp_bf16 else "float16"
    family_configs = {
        "qwen3_5": _qwen_hybrid_config(model_type="qwen3_5", text_model_type="qwen3_5_text", dtype=dtype),
        "qwen3_5_moe": _qwen_hybrid_config(model_type="qwen3_5_moe", text_model_type="qwen3_5_moe_text", dtype=dtype, moe=True),
        "qwen3_6_dense": _qwen_hybrid_config(model_type="qwen3_6", text_model_type="qwen3_6_text", dtype=dtype),
        "qwen3_6_moe": _qwen_hybrid_config(model_type="qwen3_6_moe", text_model_type="qwen3_6_moe_text", dtype=dtype, moe=True),
        "qwen4_dense": _qwen_hybrid_config(model_type="qwen4", text_model_type="qwen4_text", dtype=dtype, qwen4=True),
        "qwen4_moe": _qwen_hybrid_config(model_type="qwen4_moe", text_model_type="qwen4_moe_text", dtype=dtype, moe=True, qwen4=True),
        "gemma4": _gemma4_config(dtype=dtype),
        "inkling2_loop": _inkling_config(dtype=dtype),
    }

    for label, cfg in family_configs.items():
        plan = fences.v3_plan(cfg, compute_mode="lossless", verify_width=4, context_len=4096)
        assert plan is not None, label
        assert plan.family in fences.V3_SUPPORTED_FAMILIES, (label, plan.family)
        assert plan.is_nax is exp_nax, label
        assert plan.supports_bfloat is exp_bf16, label
        assert plan.declined == (), (label, arch, [(k.name, k.reason) for k in plan.declined])
        assert plan.serves("v3_vision_fast_lane") is True, label
        assert plan.capability("v3_smode_hooks").family_applicable is False, label

        if label == "gemma4":
            for qwen_kernel in (
                "v3_gdn_tree",
                "v3_gqa_paged_attend",
                "v3_dense_mlp",
                "v3_affine_moe_panel",
                "v3_hc_decode",
                "v3_qsa_index",
                "v3_inkling_loop",
            ):
                assert plan.capability(qwen_kernel).family_applicable is False, qwen_kernel
        elif label == "inkling2_loop":
            expected_ink = "nax_mpp_bfloat" if exp_nax else "simd_portable"
            assert plan.capability("v3_inkling_loop").backend == expected_ink
        else:
            assert plan.capability("v3_gdn_tree").backend == exp_backend, label
            layout = "token_major" if label.startswith("qwen4") else "dim_major_v"
            assert plan.capability("v3_gqa_paged_attend").backend == f"{exp_backend}:{layout}", label
            if label in ("qwen3_5_moe", "qwen3_6_moe"):
                # Do not advertise Qwen4-only coalesced multi-row verify on Qwen 3.5/3.6 MoE.
                assert "coalesced_verify" not in plan.capability("v3_affine_moe_panel").cell_fence

    # On M1/M2 (supports_bfloat=False), BF16 configs cleanly decline BF16-native kernels.
    if not exp_bf16:
        bf16_qwen = _qwen_hybrid_config(model_type="qwen3_5", text_model_type="qwen3_5_text", dtype="bfloat16")
        bf16_plan = fences.v3_plan(bf16_qwen, compute_mode="lossless", verify_width=4, context_len=4096)
        assert bf16_plan is not None
        assert bf16_plan.capability("v3_gqa_paged_attend").reason == "bfloat16_requires_apple9_use_fp16_sibling"
        assert bf16_plan.capability("v3_dense_mlp").reason == "bfloat16_requires_apple9_use_fp16_sibling"

        bf16_ink = _inkling_config(dtype="bfloat16")
        ink_plan = fences.v3_plan(bf16_ink, compute_mode="lossless")
        assert ink_plan is not None
        assert ink_plan.capability("v3_inkling_loop").reason == "bfloat16_requires_apple9_use_fp16_sibling"


def test_v3_plan_preserves_text_config_fp16_over_outer_torch_dtype() -> None:
    ink_fp16 = _inkling_config(dtype="float16", outer_dtype="bfloat16")
    plan_ink = fences.v3_plan(ink_fp16, is_nax=False, dual_die=False, supports_bfloat=False)
    assert plan_ink is not None
    assert plan_ink.float_type == "float16"
    assert plan_ink.serves("v3_inkling_loop") is True

    gem_fp16 = _gemma4_config(dtype="float16", outer_dtype="bfloat16")
    plan_gem = fences.v3_plan(gem_fp16, is_nax=False, dual_die=False, supports_bfloat=False)
    assert plan_gem is not None
    assert plan_gem.float_type == "float16"
    assert plan_gem.capability("v3_vision_fast_lane").backend == "gemma4_vision_tower_untouched_fp16"


def test_v3_plan_m1_m4_fp16_64k_dense_route_preserved() -> None:
    cfg = _qwen_hybrid_config(
        model_type="qwen3_6",
        text_model_type="qwen3_6_text",
        dtype="float16",
        num_heads=16,
        num_kv_heads=4,
        head_dim=256,
    )
    plan = fences.v3_plan(cfg, is_nax=False, dual_die=False, supports_bfloat=False, context_len=65536)
    assert plan is not None
    assert plan.capability("v3_gqa_paged_attend").admitted is False
    assert plan.capability("v3_gqa_paged_attend").reason == "older_fp16_long_preserved"


# ---------------------------------------------------------------------------
# 4. Loud warning & decline counter verification (zero silent excepts)
# ---------------------------------------------------------------------------


def test_owned_files_have_zero_silent_except_handlers() -> None:
    owned = (
        "mtplx/backends/fences.py",
        "mtplx/kernels/gdn_rows_fused.py",
        "mtplx/models/qwen35_v3_wiring.py",
    )
    silent: list[tuple[str, int, str]] = []
    for rel in owned:
        src = (ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            body = node.body
            if len(body) == 1 and isinstance(body[0], (ast.Pass, ast.Continue)):
                silent.append((rel, node.lineno, ast.unparse(body[0])))
            elif len(body) == 1 and isinstance(body[0], ast.Return):
                ret = body[0].value
                if isinstance(ret, ast.Constant) and ret.value in (None, False):
                    silent.append((rel, node.lineno, ast.unparse(body[0])))
                elif isinstance(ret, ast.Tuple) and all(
                    isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == "bool"
                    for e in ret.elts
                ):
                    silent.append((rel, node.lineno, ast.unparse(body[0])))
    assert silent == [], f"Found silent except handler(s) in owned files: {silent}"


def test_fences_hw_detect_exception_logs_warning_and_counts_decline(monkeypatch, caplog) -> None:
    def _boom() -> bool:
        raise RuntimeError("simulated probe fault")

    monkeypatch.setattr(nax_detect, "nax_available", _boom)
    cfg = _qwen_hybrid_config(model_type="qwen3_5", text_model_type="qwen3_5_text", dtype="float16")
    with caplog.at_level(logging.WARNING, logger=fences.logger.name):
        plan = fences.v3_plan(cfg)
    assert plan is not None
    assert plan.is_nax is False
    assert "v3 hardware detection failed" in caplog.text
    assert fences.declines()["v3_hw_detect"]["nax_detect_failed:RuntimeError"] == 1


def test_gdn_rows_fused_wide_gate_and_layout_probe_warn_and_count_decline(monkeypatch, caplog, request) -> None:
    on_gpu = launch_cuts.on_gpu()
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    launch_cuts.reset_for_tests()
    gdn_rows_fused.reset_for_tests()
    request.addfinalizer(launch_cuts.reset_for_tests)
    request.addfinalizer(gdn_rows_fused.reset_for_tests)
    if on_gpu:
        assert launch_cuts.serves(gdn_rows_fused.CUT) is True, launch_cuts.report()[
            gdn_rows_fused.CUT
        ]["off_reason"]
    else:
        assert launch_cuts.serves(gdn_rows_fused.CUT) is False

    # 1. forward() wide S>8 requires explicit qualification in BOTH Lossless and S-Mode
    # (never dispatches an unqualified wide kernel in S-Mode), while a qualified wide
    # width passes the wide gate and dispatches rows_step(..., stock_conv=True).
    from mtplx.kernels import nax_verify_qmm

    dispatched: list[tuple[int, bool]] = []

    def _fake_rows_step(*args, **kwargs):
        qkv_arg = args[0]
        dispatched.append((int(qkv_arg.shape[0]), bool(kwargs.get("stock_conv"))))
        with mx.stream(mx.cpu):
            s = int(qkv_arg.shape[0])
            return (
                mx.zeros((s, 64), dtype=mx.float16),
                mx.zeros((1, 3, 64), dtype=mx.float16),
                mx.zeros((1, 4, 16, 16), dtype=mx.float32),
                mx.zeros((s, 2, 16), dtype=mx.float16),
                mx.zeros((s, 2, 16), dtype=mx.float16),
                mx.zeros((s, 4, 16), dtype=mx.float16),
            )

    monkeypatch.setattr(gdn_rows_fused, "rows_step", _fake_rows_step)
    with attention_phase("decode_verify"):
        fake_layer = SimpleNamespace(
            _mtplx_gdn_rows=frozenset({launch_cuts.EAGER_VERIFY}),
            _mtplx_gdn_rows_wide=frozenset({(launch_cuts.EAGER_VERIFY, 7)}),
            _fused_conv_norm_rows_applies=lambda *_a, **_kw: True,
            conv1d=SimpleNamespace(weight=mx.zeros((64, 4, 1), dtype=mx.float16)),
            norm=SimpleNamespace(weight=mx.ones((16,), dtype=mx.float16), eps=1e-6),
            A_log=mx.zeros((4,), dtype=mx.float32),
            dt_bias=mx.zeros((4,), dtype=mx.float32),
            num_v_heads=4,
            num_k_heads=2,
            head_v_dim=16,
            conv_dim=64,
            out_proj=lambda x: x,
        )

        class _FakeCache:
            def __init__(self):
                self._items = [None, None]
                self.offset = 0

            def __getitem__(self, idx):
                return self._items[idx]

            def __setitem__(self, idx, val):
                self._items[idx] = val

            def advance(self, n):
                self.offset += n

        # Unqualified widths 9 and 16 MUST decline in BOTH Lossless and S-Mode!
        for width in (9, 16):
            dummy_in = mx.zeros((1, width, 64), dtype=mx.float16)
            assert gdn_rows_fused.forward(
                fake_layer, dummy_in, dummy_in, dummy_in, dummy_in, dummy_in, None, _FakeCache()
            ) is None
            with nax_verify_qmm.smode_nax_verify_scope(True):
                assert gdn_rows_fused.forward(
                    fake_layer, dummy_in, dummy_in, dummy_in, dummy_in, dummy_in, None, _FakeCache()
                ) is None
        assert dispatched == []

        # Qualified wide width (S=7, and after qualifying S=9): GPU dispatches under
        # default launch_cuts.ENV and refuses under rollback; CPU-only refuses cleanly.
        fake_layer._mtplx_gdn_rows_wide = frozenset(
            {(launch_cuts.EAGER_VERIFY, 7), (launch_cuts.EAGER_VERIFY, 9)}
        )
        dummy_9 = mx.zeros((1, 9, 64), dtype=mx.float16)
        if on_gpu:
            for off_switch in ("0", f"a,-{gdn_rows_fused.CUT}"):
                monkeypatch.setenv(launch_cuts.ENV, off_switch)
                assert gdn_rows_fused.forward(
                    fake_layer, dummy_9, dummy_9, dummy_9, dummy_9, dummy_9, None, _FakeCache()
                ) is None
            assert dispatched == []
            monkeypatch.delenv(launch_cuts.ENV, raising=False)
            out_9 = gdn_rows_fused.forward(
                fake_layer, dummy_9, dummy_9, dummy_9, dummy_9, dummy_9, None, _FakeCache()
            )
            assert out_9 is not None
            assert dispatched == [(9, True)]
        else:
            assert gdn_rows_fused.forward(
                fake_layer, dummy_9, dummy_9, dummy_9, dummy_9, dummy_9, None, _FakeCache()
            ) is None
            assert dispatched == []
            assert launch_cuts.requested(gdn_rows_fused.CUT) is True
            monkeypatch.setenv(launch_cuts.ENV, f"a,-{gdn_rows_fused.CUT}")
            assert launch_cuts.requested(gdn_rows_fused.CUT) is False
            monkeypatch.delenv(launch_cuts.ENV, raising=False)

    # 2. _serving_threads_for() layout failure -> warning + decline counter for each layout, returns 0.
    launch_cuts.reset_for_tests()
    caplog.clear()
    monkeypatch.setattr(gdn_rows_fused, "rows_step", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("tg refused")))
    gdn_rows_fused.serving_threads.cache_clear()
    with mx.stream(mx.cpu):
        with caplog.at_level(logging.WARNING, logger=gdn_rows_fused.logger.name):
            chosen = gdn_rows_fused.serving_threads(mx.float16)
    assert chosen == 0
    assert "threadgroup layout 512 refused" in caplog.text
    assert "threadgroup layout 256 refused" in caplog.text
    decl = launch_cuts.report()[gdn_rows_fused.CUT]["declined"]
    assert decl["threadgroup_512_refused:RuntimeError"] == 1
    assert decl["threadgroup_256_refused:RuntimeError"] == 1
    gdn_rows_fused.serving_threads.cache_clear()
    launch_cuts.reset_for_tests()


def test_qwen35_v3_wiring_non_nax_simd_override_and_fallbacks_warn(monkeypatch, caplog) -> None:
    # 1. Explicit force_simd=False while NAX unavailable forces True + warns + counts.
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    with caplog.at_level(logging.WARNING, logger=wiring.logger.name):
        assert wiring._effective_force_simd(False, site="v3_gdn_tree") is True
    assert "forcing portable SIMD path" in caplog.text
    assert wiring.v3_dense_route_counts()["v3_gdn_tree.nax_unavailable_forced_simd"] == 1
    assert fences.declines()["v3_gdn_tree"]["nax_unavailable_forced_simd"] == 1

    # 2. v3_plan failure during install logs loud warning + decline counter instead of silencing.
    caplog.clear()
    monkeypatch.setattr(fences, "v3_plan", lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad cfg")))
    dummy_model = SimpleNamespace(
        model_type="qwen3_6_moe",
        config={"model_type": "qwen3_6_moe", "vision_config": {}},
        layers=[],
    )
    with caplog.at_level(logging.WARNING, logger=wiring.logger.name):
        report = wiring.install_v3_dense_wiring(dummy_model, wire_mlp_live=False)
    assert report.family == "qwen3_5_moe"
    assert "fences.v3_plan failed" in caplog.text
    assert wiring.v3_dense_route_counts()["wiring.v3_plan_declined.ValueError"] == 1
    assert fences.declines()["v3_dense_wiring"]["plan_error:ValueError"] == 1

    # 3. BF16 dense MLP declined on M1/M2 (g13g) with loud warning + counter.
    caplog.clear()
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g13g")
    with mx.stream(mx.cpu):
        fake_proj = nn.QuantizedLinear(64, 64, bias=False, group_size=64, bits=4)
        fake_proj.scales = fake_proj.scales.astype(mx.bfloat16)
        fake_proj.biases = fake_proj.biases.astype(mx.bfloat16)
        fake_mlp = SimpleNamespace(gate_proj=fake_proj, up_proj=fake_proj, down_proj=fake_proj)
    with caplog.at_level(logging.WARNING, logger=wiring.logger.name):
        wrapped = wiring._wrap_dense_mlp_cell_fenced(fake_mlp)
    assert wrapped is False
    assert "bfloat16_requires_apple9_use_fp16_sibling" in caplog.text
    assert fences.declines()["v3_dense_mlp"]["bfloat16_requires_apple9_use_fp16_sibling"] == 1

    # 4. Uninstall delattr failure logs warning + decline counter.
    caplog.clear()

    class _ReadOnlyHolder:
        _mtplx_v3_dense_wiring = report
        _mtplx_v3_smode_ctx = None
        layers: list[Any] = []

        def __delattr__(self, name: str) -> None:
            raise TypeError(f"cannot delete {name}")

    with caplog.at_level(logging.WARNING, logger=wiring.logger.name):
        wiring.uninstall_v3_dense_wiring(_ReadOnlyHolder())
    assert "failed deleting" in caplog.text
    assert wiring.v3_dense_route_counts()["wiring.v3_uninstall_delattr_error"] >= 1


def test_qwen35_v3_wiring_cpu_fallback_logs_for_gdn_and_paged_attn(monkeypatch, caplog) -> None:
    monkeypatch.setattr(wiring, "_is_gpu_metal", lambda: False)
    with mx.stream(mx.cpu):
        # Minimal synthetic GDN layer on CPU.
        gdn = SimpleNamespace(
            training=False,
            num_v_heads=2,
            num_k_heads=2,
            head_v_dim=4,
            head_k_dim=4,
            conv_kernel_size=4,
            conv_dim=24,
            key_dim=8,
            in_proj_qkv=lambda x: mx.zeros((1, 2, 24), dtype=mx.float16),
            in_proj_z=lambda x: mx.zeros((1, 2, 8), dtype=mx.float16),
            in_proj_b=lambda x: mx.zeros((1, 2, 2), dtype=mx.float16),
            in_proj_a=lambda x: mx.zeros((1, 2, 2), dtype=mx.float16),
            conv1d=SimpleNamespace(weight=mx.zeros((24, 4, 1), dtype=mx.float16)),
            A_log=mx.zeros((2,), dtype=mx.float32),
            dt_bias=mx.zeros((2,), dtype=mx.float16),
            norm=lambda y, z: y,
            out_proj=lambda y: y,
        )
        with caplog.at_level(logging.WARNING, logger=wiring.logger.name):
            out, payload = wiring.verify_gdn_tree_layer(gdn, mx.zeros((1, 2, 8), dtype=mx.float16))
            wiring.commit_gdn_tree_layer(gdn, payload, [0, 1])
        assert out.shape == (1, 2, 8)
        assert "v3_gdn_tree verify declined (cpu)" in caplog.text
        assert "v3_gdn_tree commit declined (cpu)" in caplog.text
        assert fences.declines()["v3_gdn_tree"]["cpu"] == 1
        assert fences.declines()["v3_gdn_tree_commit"]["cpu"] == 1


def test_v3_paged_attention_nax_override_and_m1_bf16_guard(monkeypatch, caplog) -> None:
    from mtplx.kernels import v3_gqa_paged_attend as v3_attn

    seen_backend: list[str] = []
    monkeypatch.setattr(wiring, "_is_gpu_metal", lambda: True)

    def _fake_paged(q, *args, **kwargs):
        seen_backend.append(str(kwargs.get("backend")))
        return q

    monkeypatch.setattr(v3_attn, "paged_gqa_attention", _fake_paged)
    monkeypatch.setattr(v3_attn, "reference_paged_gqa_attention", lambda q, *a, **kw: q)

    with mx.stream(mx.cpu):
        def _make_attn(dtype):
            return SimpleNamespace(
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=64,
                scale=64 ** -0.5,
                q_proj=lambda x: mx.zeros((1, 2, 4 * 64 * 2), dtype=dtype),
                k_proj=lambda x: mx.zeros((1, 2, 2 * 64), dtype=dtype),
                v_proj=lambda x: mx.zeros((1, 2, 2 * 64), dtype=dtype),
                q_norm=lambda q: q,
                k_norm=lambda k: k,
                rope=lambda t, offset=0: t,
                o_proj=lambda o: o,
            )

        # 1. Explicit backend="nax" while fallback switch is forced -> simd + loud warn + decline.
        monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g17s")
        monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
        st_fp16 = wiring.V3PagedKvLayerState(
            num_q_heads=4, num_kv_heads=2, head_dim=64, max_tokens=128, dtype=mx.float16
        )
        with caplog.at_level(logging.WARNING, logger=wiring.logger.name):
            _out, payload = wiring.v3_paged_attention_layer(
                _make_attn(mx.float16),
                mx.zeros((1, 2, 256), dtype=mx.float16),
                st_fp16,
                backend="nax",
                model_family="qwen3_5_moe",
            )
        assert seen_backend == ["simd"]
        assert payload["route"].startswith("v3_gqa_paged_attend:simd:")
        assert "routed to 'simd'" in caplog.text
        assert fences.declines()["v3_gqa_paged_attend"]["nax_unavailable_forced_simd"] == 1

        # 2. BF16 query on mocked M1 (Apple7, g13g) -> declined cleanly to reference path + warn.
        caplog.clear()
        monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
        monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g13g")
        st_bf16 = wiring.V3PagedKvLayerState(
            num_q_heads=4, num_kv_heads=2, head_dim=64, max_tokens=128, dtype=mx.bfloat16
        )
        with caplog.at_level(logging.WARNING, logger=wiring.logger.name):
            _out, payload_m1 = wiring.v3_paged_attention_layer(
                _make_attn(mx.bfloat16),
                mx.zeros((1, 2, 256), dtype=mx.bfloat16),
                st_bf16,
                model_family="qwen4",
            )
        assert payload_m1["route"] == "reference_fallback:bfloat16_requires_apple9_use_fp16_sibling"
        assert "bfloat16_requires_apple9_use_fp16_sibling" in caplog.text
        assert fences.declines()["v3_gqa_paged_attend"]["bfloat16_requires_apple9_use_fp16_sibling"] == 1


# ---------------------------------------------------------------------------
# 5. Law 1 vision parity guards (qwen3_5_moe / qwen3_6 / qwen4_moe / gemma4 / inkling)
# ---------------------------------------------------------------------------


def test_law1_vision_fast_lane_parity_includes_qwen35_and_qwen36_moe() -> None:
    from mtplx import dense_mrope

    # QWEN_MROPE_VISION_MODEL_TYPES must be a superset of dense_mrope.DENSE_MODEL_TYPES
    # and include explicit MoE + Qwen 3.6 tokens so vision turns never hit image_request_not_dense.
    assert dense_mrope.DENSE_MODEL_TYPES.issubset(fences.QWEN_MROPE_VISION_MODEL_TYPES)
    for mt in (
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen3_6",
        "qwen3_6_text",
        "qwen3_6_moe",
        "qwen3_6_moe_text",
        "prism_hadamard_qwen35",
    ):
        assert mt in fences.QWEN_MROPE_VISION_MODEL_TYPES
        assert fences.vision_fast_lane_family_admitted(mt) is True

    vision_cfgs = [
        _qwen_hybrid_config(model_type="qwen3_5", text_model_type="qwen3_5_text", with_vision=True),
        _qwen_hybrid_config(model_type="qwen3_5_moe", text_model_type="qwen3_5_moe_text", with_vision=True, moe=True),
        _qwen_hybrid_config(model_type="qwen3_6", text_model_type="qwen3_6_text", with_vision=True),
        _qwen_hybrid_config(model_type="qwen3_6_moe", text_model_type="qwen3_6_moe_text", with_vision=True, moe=True),
        _qwen_hybrid_config(model_type="qwen4", text_model_type="qwen4_text", with_vision=True, qwen4=True),
        _qwen_hybrid_config(model_type="qwen4_moe", text_model_type="qwen4_moe_text", with_vision=True, moe=True, qwen4=True),
        _gemma4_config(with_vision=True),
        _inkling_config(with_vision=True),
    ]
    for cfg in vision_cfgs:
        assert fences.vision_fast_lane_family_admitted(cfg) is True, cfg["model_type"]
        no_vis = {k: v for k, v in cfg.items() if k != "vision_config"}
        assert fences.vision_fast_lane_family_admitted(no_vis) is False, cfg["model_type"]
        plan = fences.v3_plan(cfg, is_nax=True, dual_die=False)
        assert plan is not None and plan.serves("v3_vision_fast_lane") is True
        assert plan.capability("v3_vision_fast_lane").exactness_class == "A"

    assert fences.vision_fast_lane_family_admitted({"model_type": "llama", "vision_config": {}}) is False
    assert fences.vision_fast_lane_family_admitted("inkling_2_mini") is True
    assert fences.vision_fast_lane_family_admitted(None) is False


def test_qwen35_and_qwen36_moe_wiring_preserves_switch_mlp_and_mrope_delta(monkeypatch) -> None:
    from mtplx.kernels import v3_gqa_paged_attend as v3_attn

    seen_family: list[str | None] = []
    monkeypatch.setattr(wiring, "_is_gpu_metal", lambda: False)
    orig_fence = v3_attn.capability_fence

    def _spy_fence(*args, **kwargs):
        seen_family.append(kwargs.get("model_family"))
        return orig_fence(*args, **kwargs)

    monkeypatch.setattr(v3_attn, "capability_fence", _spy_fence)

    with mx.stream(mx.cpu):
        attn = SimpleNamespace(
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            scale=64 ** -0.5,
            q_proj=lambda x: mx.zeros((1, 2, 4 * 64 * 2), dtype=mx.float16),
            k_proj=lambda x: mx.zeros((1, 2, 2 * 64), dtype=mx.float16),
            v_proj=lambda x: mx.zeros((1, 2, 2 * 64), dtype=mx.float16),
            q_norm=lambda q: q,
            k_norm=lambda k: k,
            rope=lambda t, offset=0: t,
            o_proj=lambda o: o,
        )
        moe_layer = SimpleNamespace(
            is_linear=False,
            self_attn=attn,
            mlp=SimpleNamespace(switch_mlp=object()),
        )
        cfg = _qwen_hybrid_config(
            model_type="qwen3_6_moe",
            text_model_type="qwen3_6_moe_text",
            dtype="float16",
            with_vision=True,
            moe=True,
        )
        model = SimpleNamespace(config=cfg, layers=[moe_layer])
        report = wiring.install_v3_dense_wiring(model, compute_mode="lossless")
        assert report.family == "qwen3_5_moe"
        assert report.attn_layers_wired == 1
        assert report.mlp_layers_wired == 0  # MoE switch_mlp left untouched
        receipt = wiring.v3_wiring_receipt(model)
        assert receipt["installed"] is True
        assert receipt["vision_fast_lane_admitted"] is True

        state = wiring.V3PagedKvLayerState(
            num_q_heads=4,
            num_kv_heads=2,
            head_dim=64,
            max_tokens=128,
            page_size=64,
            dtype=mx.float16,
        )
        _out, payload = attn.v3_paged_attend(
            mx.zeros((1, 2, 256), dtype=mx.float16),
            state,
            rope_delta=17,
        )
        assert seen_family == ["qwen3_5_moe"]
        assert wiring.v3_dense_route_counts()["vision.mrope_delta_applied"] == 1
        assert payload["route"] == "reference_fallback:cpu"
        wiring.uninstall_v3_dense_wiring(model)
