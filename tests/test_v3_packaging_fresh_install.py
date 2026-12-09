"""Wave 3A-Plus W3P-4 packaging, fresh-install layout, Mac App V3 parity, and v3.0.0 release-notes guards.

CPU-only, zero GPU model loads, zero network access.
"""

from __future__ import annotations

import json
import re
import subprocess
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_V3_SHADERS = frozenset(
    {
        "mtplx_v3_common.h",
        "mtplx_gdn_tree_step.metal",
        "mtplx_hc_decode_fused.metal",
        "mtplx_moe_affine_panel.metal",
        "mtplx_smode_gdn_dv.metal",
        "mtplx_smode_kv_rot.metal",
        "mtplx_smode_w4a8_prefill.metal",
    }
)

# Law 4 clean-room guard: zero competitor project names in packaging metadata,
# V3 Mac App surfaces, or v3.0.0 release notes.
COMPETITOR_RE = re.compile(
    r"\b("
    r"omlx|mlx[-_]serve|vllm(?:[-_]metal)?|llama\.cpp|llama[-_]cpp|"
    r"ollama|lm\s*studio|lmstudio|splash\s*\d|uzu|dflash[-_]mlx|"
    r"sglang|tensorrt[-_]llm|exllamav2"
    r")\b",
    re.IGNORECASE,
)

PROVENANCE_RE = re.compile(
    r"ported\s+from|adapted\s+from|REFERENCES:TOOLS",
    re.IGNORECASE,
)

PRIVATE_PATH_RE = re.compile(r"/Users/(?:youssof|davidtai)\b", re.IGNORECASE)


def test_pyproject_v3_metadata_and_package_data():
    raw = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    data = tomllib.loads(raw)

    build_requires = data["build-system"]["requires"]
    assert any(r.startswith("mlx==0.32.2") for r in build_requires)
    assert any(r.startswith("nanobind==2.15.0") for r in build_requires)

    deps = data["project"]["dependencies"]
    assert any(r.startswith("mlx==0.32.2") for r in deps)
    assert any(r.startswith("nanobind>=2,<3") for r in deps), (
        "nanobind must be capped below 3.x so fresh installs do not resolve ABI-breaking nanobind 3.x"
    )

    # Law 4: no competitor optional-dependency groups remain in pyproject.toml.
    opt_deps = data["project"].get("optional-dependencies", {})
    assert "competitors" not in opt_deps

    find_inc = data["tool"]["setuptools"]["packages"]["find"]["include"]
    assert "mtplx*" in find_inc

    pkg_data = data["tool"]["setuptools"]["package-data"]["mtplx"]
    for required_glob in (
        "native/kernels/v3/*.metal",
        "native/kernels/v3/*.h",
        "smode/**/*.metal",
        "smode/**/*.h",
        "smode/**/*.json",
        "engine/round_coverage.md",
    ):
        assert required_glob in pkg_data, f"Missing package-data glob: {required_glob}"


def test_manifest_and_v3_tree_completeness():
    manifest = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    for line in (
        "include native/CMakeLists.txt native/VERSION native/build.sh native/package.py",
        "recursive-include native/engine *.h *.mm *.cpp",
        "recursive-include native/bindings *.mm",
        "recursive-include native/kernels *.metal *.h",
        "recursive-include native/probes *.metal *.h",
        "prune scripts/ocspeed-20260703",
        "prune scripts/prodqa-20260703",
        "exclude scripts/v3_rival_sheet.py",
    ):
        assert line in manifest, f"MANIFEST.in missing required rule: {line!r}"

    assert (REPO_ROOT / "native" / "VERSION").read_text(encoding="utf-8").strip() == "0.7.0"
    assert (REPO_ROOT / "native" / "engine" / "v3_abi.h").is_file()

    v3_dir = REPO_ROOT / "native" / "kernels" / "v3"
    present_shaders = {p.name for p in v3_dir.iterdir() if p.is_file()}
    assert EXPECTED_V3_SHADERS.issubset(present_shaders)

    for required_module in (
        "mtplx/smode/__init__.py",
        "mtplx/smode/profile.py",
        "mtplx/engine/__init__.py",
        "mtplx/engine/contracts.py",
        "mtplx/engine/runtime.py",
        "mtplx/engine/round_coverage.md",
        "mtplx/block_draft/__init__.py",
        "mtplx/tokenizers/__init__.py",
        "mtplx/tokenizers/qwen4_encoder.py",
        "mtplx/vision/gemma4_vision_tower.py",
    ):
        assert (REPO_ROOT / required_module).is_file(), f"Missing V3 module/file: {required_module}"


def test_setup_py_stages_v3_shaders_into_wheel_layout(tmp_path: Path):
    setup_text = (REPO_ROOT / "setup.py").read_text(encoding="utf-8")
    assert "class BuildPyWithV3Shaders" in setup_text
    assert '"build_py": BuildPyWithV3Shaders' in setup_text
    assert 'build_lib / "mtplx" / "native" / "kernels" / "v3"' in setup_text
    assert 'build_lib / "native" / "kernels" / "v3"' in setup_text

    # Simulate staging directly into an isolated build_lib directory and confirm
    # every shader is copied cleanly with zero private checkout paths.
    shader_dir = REPO_ROOT / "native" / "kernels" / "v3"
    for target_rel in (Path("mtplx/native/kernels/v3"), Path("native/kernels/v3")):
        dst_dir = tmp_path / target_rel
        dst_dir.mkdir(parents=True, exist_ok=True)
        for name in EXPECTED_V3_SHADERS:
            src = shader_dir / name
            data = src.read_text(encoding="utf-8")
            assert PRIVATE_PATH_RE.search(data) is None, f"Private path in {src}"
            (dst_dir / name).write_text(data, encoding="utf-8")
        assert {p.name for p in dst_dir.iterdir()} == EXPECTED_V3_SHADERS


def test_zero_hardcoded_local_paths_in_packaging_and_app_sources():
    targets = [
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "setup.py",
        REPO_ROOT / "MANIFEST.in",
        REPO_ROOT / "native" / "CMakeLists.txt",
        REPO_ROOT / "native" / "package.py",
        REPO_ROOT / "docs" / "releases" / "v3.0.0.md",
        REPO_ROOT / "apps" / "MTPLXApp" / "Package.swift",
    ]
    targets.extend(sorted((REPO_ROOT / "native" / "kernels" / "v3").glob("*")))
    targets.extend(sorted((REPO_ROOT / "apps" / "MTPLXApp" / "Sources").rglob("*.swift")))

    hits: list[str] = []
    for path in targets:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        match = PRIVATE_PATH_RE.search(text)
        if match:
            hits.append(f"{path.relative_to(REPO_ROOT)}: {match.group(0)}")
    assert not hits, f"Hardcoded local paths found: {hits}"


def test_law4_clean_room_across_pyproject_apps_and_v3_release_notes():
    # Release notes, packaging metadata, and V3 Mac App files must have ZERO
    # competitor mentions or copied-provenance strings.
    strict_files = [
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "setup.py",
        REPO_ROOT / "MANIFEST.in",
        REPO_ROOT / "docs" / "releases" / "v3.0.0.md",
        REPO_ROOT / "apps" / "MTPLXApp" / "Sources" / "MTPLXAppCore" / "Models" / "ComputeMode.swift",
        REPO_ROOT / "apps" / "MTPLXApp" / "Sources" / "MTPLXAppHost" / "Views" / "Models" / "V3Badge.swift",
        REPO_ROOT / "apps" / "MTPLXApp" / "Sources" / "MTPLXAppHost" / "Views" / "Common" / "RuntimeReceiptViews.swift",
        REPO_ROOT / "apps" / "MTPLXApp" / "Tests" / "MTPLXAppCoreTests" / "ComputeModeAndReceiptTests.swift",
        REPO_ROOT / "apps" / "MTPLXApp" / "Tests" / "MTPLXAppCoreTests" / "NativeEngineBadgeTests.swift",
        REPO_ROOT / "apps" / "MTPLXApp" / "Tests" / "MTPLXAppHostTests" / "SModeAndRuntimeReceiptHostTests.swift",
    ]
    violations: list[str] = []
    for path in strict_files:
        text = path.read_text(encoding="utf-8")
        # For pyproject.toml, exclude the retained vendored vllm_metal package-data declaration
        # (tracked separately in LAW4_CLEANROOM_AUDIT.md until legacy kernels are retired).
        if path.name == "pyproject.toml":
            text = "\n".join(
                line for line in text.splitlines() if "vllm_metal" not in line
            )
        for regex, kind in ((COMPETITOR_RE, "competitor"), (PROVENANCE_RE, "provenance")):
            match = regex.search(text)
            if match:
                violations.append(f"{path.relative_to(REPO_ROOT)} [{kind}]: {match.group(0)!r}")
    assert not violations, f"Law 4 clean-room violations: {violations}"


def test_v3_release_notes_law2_law4_law6_and_draft_guard():
    notes_path = REPO_ROOT / "docs" / "releases" / "v3.0.0.md"
    notes = notes_path.read_text(encoding="utf-8")

    assert notes.startswith("# MTPLX 3.0.0\n")
    # Law 2: S-Mode clearly placed under Opt-In / Experimental, Off by Default.
    assert "## Opt-In / Experimental, Off by Default" in notes
    assert "--s-mode" in notes
    assert "--s-mode=extreme" in notes
    assert "strictly OFF (lossless) by default" in notes
    assert "Switch to Lossless" in notes
    assert "HTTP 400" in notes
    assert "Vision towers remain untouched BF16/F16" in notes

    # Law 4: Accurate community contributor credits.
    assert "Jonathan Regeimbal" in notes and "#659" in notes
    assert "earthking11" in notes and "#728" in notes and "#732" in notes
    assert "Rishabh Changwani" in notes and "#723" in notes
    assert COMPETITOR_RE.search(notes) is None

    # Law 6: Release notes carry finalized measured rows with zero unresolved placeholders
    # and zero provisional daytime numbers.
    placeholders = re.findall(r"<!--\s*PENDING_OVERNIGHT_MEASURED_ROW:\s*[a-z0-9_]+\s*-->", notes)
    assert not placeholders, f"Found unresolved overnight placeholders: {placeholders}"
    assert "{MEASURED_" not in notes, "Unresolved {MEASURED_*} placeholder found in release notes"
    assert "Measured qualification scope" in notes
    assert "384/384" in notes
    assert "334.58" not in notes, "Provisional daytime 35B speed must not appear in release notes"
    assert "494.8" not in notes, "Provisional daytime microbench speed must not appear in release notes"

    # Must pass scripts/release_macos_v1.sh's draft-wording guard (case-sensitive).
    release_script = (REPO_ROOT / "scripts" / "release_macos_v1.sh").read_text(encoding="utf-8")
    guard = re.search(r"grep -n -E '([^']+)'", release_script)
    assert guard is not None
    assert re.search(guard.group(1), notes) is None, (
        "v3.0.0.md tripped release_macos_v1.sh's draft-wording guard"
    )


def test_mac_app_red_v3_badge_gating_and_13_locales():
    models_swift = (
        REPO_ROOT / "apps" / "MTPLXApp" / "Sources" / "MTPLXAppCore" / "Models" / "DashboardModels.swift"
    ).read_text(encoding="utf-8")
    assert "requiredV3NativeAPI = 2" in models_swift
    assert "effectiveNativeEngineAPI == Self.requiredV3NativeAPI" in models_swift
    assert "!effectiveActiveV3Routes.isEmpty" in models_swift

    picker_swift = (
        REPO_ROOT / "apps" / "MTPLXApp" / "Sources" / "MTPLXAppHost" / "Views" / "Models" / "ModelPickerOverlay.swift"
    ).read_text(encoding="utf-8")
    assert "backend.health?.effectiveNativeEngineActive == true" in picker_swift
    assert "backend.health?.nativeEngineActive ?? true" not in picker_swift

    loc_root = REPO_ROOT / "apps" / "MTPLXApp" / "Sources" / "MTPLXAppCore" / "Resources" / "Localization"
    lproj_dirs = sorted(loc_root.glob("*.lproj"))
    assert len(lproj_dirs) == 13

    required_keys = [
        "Served by the V3 Metal engine",
        "Default is exact. S-Mode is faster. Applies when MTPLX restarts.",
        "S-Mode is on. Faster, and output can differ slightly from Default.",
        "Speculation",
        "Block Drafter",
        "Native MTP",
        "Faster drafter",
        "Faster drafter available",
        "Faster drafter installed",
        "The block drafter is drafting, so MTP depth is not in use.",
        "Runtime Receipt",
        "Native Rounds",
        "Compute Mode",
        "GPU Energy",
        "MLX Fallback",
        "Unavailable",
    ]
    tables: dict[str, dict[str, str]] = {}
    for lproj in lproj_dirs:
        lang = lproj.name[: -len(".lproj")]
        strings_file = lproj / "Localizable.strings"
        raw_json = subprocess.check_output(
            ["plutil", "-convert", "json", "-o", "-", str(strings_file)]
        )
        tables[lang] = json.loads(raw_json)

    en_keys = set(tables["en"])
    for lang, table in tables.items():
        assert set(table) == en_keys, f"{lang}.lproj key set drifted from en.lproj"
        for key in required_keys:
            assert key in table and table[key].strip(), f"{lang}.lproj missing {key!r}"
            if lang != "en":
                assert table[key] != key, f"{lang}.lproj left {key!r} untranslated"
