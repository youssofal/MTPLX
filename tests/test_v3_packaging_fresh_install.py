"""Wave 3A-Plus W3P-4 packaging, fresh-install layout, Mac App V3 parity, and v3.0.0 release-notes guards.

CPU-only, zero GPU model loads, zero network access.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from mtplx import version as mtplx_version

REPO_ROOT = Path(__file__).resolve().parents[1]
CURRENT_VERSION = mtplx_version.__version__
RELEASE_NOTES_PATH = REPO_ROOT / "docs" / "releases" / f"v{CURRENT_VERSION}.md"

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
    assert any(r.startswith("llguidance>=1.8") for r in deps), (
        "llguidance>=1.8 must be a core dependency so Homebrew upgrades and plain pip installs "
        "do not drop structured output (json_schema) support"
    )

    # Law 4: no competitor optional-dependency groups remain in pyproject.toml.
    opt_deps = data["project"].get("optional-dependencies", {})
    assert "competitors" not in opt_deps
    assert any(r.startswith("llguidance>=1.8") for r in opt_deps.get("server", []))

    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    (editable,) = [
        pkg
        for pkg in lock["package"]
        if pkg["name"] == "mtplx" and pkg.get("source") == {"editable": "."}
    ]
    core_llg = [
        req
        for req in editable["metadata"]["requires-dist"]
        if req["name"] == "llguidance" and "marker" not in req
    ]
    assert core_llg == [{"name": "llguidance", "specifier": ">=1.8"}]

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
        "recursive-include native/bindings *.h *.mm *.cpp",
        "recursive-include native/kernels *.metal *.h",
        "recursive-include native/probes *.metal *.h",
    ):
        assert line in manifest, f"MANIFEST.in missing required rule: {line!r}"

    native_version = (REPO_ROOT / "native" / "VERSION").read_text(encoding="utf-8").strip()
    assert re.fullmatch(r"\d+\.\d+\.\d+", native_version), f"Invalid native/VERSION: {native_version!r}"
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


def test_zero_hardcoded_local_paths_in_packaging_and_app_sources():
    targets = [
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "setup.py",
        REPO_ROOT / "MANIFEST.in",
        REPO_ROOT / "native" / "CMakeLists.txt",
        REPO_ROOT / "native" / "package.py",
        RELEASE_NOTES_PATH,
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
        RELEASE_NOTES_PATH,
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
    notes_path = RELEASE_NOTES_PATH
    notes = notes_path.read_text(encoding="utf-8")

    assert notes.startswith(f"# MTPLX {CURRENT_VERSION}\n")
    assert COMPETITOR_RE.search(notes) is None
    assert PROVENANCE_RE.search(notes) is None

    # Law 6: Release notes carry finalized rows with zero unresolved placeholders.
    placeholders = re.findall(r"<!--\s*PENDING_OVERNIGHT_MEASURED_ROW:\s*[a-z0-9_]+\s*-->", notes)
    assert not placeholders, f"Found unresolved overnight placeholders: {placeholders}"
    assert "{MEASURED_" not in notes, "Unresolved {MEASURED_*} placeholder found in release notes"

    # Must pass scripts/release_macos_v1.sh's draft-wording guard (case-sensitive).
    release_script = (REPO_ROOT / "scripts" / "release_macos_v1.sh").read_text(encoding="utf-8")
    guard = re.search(r"grep -n -E '([^']+)'", release_script)
    assert guard is not None
    assert re.search(guard.group(1), notes) is None, (
        f"{notes_path.name} tripped release_macos_v1.sh's draft-wording guard"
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


def test_a_release_can_stop_before_anything_goes_to_apple():
    release_script = (REPO_ROOT / "scripts" / "release_macos_v1.sh").read_text(encoding="utf-8")
    assert "notarytool" not in release_script
    stop = release_script.index("MTPLX_RELEASE_STOP_AFTER_APP:-0")
    assert release_script.index("codesign --verify --deep --strict") < stop < release_script.index('finish_macos_release.sh" "$OUT_ROOT"')
    # Apple is asked for its login only; the login is tried before anything is sent, also when this half runs alone.
    finish = (REPO_ROOT / "scripts" / "finish_macos_release.sh").read_text(encoding="utf-8")
    assert finish.index("notarytool history") < finish.index('"${1:-}" != "check"') < finish.index("notarytool submit")


def test_no_release_script_pipes_into_grep_q():
    """grep -q leaves at the first hit. The program before it is then cut off, and with pipefail a hit counts, now and then, as none:
    on 26 December a wheel that carries its engine was called one without, on a busy Mac."""
    scripts = ("scripts/release_macos_v1.sh", "scripts/finish_macos_release.sh", "scripts/sign_update_feed.sh", "scripts/run_release_suite.sh", "scripts/sparkle_rehearsal_kit.sh", "apps/MTPLXApp/script/build_and_run.sh")
    found = [
        (name, line.strip())
        for name in scripts
        for line in (REPO_ROOT / name).read_text(encoding="utf-8").replace("\\\n", " ").splitlines()
        if re.search(r"\|\s*(?:/usr/bin/)?grep\b[^|]*? -\w*q", line)
    ]
    assert not found


def test_release_script_keeps_bundled_python_clean_and_versions_aligned():
    release_script = (REPO_ROOT / "scripts" / "release_macos_v1.sh").read_text(encoding="utf-8")
    assert 'MTPLX_GITHUB_REPO:-youssofal/MTPLX' in release_script
    assert "PYTHONDONTWRITEBYTECODE=1" in release_script
    assert '"$PBS_EXTRACT_DIR/bin/python3" -m venv' not in release_script
    assert 'PBS_BUILD_DIR="$OUT_ROOT/build-python"' in release_script

    # A refused login or a Keychain window must show up before the hour of gates.
    first_gate = release_script.index('echo "Release gate: pytest"')
    for early in ('finish_macos_release.sh" check', 'sign_update_feed.sh" check', "MTPLX_RELEASE_PILLAR_QA_URL:-"):
        assert release_script.index(early) < first_gate, early
    # The suite skips engine tests without an engine. The gate builds this tree's own and names it.
    engine = release_script.index('MTPLX_REQUIRE_NATIVE=1 uv pip install --quiet --python "$ROOT/.venv/bin/python" -e')
    assert engine < first_gate < release_script.index('"$ROOT/scripts/run_release_suite.sh" "$TEST_ENGINE"')
    # The app's tests write settings and diagnostics; never into the user's own folder.
    assert 'CFFIXED_USER_HOME="$TEST_HOME"' in release_script

    citation = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert f"version: {CURRENT_VERSION}\n" in citation


def test_sdist_includes_all_cmake_native_sources(tmp_path):
    pytest.importorskip("setuptools")

    raw_cmake = (REPO_ROOT / "native" / "CMakeLists.txt").read_text(encoding="utf-8")
    cmake = "\n".join(line.split("#", 1)[0] for line in raw_cmake.splitlines())

    module_match = re.search(
        r"nanobind_add_module\(\s*_engine\b(.*?)\)", cmake, re.DOTALL
    )
    assert module_match is not None, "nanobind_add_module(_engine ...) block not found"
    module_sources = {
        f"native/{rel}"
        for rel in re.findall(
            r'\$\{CMAKE_CURRENT_LIST_DIR\}/([^\s)"]+)', module_match.group(1)
        )
    }
    assert "native/bindings/copy_lane.cpp" in module_sources
    assert "native/bindings/module.mm" in module_sources

    shader_match = re.search(
        r"set\(\s*MTPLX_V3_METAL_SHADERS\b(.*?)\)", cmake, re.DOTALL
    )
    assert shader_match is not None, "MTPLX_V3_METAL_SHADERS block not found"
    shader_files = {
        f"native/kernels/v3/{name}"
        for name in re.findall(
            r'\$\{MTPLX_V3_SHADER_DIR\}/([^\s)"]+)', shader_match.group(1)
        )
    }
    assert shader_files, "MTPLX_V3_METAL_SHADERS list must not be empty"

    expected = {
        "native/CMakeLists.txt",
        "native/VERSION",
        "native/build.sh",
        "native/package.py",
        *module_sources,
        *shader_files,
    }
    for subdir in ("engine", "bindings"):
        for path in (REPO_ROOT / "native" / subdir).rglob("*"):
            if path.is_file() and path.suffix in {".h", ".mm", ".cpp"}:
                expected.add(path.relative_to(REPO_ROOT).as_posix())

    egg_base = tmp_path / "egg"
    egg_base.mkdir()
    proc = subprocess.run(
        [sys.executable, "setup.py", "egg_info", "--egg-base", str(egg_base)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, (
        f"egg_info failed (rc={proc.returncode}):\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )

    sources_txt = egg_base / "mtplx.egg-info" / "SOURCES.txt"
    assert sources_txt.is_file(), f"Missing generated manifest: {sources_txt}"
    archived = {
        line.strip().replace("\\", "/")
        for line in sources_txt.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    missing = sorted(expected - archived)
    assert not missing, f"sdist manifest is missing native build files: {missing}"
    missing_on_disk = sorted(rel for rel in expected if not (REPO_ROOT / rel).is_file())
    assert not missing_on_disk, f"Expected native files missing on disk: {missing_on_disk}"

