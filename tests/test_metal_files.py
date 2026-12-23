"""The ``.metal`` files that hold our kernels: what reaches Metal, what a build ships and what notices an edit."""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from mtplx import metal_files
from mtplx.engine.selfcheck_cache import compute_kernel_source_sha256
from mtplx.metal_files import metal_beside

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [path for path in sorted((ROOT / "mtplx").rglob("*.metal")) if path.with_suffix(".py").is_file()]


def _pair(folder: Path, name: str, text: str, code: str = "") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.py").write_text(code or "from mtplx.metal_files import metal_beside\n")
    (folder / f"{name}.metal").write_text(text)
    return folder / f"{name}.py"


def test_a_piece_is_exactly_the_text_between_its_markers(tmp_path):
    first, second = "\n    // x_shape adds an argument, even here\n    out[0] = x[0];\n    ", "#define A 1\n\n"
    module = _pair(tmp_path, "k", f"// a licence\n\n// MARK: - k.source\n{first}\n// END k.source\n\n"
                                  f"// a note\n// MARK: - _HEADER\n{second}\n// END _HEADER\n")
    assert metal_beside(str(module)) == {"k.source": first, "_HEADER": second}


def test_a_missing_file_and_a_missing_piece_say_which(tmp_path):
    module = _pair(tmp_path, "k", "// MARK: - a\nx\n// END a\n\n// MARK: - b\nnever closed\n")
    with pytest.raises(KeyError, match=r"k\.metal has no piece marked 'b'"):
        metal_beside(str(module))["b"]
    module.with_suffix(".metal").unlink()
    with pytest.raises(RuntimeError, match=r"k\.metal is missing.*Reinstall MTPLX"):
        metal_beside(str(module))


@pytest.mark.parametrize("late", ["k.py", "k.metal"])
def test_a_module_and_a_metal_file_from_different_builds_are_refused(tmp_path, monkeypatch, late):
    module = _pair(tmp_path, "k", "// MARK: - a\nx\n// END a\n")
    monkeypatch.setattr(metal_files, "_PACKAGE", tmp_path)
    metal_files.write_stamp(tmp_path)
    metal_files._read_stamp.cache_clear()
    try:
        assert metal_beside(str(module))["a"] == "x"
        (tmp_path / late).write_text((tmp_path / late).read_text() + "\n")
        with pytest.raises(RuntimeError, match="come from different MTPLX builds"):
            metal_beside(str(module))
    finally:
        metal_files._read_stamp.cache_clear()


@pytest.mark.parametrize("path", PAIRS, ids=lambda path: path.stem)
def test_each_metal_file_carries_its_licences_and_exactly_what_its_module_asks_for(path):
    text, module = path.read_text("utf-8"), path.with_suffix(".py").read_text("utf-8")
    assert text.startswith("// Copyright 2026 MTPLX Contributors\n// SPDX-License-Identifier: Apache-2.0\n")
    assert set(re.findall(r"Copyright .*", module)) <= set(re.findall(r"Copyright .*", text))
    marked = re.findall(r"^// MARK: - (\S+)$", text, re.M)
    asked = [node.slice.value for node in ast.walk(ast.parse(module))
             if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "_METAL"]
    assert sorted(marked) == sorted(metal_beside(str(path))) == sorted(set(asked))


def test_editing_a_metal_file_makes_the_load_time_check_run_again(tmp_path):
    module = _pair(tmp_path, "k", "// MARK: - a\nx\n// END a\n")
    checked = compute_kernel_source_sha256(source_paths=[module])
    assert compute_kernel_source_sha256(source_paths=[module]) == checked
    module.with_suffix(".metal").write_text("// MARK: - a\ny\n// END a\n")
    assert compute_kernel_source_sha256(source_paths=[module]) != checked


@pytest.mark.parametrize("edited", ["mtplx/kernels/k.metal", "native/kernels/v3/mtplx_v3_common.h"])
def test_editing_a_metal_file_makes_the_first_use_proofs_run_again(tmp_path, monkeypatch, edited):
    from mtplx.kernels import first_use

    checkout, pack = tmp_path / "checkout", tmp_path / "pack"
    _pair(checkout / "mtplx" / "kernels", "k", "// MARK: - a\nx\n// END a\n")
    (checkout / "native/kernels/v3").mkdir(parents=True)
    (checkout / "native/kernels/v3/mtplx_v3_common.h").write_text("// shared\n")
    (checkout / "pyproject.toml").touch()
    pack.mkdir()
    (pack / "config.json").write_text("{}")
    (pack / "weights.safetensors").touch()
    monkeypatch.setenv("MTPLX_KERNEL_PROOF_DIR", str(tmp_path / "proofs"))
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE_MODULE", raising=False)
    monkeypatch.setattr(first_use, "__file__", str(checkout / "mtplx/kernels/first_use.py"))
    proved = first_use.ProofCache.for_pack(pack).identity
    assert first_use.ProofCache.for_pack(pack).identity == proved
    (checkout / edited).write_text("// edited\n")
    assert first_use.ProofCache.for_pack(pack).identity["build"] != proved["build"]


def test_a_built_wheel_ships_every_metal_file_once_and_stamped(tmp_path):
    pytest.importorskip("setuptools")
    pytest.importorskip("wheel")
    subprocess.run(
        [sys.executable, "setup.py", "-q", "egg_info", "--egg-base", str(tmp_path), "build", "--build-base",
         str(tmp_path / "build"), "bdist_wheel", "--bdist-dir", str(tmp_path / "bdist"), "--dist-dir", str(tmp_path)],
        cwd=ROOT, env={**os.environ, "MTPLX_BUILD_BASE_WHEEL": "1"}, check=True, capture_output=True)
    (wheel,) = tmp_path.glob("*.whl")
    check = [sys.executable, str(ROOT / "scripts/check_wheel_shaders.py")]
    assert "Metal files match" in subprocess.run([*check, str(wheel)], check=True, capture_output=True, text=True).stdout
    with zipfile.ZipFile(wheel) as archive:
        assert set(json.loads(archive.read("mtplx/metal_files.json"))) == {
            path.with_suffix(".py").relative_to(ROOT / "mtplx").as_posix() for path in PAIRS}

    shared = "native/kernels/v3/mtplx_v3_common.h"
    for change, complaint in (({f"mtplx/{shared}": None}, "missing"), ({f"mtplx/{shared}": b"// old\n"}, "different"),
                              ({shared: b"// a second copy\n"}, "extra")):
        spoiled = tmp_path / complaint / wheel.name
        spoiled.parent.mkdir()
        with zipfile.ZipFile(wheel) as source, zipfile.ZipFile(spoiled, "w") as target:
            for name in dict.fromkeys([*source.namelist(), *change]):
                data = change[name] if name in change else source.read(name)
                if data is not None and name.endswith((".metal", ".h")):
                    target.writestr(name, data)
        result = subprocess.run([*check, str(spoiled)], capture_output=True, text=True)
        assert result.returncode == 1 and f"{complaint}: " in result.stdout, result.stdout
    shutil.rmtree(tmp_path / "build", ignore_errors=True)
