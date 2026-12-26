"""The Python inside the app: an app update must not run the compiled files of the Python before it.

Every file of the archive carries one date, in every version. The app keeps compiled files in a cache that outlives
an update, and Python knows an old one by the source's date and size alone. `ensurepip` of 3.14.5 and of 3.14.11 have
the same size, so the update from 3.1.0 ran the old one, which found no pip in the new app, and had no engine.
"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "apps/MTPLXApp/script/build_and_run.sh"
RELEASE = ROOT / "scripts/release_macos_v1.sh"
ARCHIVE_DATE = 1704067200  # 1 January 2024, on every file of every version


def archive(folder, pip):
    """An unpacked Python archive with one module that names its pip."""
    module = folder / "lib/python3.14/ensurepip/__init__.py"
    module.parent.mkdir(parents=True)
    module.write_text(f'_PIP_VERSION = "{pip}"\n')
    python = folder / "bin/python3"
    python.parent.mkdir()
    python.write_text("#!/bin/sh\n")
    python.chmod(0o755)
    for path in (module, python):
        os.utime(path, (ARCHIVE_DATE, ARCHIVE_DATE))
    return folder


def bundled(python, bundle):
    """What build_and_run.sh makes of it: its own lines, run on this archive."""
    step = re.search(r'^if \[\[ -n "\$BUNDLED_PYTHON_DIR" && .*?^fi$', BUILD.read_text(), re.S | re.M).group(0)
    (bundle / "Contents/Resources").mkdir(parents=True, exist_ok=True)
    subprocess.run(["/bin/bash", "-euo", "pipefail", "-c", step], check=True,
                   env={"PATH": "/usr/bin:/bin", "BUNDLED_PYTHON_DIR": str(python), "BUNDLE_DIR": str(bundle), "REQUIRE_BUNDLED_PYTHON_RESOURCE": "1"})
    return bundle / "Contents/Resources/PythonRuntime"


def pip_it_looks_for(runtime, cache):
    out = subprocess.run([sys.executable, "-I", "-X", f"pycache_prefix={cache}", "-c",
                          f"import sys; sys.path.insert(0, {str(runtime / 'lib/python3.14')!r}); import ensurepip; print(ensurepip._PIP_VERSION)"],
                         check=True, capture_output=True, text=True)
    return out.stdout.strip()


def test_after_an_update_the_new_python_runs(tmp_path):
    cache, app = tmp_path / "PythonBytecode", tmp_path / "MTPLX.app"
    # 3.1.0 on the user's Mac: the archive's date, and its compiled files in the cache
    old = archive(app / "Contents/Resources/PythonRuntime", "26.1.1")
    assert pip_it_looks_for(old, cache) == "26.1.1"
    # the same place with another version, as the archive has it: Python runs the old file (this is the fault)
    module = old / "lib/python3.14/ensurepip/__init__.py"
    module.write_text('_PIP_VERSION = "26.3.1"\n')
    os.utime(module, (ARCHIVE_DATE, ARCHIVE_DATE))
    assert pip_it_looks_for(old, cache) == "26.1.1"
    # and as the app build puts it there
    new = bundled(archive(tmp_path / "python-3.14.11", "26.3.1"), app)
    assert new == old
    assert pip_it_looks_for(new, cache) == "26.3.1"


def test_only_the_date_of_the_sources_changes(tmp_path):
    source = archive(tmp_path / "python", "26.3.1")
    new = bundled(source, tmp_path / "MTPLX.app")
    module, python = "lib/python3.14/ensurepip/__init__.py", "bin/python3"
    assert abs((new / module).stat().st_mtime - time.time()) < 60
    assert (new / module).read_bytes() == (source / module).read_bytes()
    assert os.access(new / python, os.X_OK)
    assert (source / module).stat().st_mtime == ARCHIVE_DATE  # the unpacked archive stays as it was


def test_the_release_stops_at_an_app_with_the_archives_date(tmp_path):
    gate = re.search(r'^OLD_DATE=.*?^fi$', RELEASE.read_text(), re.S | re.M).group(0)

    def verdict(runtime):
        return subprocess.run(["/bin/bash", "-euo", "pipefail", "-c", gate], capture_output=True, text=True,
                              env={"PATH": "/usr/bin:/bin", "PYTHON_BIN_DIR": str(runtime / "bin")})

    plain = archive(tmp_path / "python", "26.3.1")
    refused = verdict(plain)
    assert refused.returncode == 1 and "no engine" in refused.stderr
    assert verdict(bundled(plain, tmp_path / "MTPLX.app")).returncode == 0
