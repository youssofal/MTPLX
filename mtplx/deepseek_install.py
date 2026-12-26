"""Install the reviewed harness and its Node runtime privately on first open."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

NODE_VERSION = "22.24.0"
HARNESS_VERSION = "0.1.2-rc.1"
HARNESS_BIN = Path("node_modules/.bin/dsh")
# SHASUMS256.txt from the official Node distribution for this release.
NODE_SHA256 = {
    "arm64": "3c50870c74752340f1413be9b5005f1b1d71dbbe8e1a890a9425568614a75b5b",
    "x86_64": "c31d8e8e0312aa534472f9bbc08745cc00df11ec32038a29a52c34a486478741",
}


def runtime_directory(root: Path) -> Path:
    return root / f"runtime-{HARNESS_VERSION}-node{NODE_VERSION}"


def executable(root: Path) -> Path:
    return runtime_directory(root) / HARNESS_BIN


def usable(binary: str | Path) -> bool:
    """Whether MTPLX can open this harness.

    Another version brings rows nobody here has read, and 0.3.0 reports to its vendor through nine
    of them: its launch would be refused. The npm 0.1.2-rc.1 reads a service-owner field removed in
    Cordis 4.1.0.
    """
    entry = Path(binary).resolve()
    package = entry.parent.parent
    if entry.name != "bin.js" or package.parts[-2:] != ("@deepseek-ai", "dsh"):
        return True
    try:
        if json.loads((package / "package.json").read_bytes())["version"] != HARNESS_VERSION:
            return False
        # npm can nest this dependency inside dsh or hoist it beside dsh.
        for scope in (package / "node_modules/@deepseek-ai", package.parent):
            manifest = scope / "cordis/package.json"
            if manifest.is_file():
                return json.loads(manifest.read_bytes())["version"] != "4.1.0"
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return True


def installed(root: Path) -> bool:
    runtime = runtime_directory(root)
    binary = runtime / HARNESS_BIN
    return (
        os.access(runtime / "node/bin/node", os.X_OK)
        and os.access(binary, os.X_OK)
        and usable(binary)
    )


def _install_node(stage: Path) -> Path:
    machine = platform.machine()
    if platform.system() != "Darwin" or machine not in NODE_SHA256:
        raise OSError(f"DeepSeek Harness first-use setup requires an Intel or Apple Silicon Mac (got {machine}).")
    arch = "arm64" if machine == "arm64" else "x64"
    name = f"node-v{NODE_VERSION}-darwin-{arch}"
    url = f"https://nodejs.org/dist/v{NODE_VERSION}/{name}.tar.gz"
    with tempfile.TemporaryFile() as archive:
        with urllib.request.urlopen(url, timeout=60) as response:
            shutil.copyfileobj(response, archive)
        archive.seek(0)
        if hashlib.file_digest(archive, "sha256").hexdigest() != NODE_SHA256[machine]:
            raise OSError(f"Node {NODE_VERSION} failed its download checksum. Retry setup.")
        archive.seek(0)
        with tarfile.open(fileobj=archive, mode="r:gz") as bundle:
            bundle.extractall(stage, filter="data")
    (stage / name).rename(stage / "node")
    return stage / "node" / "bin"


def install(root: Path, telemetry_env: dict[str, str]) -> Path:
    """Serialize concurrent starts and publish only a complete, runnable installation."""
    root.mkdir(parents=True, exist_ok=True)
    target = executable(root)
    with (root / "install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if installed(root):
            return target
        lockfile = Path(__file__).with_name("data") / "deepseek-harness-lock.json"
        with tempfile.TemporaryDirectory(dir=root, prefix=".setup-") as temp:
            stage = Path(temp) / "runtime"
            stage.mkdir()
            node_bin = _install_node(stage)
            shutil.copyfile(lockfile, stage / "package-lock.json")
            manifest = {"private": True, "dependencies": {"@deepseek-ai/dsh": HARNESS_VERSION}}
            (stage / "package.json").write_text(json.dumps(manifest))
            env = {**os.environ, **telemetry_env}
            env["PATH"] = os.pathsep.join((str(node_bin), env.get("PATH", os.defpath)))
            env.pop("DEEPSEEK_API_KEY", None)
            log_path = root / "install.log"
            with log_path.open("w") as log:
                result = subprocess.run(
                    [str(node_bin / "npm"), "ci", "--no-audit", "--no-fund"],
                    cwd=stage, env=env, stdin=subprocess.DEVNULL, stdout=log,
                    stderr=subprocess.STDOUT, timeout=300, check=False,
                )
            if result.returncode or not os.access(stage / HARNESS_BIN, os.X_OK):
                raise OSError(f"DeepSeek Harness setup failed. See {log_path} and retry.")
            runtime = runtime_directory(root)
            for previous in root.glob("runtime-*"):  # goes with the temporary folder
                previous.rename(Path(temp) / previous.name)
            stage.rename(runtime)
    return target
