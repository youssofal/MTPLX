"""Setuptools builds the same native executor for source and editable Apple Silicon installs."""

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent


class BuildPyWithShaders(build_py):
    """Ship the shared V3 shaders inside the package, once, and stamp each kernel module with its ``.metal`` file."""

    def _package(self) -> Path:
        return Path(self.build_lib) / "mtplx"

    def _shaders(self) -> dict[Path, Path]:
        return {source: self._package() / source.relative_to(ROOT)
                for source in sorted((ROOT / "native" / "kernels" / "v3").iterdir())
                if source.suffix in {".metal", ".h"}}

    def run(self):
        super().run()
        for source, destination in self._shaders().items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        # By path: importing the package itself would need its dependencies.
        spec = importlib.util.spec_from_file_location("metal_files", ROOT / "mtplx" / "metal_files.py")
        metal_files = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(metal_files)
        metal_files.write_stamp(self._package())

    def get_outputs(self, include_bytecode: int = 1) -> list[str]:
        return [*super().get_outputs(include_bytecode), *map(str, self._shaders().values()),
                str(self._package() / "metal_files.json")]


class NativeExecutor(build_ext):
    def build_extension(self, ext):
        stage = Path(self.build_temp).resolve() / "engine"
        try:
            subprocess.run([str(ROOT / "native/build.sh"), sys.executable, "--stage", str(stage), "--no-selftest"],
                           check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            # Release and CI builds set MTPLX_REQUIRE_NATIVE=1 so any native
            # build failure aborts the install immediately. Source installs on
            # machines without Apple build tools still install, but fail loudly
            # on stderr so a broken native build is never silently masked.
            if os.environ.get("MTPLX_REQUIRE_NATIVE") == "1":
                raise
            banner = (
                "\n"
                "========================================================================\n"
                "ERROR: MTPLX native Metal executor (mtplx._engine) FAILED TO BUILD.\n"
                f"Cause: {exc}\n"
                "MTPLX will install WITHOUT the V3 native Metal engine and will fall back\n"
                "to slower MLX execution (reported loudly at startup and on /health).\n"
                "Run `native/build.sh` to diagnose, or set MTPLX_REQUIRE_NATIVE=1 to\n"
                "treat native build failures as fatal.\n"
                "========================================================================\n"
            )
            print(banner, file=sys.stderr)
            # Nothing was built, so nothing may be expected: an editable install copies every
            # listed extension's output and would otherwise fail where the normal install succeeds.
            self.extensions = [other for other in self.extensions if other is not ext]
            return
        output = stage / sysconfig.get_config_var("SOABI") / "out" / ("_engine" + sysconfig.get_config_var("EXT_SUFFIX"))
        destination = Path(self.get_ext_fullpath(ext.name))
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output, destination)


# The release assembler builds its platform wheels from a neutral staging wheel.
native = (sys.platform == "darwin" and platform.machine() == "arm64"
          and os.environ.get("MTPLX_BUILD_BASE_WHEEL") != "1")
setup(ext_modules=[Extension("mtplx._engine", sources=[])] if native else [],
      cmdclass={"build_ext": NativeExecutor, "build_py": BuildPyWithShaders})
