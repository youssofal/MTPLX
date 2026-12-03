"""Setuptools builds the same native executor for source and editable Apple Silicon installs."""

import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class NativeExecutor(build_ext):
    def build_extension(self, ext):
        root = Path(__file__).resolve().parent
        stage = Path(self.build_temp).resolve() / "engine"
        try:
            subprocess.run([str(root / "native/build.sh"), sys.executable, "--stage", str(stage), "--no-selftest"],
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
      cmdclass={"build_ext": NativeExecutor})
