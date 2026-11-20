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
        subprocess.run([str(root / "native/build.sh"), sys.executable, "--stage", str(stage), "--no-selftest"],
                       check=True)
        output = stage / sysconfig.get_config_var("SOABI") / "out" / ("_engine" + sysconfig.get_config_var("EXT_SUFFIX"))
        destination = Path(self.get_ext_fullpath(ext.name))
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output, destination)


# The release assembler builds its platform wheels from a neutral staging wheel.
native = (sys.platform == "darwin" and platform.machine() == "arm64"
          and os.environ.get("MTPLX_BUILD_BASE_WHEEL") != "1")
setup(ext_modules=[Extension("mtplx._engine", sources=[])] if native else [],
      cmdclass={"build_ext": NativeExecutor})
