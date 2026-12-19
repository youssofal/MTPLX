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
from setuptools.command.build_py import build_py

_V3_SHADER_SUFFIXES = (".metal", ".h")

_REQUIRED_V3_SHADERS = (
    "mtplx_v3_common.h",
    "mtplx_gdn_tree_step.metal",
    "mtplx_hc_decode_fused.metal",
    "mtplx_moe_affine_panel.metal",
    "mtplx_smode_gdn_dv.metal",
    "mtplx_smode_kv_rot.metal",
    "mtplx_smode_w4a8_prefill.metal",
    "nemochonk_gdp.metal",
    "nemochonk_dsa.metal",
    "nemochonk_moe.metal",
    "nemochonk_lm_head.metal",
)


class BuildPyWithV3Shaders(build_py):
    """Bundle ``native/kernels/v3/*.{metal,h}`` into every wheel and install.

    Stages the pure-Metal V3 shaders (including ``nemochonk_*.metal``) under both:
    - ``mtplx/native/kernels/v3/`` (canonical package-owned resource tree), and
    - ``native/kernels/v3/`` (site-packages layout resolved by V3 kernel wrappers
      and ``mtplx.smode.profile`` without referencing any source-checkout path).
    """

    def _v3_shader_sources(self) -> list[Path]:
        root = Path(__file__).resolve().parent
        shader_dir = root / "native" / "kernels" / "v3"
        if not shader_dir.is_dir():
            raise FileNotFoundError(f"Missing V3 Metal shader directory: {shader_dir}")
        sources = sorted(
            path
            for path in shader_dir.iterdir()
            if path.is_file() and path.suffix in _V3_SHADER_SUFFIXES
        )
        present = {path.name for path in sources}
        missing = [name for name in _REQUIRED_V3_SHADERS if name not in present]
        if missing:
            raise FileNotFoundError(
                f"Missing required V3 Metal shaders in {shader_dir}: {missing}"
            )
        return sources

    def _v3_shader_destinations(self) -> list[tuple[Path, Path]]:
        build_lib = Path(self.build_lib)
        pairs: list[tuple[Path, Path]] = []
        for src in self._v3_shader_sources():
            pairs.append((src, build_lib / "mtplx" / "native" / "kernels" / "v3" / src.name))
            pairs.append((src, build_lib / "native" / "kernels" / "v3" / src.name))
        return pairs

    def run(self):
        super().run()
        for src, dst in self._v3_shader_destinations():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    def get_source_files(self) -> list[str]:
        files = list(super().get_source_files())
        root = Path(__file__).resolve().parent
        existing = set(files)
        for src in self._v3_shader_sources():
            rel = str(src.relative_to(root))
            if rel not in existing:
                files.append(rel)
                existing.add(rel)
        return files

    def get_outputs(self, include_bytecode: int = 1) -> list[str]:
        outputs = list(super().get_outputs(include_bytecode=include_bytecode))
        existing = set(outputs)
        for _src, dst in self._v3_shader_destinations():
            dst_str = str(dst)
            if dst_str not in existing:
                outputs.append(dst_str)
                existing.add(dst_str)
        return outputs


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
      cmdclass={"build_ext": NativeExecutor, "build_py": BuildPyWithV3Shaders})
